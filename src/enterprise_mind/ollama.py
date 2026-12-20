"""Small Ollama HTTP client: chat (with images), embeddings and model management."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator

import httpx
from PIL import Image

from .config import Settings


class OllamaError(RuntimeError):
    pass


def image_to_base64(image: Image.Image, max_side: int = 1600) -> str:
    img = image.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.ollama_base_url,
            timeout=settings.ollama_timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _post(self, path: str, payload: dict) -> dict:
        try:
            resp = self._client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}: {exc}"
            ) from exc
        if resp.status_code != 200:
            raise OllamaError(f"Ollama {path} returned {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def chat_with_image(self, prompt: str, image: Image.Image, model: str | None = None) -> str:
        payload = {
            "model": model or self.settings.vlm_model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_to_base64(image, self.settings.ocr_max_image_side)],
                }
            ],
        }
        data = self._post("/api/chat", payload)
        return (data.get("message") or {}).get("content", "").strip()

    def _chat_payload(self, messages: list[dict], stream: bool, model: str | None) -> dict:
        payload: dict = {
            "model": model or self.settings.llm_model,
            "stream": stream,
            "messages": messages,
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_ctx": self.settings.llm_num_ctx,
            },
        }
        if self.settings.llm_think is not None:
            payload["think"] = self.settings.llm_think
        return payload

    def chat(self, messages: list[dict], model: str | None = None) -> str:
        data = self._post("/api/chat", self._chat_payload(messages, False, model))
        return (data.get("message") or {}).get("content", "").strip()

    def chat_json(
        self, messages: list[dict], schema: dict | None = None, model: str | None = None
    ) -> dict:
        """Ask for JSON output (optionally constrained by a JSON Schema) and parse it."""
        payload = self._chat_payload(messages, False, model)
        payload["format"] = schema or "json"
        data = self._post("/api/chat", payload)
        text = (data.get("message") or {}).get("content", "").strip()
        try:
            out = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"The model did not return valid JSON: {text[:200]}") from exc
        if not isinstance(out, dict):
            raise OllamaError(f"The model returned JSON that is not an object: {text[:200]}")
        return out

    def chat_stream(self, messages: list[dict], model: str | None = None) -> Iterator[str]:
        """Yield the reply text piece by piece."""
        payload = self._chat_payload(messages, True, model)
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise OllamaError(
                        f"Ollama /api/chat returned {resp.status_code}: {resp.text[:300]}"
                    )
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise OllamaError(str(data["error"]))
                    piece = (data.get("message") or {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}: {exc}"
            ) from exc

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        bs = max(1, self.settings.embed_batch_size)
        for i in range(0, len(texts), bs):
            data = self._post(
                "/api/embed",
                {"model": model or self.settings.embed_model, "input": texts[i : i + bs]},
            )
            vectors = data.get("embeddings")
            if not vectors or len(vectors) != len(texts[i : i + bs]):
                raise OllamaError("Ollama /api/embed returned the wrong number of vectors")
            out.extend(vectors)
        return out

    def ping(self) -> list[str]:
        """Names of installed models; raises OllamaError when Ollama is unreachable."""
        try:
            resp = self._client.get("/api/tags", timeout=5)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc
        return [m.get("name", "") for m in resp.json().get("models", [])]

    def show(self, name: str) -> dict:
        try:
            resp = self._client.post("/api/show", json={"model": name}, timeout=10)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc
        return resp.json()

    def list_models(self) -> list[dict]:
        """Installed models with what they can do: chat, vision, embedding."""
        try:
            resp = self._client.get("/api/tags", timeout=5)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc
        out = []
        for m in resp.json().get("models", []):
            name = m.get("name", "")
            details = m.get("details") or {}
            caps = _capabilities_cache.get(m.get("digest", name))
            if caps is None:
                try:
                    caps = list(self.show(name).get("capabilities") or [])
                except OllamaError:
                    caps = []
                if not caps:
                    caps = guess_capabilities(name, details.get("family", ""))
                _capabilities_cache[m.get("digest", name)] = caps
            out.append(
                {
                    "name": name,
                    "size": m.get("size", 0),
                    "family": details.get("family", ""),
                    "parameter_size": details.get("parameter_size", ""),
                    "quantization": details.get("quantization_level", ""),
                    "capabilities": caps,
                }
            )
        return sorted(out, key=lambda x: x["name"])

    def pull(self, name: str) -> Iterator[dict]:
        """Download a model; yields Ollama's progress events."""
        try:
            with self._client.stream(
                "POST", "/api/pull", json={"model": name, "stream": True}, timeout=None
            ) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise OllamaError(f"Ollama /api/pull returned {resp.status_code}: {resp.text}")
                for line in resp.iter_lines():
                    if line.strip():
                        data = json.loads(line)
                        if data.get("error"):
                            raise OllamaError(str(data["error"]))
                        yield data
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}: {exc}"
            ) from exc


_capabilities_cache: dict[str, list[str]] = {}

_EMBED_HINTS = (
    "embed",
    "bge",
    "multilingual-e5",
    "gte-",
    "minilm",
    "nomic",
    "mxbai",
    "arctic",
    "granite-embedding",
)
_VISION_HINTS = (
    "llava",
    "vision",
    "-vl",
    "vl:",
    "gemma3",
    "gemma4",
    "minicpm-v",
    "moondream",
    "qwen2.5vl",
    "qwen3-vl",
    "llama4",
    "mistral-small3",
)


def guess_capabilities(name: str, family: str = "") -> list[str]:
    """Fallback for old Ollama versions that do not report capabilities."""
    n = f"{name} {family}".lower()
    if any(h in n for h in _EMBED_HINTS) or "bert" in family.lower():
        return ["embedding"]
    caps = ["completion"]
    if any(h in n for h in _VISION_HINTS):
        caps.append("vision")
    return caps


def model_installed(name: str, installed: list[str]) -> bool:
    """`bge-m3` matches `bge-m3:latest`; `gemma4:e4b` must match exactly."""
    if not name:
        return False
    return any(h == name or h == f"{name}:latest" or h.split(":")[0] == name for h in installed)
