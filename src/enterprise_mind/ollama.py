"""精簡的 Ollama HTTP 客戶端：VLM 對話（含圖片）與 embedding。"""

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
            raise OllamaError(f"無法連線 Ollama（{self.settings.ollama_base_url}）：{exc}") from exc
        if resp.status_code != 200:
            raise OllamaError(f"Ollama {path} 回傳 {resp.status_code}：{resp.text[:300]}")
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
        """要求模型輸出 JSON（可附 JSON Schema 做結構化輸出），回傳解析後的 dict。"""
        payload = self._chat_payload(messages, False, model)
        payload["format"] = schema or "json"
        data = self._post("/api/chat", payload)
        text = (data.get("message") or {}).get("content", "").strip()
        try:
            out = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"模型沒有回傳合法 JSON：{text[:200]}") from exc
        if not isinstance(out, dict):
            raise OllamaError(f"模型回傳的 JSON 不是物件：{text[:200]}")
        return out

    def chat_stream(self, messages: list[dict], model: str | None = None) -> Iterator[str]:
        """逐段產出模型回覆文字。"""
        payload = self._chat_payload(messages, True, model)
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise OllamaError(
                        f"Ollama /api/chat 回傳 {resp.status_code}：{resp.text[:300]}"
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
            raise OllamaError(f"無法連線 Ollama（{self.settings.ollama_base_url}）：{exc}") from exc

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
                raise OllamaError("Ollama /api/embed 回傳的向量數量不符")
            out.extend(vectors)
        return out

    def ping(self) -> list[str]:
        """回傳本機已下載的模型清單；連不到時丟出 OllamaError。"""
        try:
            resp = self._client.get("/api/tags", timeout=5)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(str(exc)) from exc
        return [m.get("name", "") for m in resp.json().get("models", [])]
