"""精簡的 Ollama HTTP 客戶端：VLM 對話（含圖片）與 embedding。"""

from __future__ import annotations

import base64
import io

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
