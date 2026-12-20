"""圖片轉文字：Ollama VLM（gemma4:e4b）為主，macOS Vision（ocrmac）為備案。"""

from __future__ import annotations

import logging
from typing import Protocol

from PIL import Image

from ..config import Settings
from ..ollama import OllamaClient, OllamaError

log = logging.getLogger(__name__)

OCR_PROMPT = """你是專業的文件 OCR 引擎。請把這張圖片中的所有文字完整、逐字轉錄成 Markdown：
- 保留原本的標題層級（# / ## / ###）、段落與條列
- 表格一律轉成 Markdown 表格，保留每一欄與每一列
- 保留原文語言，不要翻譯，不要摘要，不要補字
- 若圖片中有圖表或示意圖，在最後另起一行，以「[圖表說明]」開頭，描述圖表類型、軸、重點數據與趨勢
- 只輸出轉錄內容，不要加上任何說明或前言"""

FIGURE_PROMPT = """請用繁體中文描述這張圖片，供企業知識庫檢索使用：
- 先說明這是什麼（例如：長條圖、流程圖、架構圖、照片、截圖）
- 列出圖中所有可辨識的文字、標籤與數據
- 若是圖表，說明軸、單位、重點數值與趨勢；若是流程圖，依序說明步驟
- 只輸出描述內容，不要加上前言"""


class OcrEngine(Protocol):
    def ocr(self, image: Image.Image) -> str: ...

    def describe(self, image: Image.Image) -> str: ...


class OcrUnavailable(RuntimeError):
    pass


class VlmOcr:
    def __init__(self, client: OllamaClient):
        self.client = client

    def ocr(self, image: Image.Image) -> str:
        return self.client.chat_with_image(OCR_PROMPT, image)

    def describe(self, image: Image.Image) -> str:
        return self.client.chat_with_image(FIGURE_PROMPT, image)


class MacVisionOcr:
    """macOS 內建 Vision 框架。只做文字辨識，無法描述圖表。"""

    def __init__(self, languages: list[str] | None = None):
        try:
            from ocrmac import ocrmac  # type: ignore[import-not-found]
        except ImportError as exc:  # 非 macOS 或未安裝
            raise OcrUnavailable("ocrmac 只能在 macOS 上使用") from exc
        self._ocrmac = ocrmac
        self.languages = languages or ["zh-Hant", "zh-Hans", "en-US"]

    def ocr(self, image: Image.Image) -> str:
        results = self._ocrmac.OCR(
            image, recognition_level="accurate", language_preference=self.languages
        ).recognize()
        # results: [(text, confidence, bbox)]，bbox 原點在左下；依 y 由上而下、x 由左而右排序
        results.sort(key=lambda r: (-round(r[2][1] + r[2][3], 2), r[2][0]))
        return "\n".join(r[0] for r in results)

    def describe(self, image: Image.Image) -> str:
        return ""


class FallbackOcr:
    """依序嘗試多個引擎，第一個成功且有輸出的結果勝出。"""

    def __init__(self, engines: list[OcrEngine]):
        if not engines:
            raise OcrUnavailable("沒有可用的 OCR 引擎")
        self.engines = engines

    def _run(self, method: str, image: Image.Image) -> str:
        errors: list[str] = []
        for engine in self.engines:
            try:
                text = getattr(engine, method)(image)
            except (OllamaError, OcrUnavailable, OSError) as exc:
                log.warning("%s.%s 失敗：%s", type(engine).__name__, method, exc)
                errors.append(f"{type(engine).__name__}: {exc}")
                continue
            if text.strip():
                return text
        if errors and method == "ocr":
            raise OcrUnavailable("；".join(errors))
        return ""

    def ocr(self, image: Image.Image) -> str:
        return self._run("ocr", image)

    def describe(self, image: Image.Image) -> str:
        return self._run("describe", image)


def build_ocr_engine(settings: Settings, client: OllamaClient) -> OcrEngine:
    engines: list[OcrEngine] = []
    if settings.ocr_engine in ("vlm", "auto"):
        engines.append(VlmOcr(client))
    if settings.ocr_engine in ("ocrmac", "auto"):
        try:
            engines.append(MacVisionOcr())
        except OcrUnavailable:
            if settings.ocr_engine == "ocrmac":
                raise
    return FallbackOcr(engines)
