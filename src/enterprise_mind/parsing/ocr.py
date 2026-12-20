"""Image to text.

- VlmOcr: the vision model in Ollama; also describes charts and pictures
- MacVisionOcr: Apple Vision (macOS only, via ocrmac)
- RapidOcr: RapidOCR on ONNX Runtime; runs on every OS, models ship with the package
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Protocol

from PIL import Image

from ..config import Settings
from ..ollama import OllamaClient, OllamaError

log = logging.getLogger(__name__)

OCR_PROMPT = """You are a document OCR engine. Transcribe all text in this image to Markdown, word for word:
- Keep heading levels (# / ## / ###), paragraphs and lists
- Convert tables to Markdown tables, keeping every row and column
- Keep the original language. Do not translate, summarize or add words
- If the image contains a chart or diagram, add a final line starting with "[Figure]" that describes its type, axes, key numbers and trends
- Output only the transcription, with no preface"""

FIGURE_PROMPT = """Describe this image so it can be found by search in a company knowledge base.
Write in the same language as the text in the image; if there is no text, write in English.
- First say what it is (bar chart, flowchart, architecture diagram, photo, screenshot...)
- List every readable text, label and number
- For charts, explain axes, units, key values and trends; for flowcharts, list the steps in order
- Output only the description, with no preface"""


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


def _lines_from_boxes(items: list[tuple[str, float, float]]) -> str:
    """Join recognised text top-to-bottom, left-to-right; items are (text, top, left)."""
    items.sort(key=lambda r: (round(r[1] / 12), r[2]))
    return "\n".join(t for t, _, _ in items if t.strip())


class MacVisionOcr:
    """Apple Vision framework. Text only: it cannot describe charts."""

    def __init__(self, languages: list[str] | None = None):
        try:
            from ocrmac import ocrmac  # type: ignore[import-not-found]
        except ImportError as exc:
            raise OcrUnavailable("ocrmac only works on macOS") from exc
        self._ocrmac = ocrmac
        self.languages = languages or ["zh-Hant", "zh-Hans", "en-US", "ja-JP", "ko-KR"]

    def ocr(self, image: Image.Image) -> str:
        results = self._ocrmac.OCR(
            image, recognition_level="accurate", language_preference=self.languages
        ).recognize()
        # bbox is (x, y, w, h) with the origin at the bottom left
        return _lines_from_boxes([(t, -(b[1] + b[3]) * 1000, b[0]) for t, _c, b in results])

    def describe(self, image: Image.Image) -> str:
        return ""


class RapidOcr:
    """Cross-platform OCR (Chinese and English models bundled). Text only."""

    _engine = None
    _lock = threading.Lock()

    def __init__(self):
        try:
            import rapidocr  # noqa: F401
        except ImportError as exc:
            raise OcrUnavailable("rapidocr is not installed") from exc

    @classmethod
    def _get(cls):
        with cls._lock:
            if cls._engine is None:
                from rapidocr import RapidOCR

                logging.getLogger("RapidOCR").setLevel(logging.WARNING)
                cls._engine = RapidOCR()
            return cls._engine

    def ocr(self, image: Image.Image) -> str:
        import numpy as np

        result = self._get()(np.array(image.convert("RGB")))
        if not result.txts:
            return ""
        items = []
        for text, box in zip(result.txts, result.boxes, strict=False):
            top = float(min(p[1] for p in box))
            left = float(min(p[0] for p in box))
            items.append((text, top, left))
        return _lines_from_boxes(items)

    def describe(self, image: Image.Image) -> str:
        return ""


class FallbackOcr:
    """Try engines in order; the first non-empty result wins."""

    def __init__(self, engines: list[OcrEngine]):
        if not engines:
            raise OcrUnavailable("No OCR engine available")
        self.engines = engines

    def _run(self, method: str, image: Image.Image) -> str:
        errors: list[str] = []
        for engine in self.engines:
            try:
                text = getattr(engine, method)(image)
            except (OllamaError, OcrUnavailable, OSError, RuntimeError) as exc:
                log.warning("%s.%s failed: %s", type(engine).__name__, method, exc)
                errors.append(f"{type(engine).__name__}: {exc}")
                continue
            if text.strip():
                return text
        if errors and method == "ocr":
            raise OcrUnavailable("; ".join(errors))
        return ""

    def ocr(self, image: Image.Image) -> str:
        return self._run("ocr", image)

    def describe(self, image: Image.Image) -> str:
        return self._run("describe", image)


def builtin_engine() -> OcrEngine:
    """The best non-LLM engine for this OS."""
    if sys.platform == "darwin":
        try:
            return MacVisionOcr()
        except OcrUnavailable:
            pass
    return RapidOcr()


def build_ocr_engine(settings: Settings, client: OllamaClient) -> OcrEngine:
    mode = settings.ocr_engine
    if mode == "vlm":
        return FallbackOcr([VlmOcr(client)])
    if mode == "ocrmac":
        return FallbackOcr([MacVisionOcr()])
    if mode == "rapidocr":
        return FallbackOcr([RapidOcr()])
    engines: list[OcrEngine] = [VlmOcr(client)]
    try:
        engines.append(builtin_engine())
    except OcrUnavailable as exc:
        log.warning("No built-in OCR engine: %s", exc)
    return FallbackOcr(engines)
