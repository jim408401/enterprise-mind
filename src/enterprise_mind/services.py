"""行程內共用的外部服務（Ollama、OCR、Qdrant）。測試可用 set_services() 換成假物件。"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, get_settings
from .ollama import OllamaClient
from .parsing.ocr import OcrEngine, build_ocr_engine
from .reranker import Reranker, build_reranker
from .vectorstore import VectorStore


@dataclass
class Services:
    settings: Settings
    ollama: OllamaClient
    ocr: OcrEngine
    vectors: VectorStore
    reranker: Reranker


_services: Services | None = None


def build_services(settings: Settings) -> Services:
    ollama = OllamaClient(settings)
    return Services(
        settings=settings,
        ollama=ollama,
        ocr=build_ocr_engine(settings, ollama),
        vectors=VectorStore(settings),
        reranker=build_reranker(settings),
    )


def get_services() -> Services:
    global _services
    if _services is None:
        _services = build_services(get_settings())
    return _services


def set_services(services: Services | None) -> None:
    global _services
    _services = services
