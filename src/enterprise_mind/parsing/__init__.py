"""Parsing entry point: dispatch to a parser by file extension."""

from __future__ import annotations

from pathlib import Path

from ..config import Settings
from .base import Block, BlockKind, ParsedDocument, StageCallback, markdown_to_blocks, noop_stage
from .ocr import OcrEngine
from .office import parse_docx, parse_image, parse_xlsx
from .pdf import parse_pdf

__all__ = [
    "Block",
    "BlockKind",
    "ParsedDocument",
    "UnsupportedFileType",
    "markdown_to_blocks",
    "parse_file",
]


class UnsupportedFileType(ValueError):
    pass


_PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
}


def parse_file(
    path: Path,
    settings: Settings,
    ocr_engine: OcrEngine,
    on_stage: StageCallback = noop_stage,
    suffix: str | None = None,
) -> ParsedDocument:
    ext = (suffix or path.suffix).lower()
    parser = _PARSERS.get(ext)
    if parser is None:
        raise UnsupportedFileType(f"Unsupported file type: {ext}")
    return parser(path, settings, ocr_engine, on_stage)
