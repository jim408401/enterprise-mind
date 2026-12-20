"""Docling parsing: turn a DoclingDocument into Blocks, keeping heading levels, pages and tables."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import Settings
from .base import Block, BlockKind, StageCallback, noop_stage
from .ocr import OcrEngine, OcrUnavailable

log = logging.getLogger(__name__)

_converter_lock = threading.Lock()


@lru_cache(maxsize=4)
def _get_converter(artifacts_path: str | None, images_scale: float):
    """Build and cache the DocumentConverter (model loading is slow; once per process)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    # OCR is handled by our own engines; keep Docling from downloading OCR models
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.generate_picture_images = True
    opts.images_scale = images_scale
    if artifacts_path:
        opts.artifacts_path = artifacts_path

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def convert_with_docling(path: Path, settings: Settings) -> Any:
    converter = _get_converter(
        str(settings.docling_models_dir) if settings.docling_models_dir else None,
        settings.ocr_render_scale,
    )
    with _converter_lock:  # Docling models are not guaranteed to be thread-safe
        result = converter.convert(str(path))
    return result.document


def docling_to_blocks(
    doc: Any,
    settings: Settings,
    ocr_engine: OcrEngine | None = None,
    skip_pages: set[int] | None = None,
    on_stage: StageCallback = noop_stage,
) -> list[Block]:
    """Walk the document body (no headers/footers) and convert it to Blocks.

    skip_pages: pages handled by OCR instead; Docling's output for them is ignored.
    """
    from docling_core.types.doc import (
        DocItemLabel,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
        TitleItem,
    )

    skip_pages = skip_pages or set()
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []  # (level, title)

    def headings() -> list[str]:
        return [t for _, t in stack]

    def page_of(item: Any) -> int | None:
        prov = getattr(item, "prov", None) or []
        return prov[0].page_no if prov else None

    items = [item for item, _depth in doc.iterate_items()]
    pictures_total = sum(isinstance(i, PictureItem) for i in items)
    pictures_seen = 0

    for item in items:
        page = page_of(item)
        if page is not None and page in skip_pages:
            continue

        if isinstance(item, TitleItem | SectionHeaderItem):
            title = item.text.strip()
            if not title:
                continue
            level = 0 if isinstance(item, TitleItem) else int(getattr(item, "level", 1) or 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            blocks.append(
                Block(BlockKind.HEADING, title, page=page, headings=headings(), level=level)
            )
            stack.append((level, title))

        elif isinstance(item, TableItem):
            md = item.export_to_markdown(doc=doc).strip()
            caption = item.caption_text(doc).strip()
            if caption:
                md = f"{caption}\n\n{md}"
            if md:
                blocks.append(Block(BlockKind.TABLE, md, page=page, headings=headings()))

        elif isinstance(item, PictureItem):
            if not (settings.describe_pictures and ocr_engine):
                continue
            pictures_seen += 1
            image: Image.Image | None = item.get_image(doc)
            if image is None or min(image.size) < settings.picture_min_side:
                continue
            on_stage("describing", f"{pictures_seen}/{pictures_total} pictures")
            try:
                desc = ocr_engine.describe(image).strip()
            except OcrUnavailable as exc:
                log.warning("Describing a picture failed (page %s): %s", page, exc)
                desc = ""
            caption = item.caption_text(doc).strip()
            text = "\n".join(x for x in (caption, desc) if x)
            if text:
                blocks.append(
                    Block(BlockKind.FIGURE, f"[Figure] {text}", page=page, headings=headings())
                )

        elif isinstance(item, TextItem):
            if item.label == DocItemLabel.CAPTION:
                continue  # already merged into a table / picture
            text = item.text.strip()
            if not text:
                continue
            kind = BlockKind.LIST if item.label == DocItemLabel.LIST_ITEM else BlockKind.TEXT
            if kind == BlockKind.LIST:
                marker = getattr(item, "marker", "") or "-"
                text = f"{marker} {text}"
            blocks.append(Block(kind, text, page=page, headings=headings()))

    return blocks
