"""PDF parsing: detect scanned pages; text pages go through Docling, scanned pages through OCR."""

from __future__ import annotations

import logging
from pathlib import Path

import pypdfium2 as pdfium

from ..config import Settings
from .base import Block, ParsedDocument, StageCallback, markdown_to_blocks, noop_stage
from .docling_parser import convert_with_docling, docling_to_blocks
from .ocr import OcrEngine

log = logging.getLogger(__name__)


def detect_scanned_pages(path: Path, min_chars: int) -> tuple[int, set[int]]:
    """Return (page count, set of 1-based scanned page numbers)."""
    pdf = pdfium.PdfDocument(str(path))
    try:
        scanned: set[int] = set()
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            text = textpage.get_text_range() or ""
            textpage.close()
            page.close()
            if len("".join(text.split())) < min_chars:
                scanned.add(i + 1)
        return len(pdf), scanned
    finally:
        pdf.close()


def render_pages(path: Path, pages: set[int], scale: float):
    pdf = pdfium.PdfDocument(str(path))
    try:
        for page_no in sorted(pages):
            page = pdf[page_no - 1]
            image = page.render(scale=scale).to_pil()
            page.close()
            yield page_no, image
    finally:
        pdf.close()


def parse_pdf(
    path: Path,
    settings: Settings,
    ocr_engine: OcrEngine,
    on_stage: StageCallback = noop_stage,
) -> ParsedDocument:
    num_pages, scanned = detect_scanned_pages(path, settings.scanned_page_min_chars)
    log.info("%s: %d pages, %d scanned", path.name, num_pages, len(scanned))

    blocks: list[Block] = []
    if len(scanned) < num_pages:
        on_stage("parsing")
        doc = convert_with_docling(path, settings)
        blocks = docling_to_blocks(doc, settings, ocr_engine, skip_pages=scanned, on_stage=on_stage)

    if scanned:
        for k, (page_no, image) in enumerate(
            render_pages(path, scanned, settings.ocr_render_scale), start=1
        ):
            on_stage("ocr", f"page {k}/{len(scanned)}")
            # carry the previous page's section path so scanned chunks keep section info
            prev = [b for b in blocks if b.page is not None and b.page < page_no]
            base = (
                (prev[-1].headings + ([prev[-1].text] if prev[-1].kind == "heading" else []))
                if prev
                else []
            )
            md = ocr_engine.ocr(image)
            page_blocks = markdown_to_blocks(md, page=page_no, base_headings=base, ocr=True)
            blocks.extend(page_blocks)
        blocks.sort(key=lambda b: b.page or 0)  # stable sort keeps the order within a page

    return ParsedDocument(blocks=blocks, num_pages=num_pages, ocr_pages=len(scanned))
