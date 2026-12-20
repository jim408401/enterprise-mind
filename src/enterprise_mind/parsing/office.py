"""Word / Excel / image parsing."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from ..config import Settings
from .base import Block, BlockKind, ParsedDocument, StageCallback, markdown_to_blocks, noop_stage
from .docling_parser import convert_with_docling, docling_to_blocks
from .ocr import OcrEngine

log = logging.getLogger(__name__)


# ---------------- Word ----------------


def parse_docx(
    path: Path, settings: Settings, ocr_engine: OcrEngine, on_stage: StageCallback = noop_stage
) -> ParsedDocument:
    """Docling first (keeps structure and embedded pictures); python-docx as a fallback."""
    on_stage("parsing")
    try:
        doc = convert_with_docling(path, settings)
        blocks = docling_to_blocks(doc, settings, ocr_engine, on_stage=on_stage)
        if blocks:
            return ParsedDocument(blocks=blocks)
        log.warning("Docling returned no content for %s; falling back to python-docx", path.name)
    except Exception as exc:  # noqa: BLE001 - any Docling failure falls back
        log.warning("Docling failed on %s; falling back to python-docx: %s", path.name, exc)
    return ParsedDocument(blocks=parse_docx_basic(path))


def parse_docx_basic(path: Path) -> list[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []

    def headings() -> list[str]:
        return [t for _, t in stack]

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            level = _heading_level(style)
            if level is not None:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                blocks.append(Block(BlockKind.HEADING, text, headings=headings(), level=level))
                stack.append((level, text))
            elif "List" in style:
                blocks.append(Block(BlockKind.LIST, f"- {text}", headings=headings()))
            else:
                blocks.append(Block(BlockKind.TEXT, text, headings=headings()))
        elif tag == "tbl":
            table = Table(child, document)
            rows = [
                [cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows
            ]
            md = rows_to_markdown(rows)
            if md:
                blocks.append(Block(BlockKind.TABLE, md, headings=headings()))
    return blocks


def _heading_level(style: str) -> int | None:
    s = style.lower()
    if s == "title":
        return 0
    for prefix in ("heading ", "標題 "):  # English and Chinese Word heading styles
        if s.startswith(prefix):
            try:
                return int(s[len(prefix) :].strip())
            except ValueError:
                return 1
    return None


# ---------------- Excel ----------------


def rows_to_markdown(rows: list[list[str]]) -> str:
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    def esc(c: str) -> str:
        return c.replace("|", "\\|")

    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _cell_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().replace("\n", " ")


def parse_xlsx(
    path: Path, settings: Settings, ocr_engine: OcrEngine, on_stage: StageCallback = noop_stage
) -> ParsedDocument:
    """Read each worksheet with openpyxl. Each sheet is one "page"; long tables are split
    by rows and repeat the header."""
    import openpyxl

    on_stage("parsing")
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    blocks: list[Block] = []
    try:
        for idx, ws in enumerate(wb.worksheets, start=1):
            rows = [[_cell_str(v) for v in row] for row in ws.iter_rows(values_only=True)]
            rows = [r for r in rows if any(r)]
            if not rows:
                continue
            # drop fully empty columns
            width = max(len(r) for r in rows)
            rows = [r + [""] * (width - len(r)) for r in rows]
            keep = [j for j in range(width) if any(r[j] for r in rows)]
            rows = [[r[j] for j in keep] for r in rows]

            header, body = rows[0], rows[1:]
            blocks.append(Block(BlockKind.HEADING, ws.title, page=idx, level=1, sheet=ws.title))
            n = max(1, settings.table_rows_per_chunk)
            for start in range(0, max(len(body), 1), n):
                part = body[start : start + n]
                md = rows_to_markdown([header, *part])
                if md:
                    blocks.append(
                        Block(BlockKind.TABLE, md, page=idx, headings=[ws.title], sheet=ws.title)
                    )
        return ParsedDocument(blocks=blocks, num_pages=len(wb.worksheets))
    finally:
        wb.close()


# ---------------- Images ----------------


def parse_image(
    path: Path, settings: Settings, ocr_engine: OcrEngine, on_stage: StageCallback = noop_stage
) -> ParsedDocument:
    on_stage("ocr")
    with Image.open(path) as img:
        img.load()
        md = ocr_engine.ocr(img)
    return ParsedDocument(blocks=markdown_to_blocks(md, page=1, ocr=True), num_pages=1, ocr_pages=1)
