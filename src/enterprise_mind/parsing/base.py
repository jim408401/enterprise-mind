"""Shared parse-result types and Markdown-to-block helpers."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum


class BlockKind(StrEnum):
    HEADING = "heading"
    TEXT = "text"
    LIST = "list"
    TABLE = "table"
    FIGURE = "figure"  # VLM description of a picture / chart


@dataclass
class Block:
    """One structural unit of a document."""

    kind: BlockKind
    text: str
    page: int | None = None  # 1-based; None for formats without pages (e.g. Word)
    headings: list[str] = field(default_factory=list)  # section path (excluding itself)
    level: int = 0  # heading level, HEADING only
    sheet: str | None = None  # Excel sheet name
    ocr: bool = False  # produced by OCR


@dataclass
class ParsedDocument:
    blocks: list[Block]
    num_pages: int | None = None
    ocr_pages: int = 0


# Parsers report their stage (parsing / ocr / describing) and detail (e.g. "page 3/12")
# so the background task can update the document status
StageCallback = Callable[..., None]


def noop_stage(_stage: str, _detail: str | None = None) -> None:
    return None


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")


def markdown_to_blocks(
    markdown: str,
    page: int | None = None,
    base_headings: list[str] | None = None,
    ocr: bool = False,
) -> list[Block]:
    """Split VLM Markdown output into structured blocks, tracking the section path."""

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    base = list(base_headings or [])

    def path() -> list[str]:
        return base + [t for _, t in stack]

    buf: list[str] = []
    buf_kind: BlockKind | None = None

    def flush() -> None:
        nonlocal buf, buf_kind
        text = "\n".join(buf).strip()
        if text and buf_kind is not None:
            blocks.append(Block(kind=buf_kind, text=text, page=page, headings=path(), ocr=ocr))
        buf, buf_kind = [], None

    lines = _strip_code_fence(markdown).splitlines()
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue

        if m := _HEADING_RE.match(line.strip()):
            flush()
            level, title = len(m.group(1)), m.group(2).strip().strip("#").strip()
            if not title:
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            blocks.append(
                Block(
                    kind=BlockKind.HEADING,
                    text=title,
                    page=page,
                    headings=path(),
                    level=level,
                    ocr=ocr,
                )
            )
            stack.append((level, title))
            continue

        if _TABLE_RE.match(line):
            kind = BlockKind.TABLE
        elif _LIST_RE.match(line):
            kind = BlockKind.LIST
        elif line.strip().startswith(("[Figure]", "[圖表說明]", "[圖表描述]")):  # legacy too
            kind = BlockKind.FIGURE
        else:
            kind = (
                BlockKind.TEXT if buf_kind not in (BlockKind.LIST, BlockKind.FIGURE) else buf_kind
            )

        if buf_kind is not None and kind != buf_kind:
            flush()
        buf_kind = kind
        buf.append(line)

    flush()
    return blocks


def _strip_code_fence(text: str) -> str:
    """Models sometimes wrap output in ```markdown ... ```; strip the fence."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t


def save_parsed(parsed: ParsedDocument, path, signature: dict | None = None) -> None:
    """Store a parse result as JSON for re-chunking and evaluation.

    `signature` records the settings that affect parsing; a later load with a
    different signature is treated as a cache miss."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "signature": signature or {},
        "num_pages": parsed.num_pages,
        "ocr_pages": parsed.ocr_pages,
        "blocks": [{**asdict(b), "kind": b.kind.value} for b in parsed.blocks],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_parsed(path, signature: dict | None = None) -> ParsedDocument | None:
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if signature is not None and data.get("signature") != signature:
        return None
    blocks = [Block(**{**b, "kind": BlockKind(b["kind"])}) for b in data.get("blocks", [])]
    return ParsedDocument(blocks, data.get("num_pages"), data.get("ocr_pages", 0))
