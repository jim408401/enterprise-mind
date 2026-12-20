"""Chunking strategies.

Three strategies, selectable in Settings (chunk_strategy) and compared by the evaluation:
- structure (default): follows the document structure, see below
- recursive: recursive character splitting (paragraph → line → sentence → character),
  like LangChain's RecursiveCharacterTextSplitter; ignores section boundaries
- fixed: fixed-size sliding window with overlap; ignores structure entirely

The structure strategy:
- a heading starts a new chunk, so chunks never span sections and citations stay precise
- Excel chunks never span worksheets
- paragraphs, lists and tables within a section are merged until close to chunk_size
- long paragraphs are split by sentence with overlap; long tables by row, repeating the header
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from .parsing.base import Block, BlockKind


@dataclass
class Chunk:
    text: str
    index: int = 0
    page_start: int | None = None
    page_end: int | None = None
    headings: list[str] = field(default_factory=list)
    sheet: str | None = None
    kinds: list[str] = field(default_factory=list)
    ocr: bool = False

    @property
    def section(self) -> str:
        return " > ".join(self.headings)

    def embedding_text(self, filename: str) -> str:
        """Text sent to the embedding model: file name and section give the vector context."""
        head = [f"File: {filename}"]
        if self.section:
            head.append(f"Section: {self.section}")
        return "\n".join(head) + "\n\n" + self.text


_SENT_END = re.compile(r"(?<=[。！？；!?;])|(?<=\.)\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p for p in _SENT_END.split(text) if p and p.strip()]
    return parts or [text]


def split_long_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    for sent in split_sentences(text):
        # hard-cut very long runs without punctuation
        while len(sent) > size:
            pieces.append(sent[:size])
            sent = sent[size:]
        pieces.append(sent)

    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap > 0 else ""
            cur = tail + p
        else:
            cur += p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def split_table(md: str, size: int) -> list[str]:
    lines = md.strip().splitlines()
    # find the Markdown table header (with separator row); a caption line before it counts too
    sep = next((i for i, ln in enumerate(lines) if re.match(r"^\s*\|?\s*:?-{3,}", ln)), None)
    if sep is None or len(md) <= size:
        return [md] if len(md) <= size else split_long_text(md, size, 0)
    header = lines[: sep + 1]
    rows = lines[sep + 1 :]
    head_len = sum(len(h) + 1 for h in header)
    out: list[str] = []
    cur: list[str] = []
    cur_len = head_len
    for row in rows:
        if cur and cur_len + len(row) + 1 > size:
            out.append("\n".join(header + cur))
            cur, cur_len = [], head_len
        cur.append(row)
        cur_len += len(row) + 1
    if cur:
        out.append("\n".join(header + cur))
    return out


def _section_after(blocks: list[Block]) -> list[str]:
    """Leading headings of a block run decide the section path (the last leading heading wins)."""
    path = list(blocks[0].headings) if blocks else []
    for b in blocks:
        if b.kind != BlockKind.HEADING:
            break
        path = [*b.headings, b.text]
    return path


class _Builder:
    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.length = 0

    def add(self, b: Block) -> None:
        self.blocks.append(b)
        self.length += len(b.text) + 2

    @property
    def only_headings(self) -> bool:
        return bool(self.blocks) and all(b.kind == BlockKind.HEADING for b in self.blocks)

    def build(self) -> Chunk | None:
        if not self.blocks:
            return None
        pages = [b.page for b in self.blocks if b.page is not None]
        parts = [
            ("#" * max(1, min(b.level + 1, 6)) + " " + b.text)
            if b.kind == BlockKind.HEADING
            else b.text
            for b in self.blocks
        ]
        return Chunk(
            text="\n\n".join(parts).strip(),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            headings=_section_after(self.blocks),
            sheet=self.blocks[0].sheet,
            kinds=sorted({b.kind.value for b in self.blocks}),
            ocr=any(b.ocr for b in self.blocks),
        )


def chunk_blocks(blocks: list[Block], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    cur = _Builder()

    def flush() -> None:
        nonlocal cur
        c = cur.build()
        if c is not None and c.text:
            chunks.append(c)
        cur = _Builder()

    for block in blocks:
        if not block.text.strip():
            continue

        # new worksheet → new chunk
        if cur.blocks and block.sheet != cur.blocks[-1].sheet:
            flush()

        if block.kind == BlockKind.HEADING:
            if cur.blocks and not cur.only_headings:
                flush()
            cur.add(block)
            continue

        pending = list(cur.blocks) if cur.only_headings else []
        section = _section_after(cur.blocks) if cur.blocks else list(block.headings)

        # oversized block: split it; the first piece carries the preceding headings
        if len(block.text) > chunk_size:
            if not pending:
                flush()
            pieces = (
                split_table(block.text, chunk_size)
                if block.kind == BlockKind.TABLE
                else split_long_text(block.text, chunk_size, overlap)
            )
            for i, piece in enumerate(pieces):
                cur = _Builder()
                for h in pending if i == 0 else []:
                    cur.add(h)
                cur.add(_clone(block, piece, headings=section))
                flush()
            continue

        # current chunk is full → start a new one with the same section path
        if cur.blocks and not pending and cur.length + len(block.text) > chunk_size:
            flush()
            cur.add(_clone(block, block.text, headings=section))
            continue

        cur.add(block)

    flush()
    for i, c in enumerate(chunks):
        c.index = i
    return chunks


def _clone(block: Block, text: str, headings: list[str] | None = None) -> Block:
    return Block(
        kind=block.kind,
        text=text,
        page=block.page,
        headings=list(headings if headings is not None else block.headings),
        level=block.level,
        sheet=block.sheet,
        ocr=block.ocr,
    )


# ---------------------------------------------------------------------------
# recursive / fixed: flatten all blocks into one text, cut it into spans, then map the
# spans back to the original blocks to recover page and section metadata.
# ---------------------------------------------------------------------------

ChunkStrategy = Literal["structure", "recursive", "fixed"]
STRATEGIES: tuple[str, ...] = ("structure", "recursive", "fixed")

_RECURSIVE_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", ". ", " ")


@dataclass
class _Span:
    start: int
    end: int
    block: Block


def _flatten(blocks: Sequence[Block]) -> tuple[str, list[_Span]]:
    parts: list[str] = []
    spans: list[_Span] = []
    pos = 0
    for b in blocks:
        text = b.text.strip()
        if not text:
            continue
        if b.kind == BlockKind.HEADING:
            text = "#" * max(1, min(b.level + 1, 6)) + " " + text
        if parts:
            parts.append("\n\n")
            pos += 2
        spans.append(_Span(pos, pos + len(text), b))
        parts.append(text)
        pos += len(text)
    return "".join(parts), spans


def _chunk_from_range(text: str, spans: list[_Span], start: int, end: int) -> Chunk | None:
    body = text[start:end].strip()
    if not body:
        return None
    hit = [sp.block for sp in spans if sp.start < end and sp.end > start]
    if not hit:
        return None
    pages = [b.page for b in hit if b.page is not None]
    first = hit[0]
    headings = (
        [*first.headings, first.text] if first.kind == BlockKind.HEADING else list(first.headings)
    )
    return Chunk(
        text=body,
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        headings=headings,
        sheet=first.sheet,
        kinds=sorted({b.kind.value for b in hit}),
        ocr=any(b.ocr for b in hit),
    )


def _split_range(text: str, start: int, end: int, size: int, seps: Sequence[str]) -> list[tuple]:
    """Split [start, end) into contiguous spans of at most `size`; separators stay at the end of the previous span."""
    if end - start <= size:
        return [(start, end)]
    for i, sep in enumerate(seps):
        if sep not in text[start:end]:
            continue
        pieces: list[tuple[int, int]] = []
        cur = start
        while True:
            j = text.find(sep, cur, end)
            if j < 0:
                break
            pieces.append((cur, j + len(sep)))
            cur = j + len(sep)
        if cur < end:
            pieces.append((cur, end))
        out: list[tuple[int, int]] = []
        for a, b in pieces:
            out.extend(_split_range(text, a, b, size, seps[i + 1 :]) if b - a > size else [(a, b)])
        return out
    return [(a, min(a + size, end)) for a in range(start, end, size)]


def _merge_ranges(pieces: list[tuple[int, int]], size: int, overlap: int) -> list[tuple]:
    """Merge small spans up to about `size`; each new chunk re-includes up to `overlap` from the end of the previous one."""
    chunks: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []
    for p in pieces:
        if cur and p[1] - cur[0][0] > size:
            chunks.append((cur[0][0], cur[-1][1]))
            while cur and (cur[-1][1] - cur[0][0] > overlap or p[1] - cur[0][0] > size):
                cur.pop(0)
        cur.append(p)
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return chunks


def chunk_recursive(blocks: Sequence[Block], chunk_size: int = 800, overlap: int = 120):
    text, spans = _flatten(blocks)
    if not text:
        return []
    pieces = _split_range(text, 0, len(text), chunk_size, _RECURSIVE_SEPARATORS)
    ranges = _merge_ranges(pieces, chunk_size, overlap)
    return _finalize([_chunk_from_range(text, spans, a, b) for a, b in ranges])


def chunk_fixed(blocks: Sequence[Block], chunk_size: int = 800, overlap: int = 120):
    text, spans = _flatten(blocks)
    if not text:
        return []
    step = max(1, chunk_size - max(0, min(overlap, chunk_size - 1)))
    ranges = []
    for a in range(0, len(text), step):
        ranges.append((a, min(a + chunk_size, len(text))))
        if a + chunk_size >= len(text):
            break
    return _finalize([_chunk_from_range(text, spans, a, b) for a, b in ranges])


def _finalize(chunks: list[Chunk | None]) -> list[Chunk]:
    out = [c for c in chunks if c is not None]
    for i, c in enumerate(out):
        c.index = i
    return out


def make_chunks(
    blocks: list[Block], strategy: str = "structure", chunk_size: int = 800, overlap: int = 120
) -> list[Chunk]:
    if strategy == "structure":
        return chunk_blocks(blocks, chunk_size, overlap)
    if strategy == "recursive":
        return chunk_recursive(blocks, chunk_size, overlap)
    if strategy == "fixed":
        return chunk_fixed(blocks, chunk_size, overlap)
    raise ValueError(f"Unknown chunking strategy: {strategy} (available: {', '.join(STRATEGIES)})")
