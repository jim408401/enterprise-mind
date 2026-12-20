"""切塊策略。

提供三種策略，可用 EM_CHUNK_STRATEGY 切換，評測時也會拿來互相比較：
- structure（預設）：依文件結構切分，見下方說明
- recursive：遞迴字元切分（段落 → 換行 → 句子 → 字元），類似 LangChain 的
  RecursiveCharacterTextSplitter，不看章節邊界
- fixed：固定長度＋重疊的滑動視窗，完全不看結構

structure 策略的原則：
- 遇到標題就開新塊，chunk 不跨章節，引用時章節資訊才準確
- Excel 不跨工作表
- 同一章節內的段落、條列、表格依序合併，直到接近 chunk_size
- 超長段落依句子切開並保留重疊；超長表格依列切開並重複表頭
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
        """送進 embedding 的文字：加上檔名與章節，讓向量帶有上下文。"""
        head = [f"文件：{filename}"]
        if self.section:
            head.append(f"章節：{self.section}")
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
        # 沒有標點的超長句子直接硬切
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
    # 找出 Markdown 表頭（含分隔列）；表格前若有標題說明文字一併視為表頭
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
    """一串區塊開頭的標題決定章節路徑：取最後一個開頭標題（含其本身）。"""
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

        # 換工作表 → 新塊
        if cur.blocks and block.sheet != cur.blocks[-1].sheet:
            flush()

        if block.kind == BlockKind.HEADING:
            if cur.blocks and not cur.only_headings:
                flush()
            cur.add(block)
            continue

        pending = list(cur.blocks) if cur.only_headings else []
        section = _section_after(cur.blocks) if cur.blocks else list(block.headings)

        # 超長區塊：拆成多塊，第一塊帶上前面的標題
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

        # 目前的塊放不下 → 開新塊，沿用同章節路徑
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
# recursive / fixed：先把所有區塊攤平成一段文字，再依策略切出區間，
# 最後用區間對回原始區塊，補上頁碼、章節等 metadata。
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
    """把 [start, end) 切成每段不超過 size 的連續區間；分隔符號留在前一段的結尾。"""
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
    """把小區間合併到接近 size；新的一塊從上一塊結尾往回帶入不超過 overlap 的區間。"""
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
    raise ValueError(f"未知的切塊策略：{strategy}（可用：{', '.join(STRATEGIES)}）")
