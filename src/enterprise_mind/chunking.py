"""依文件結構切塊。

原則：
- 遇到標題就開新塊，chunk 不跨章節，引用時章節資訊才準確
- Excel 不跨工作表
- 同一章節內的段落、條列、表格依序合併，直到接近 chunk_size
- 超長段落依句子切開並保留重疊；超長表格依列切開並重複表頭
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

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
