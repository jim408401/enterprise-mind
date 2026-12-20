"""解析結果的共用資料結構與 Markdown 轉區塊工具。"""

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
    FIGURE = "figure"  # 圖片／圖表的 VLM 描述


@dataclass
class Block:
    """文件中的一個結構單元。"""

    kind: BlockKind
    text: str
    page: int | None = None  # 1 起算；Word 等無頁碼格式為 None
    headings: list[str] = field(default_factory=list)  # 所屬章節路徑（不含自己）
    level: int = 0  # 標題層級，僅 HEADING 使用
    sheet: str | None = None  # Excel 工作表名稱
    ocr: bool = False  # 是否來自 OCR


@dataclass
class ParsedDocument:
    blocks: list[Block]
    num_pages: int | None = None
    ocr_pages: int = 0


# 解析過程回報階段（parsing / ocr / describing）與細節進度（例如「第 3/12 頁」），
# 讓背景任務更新文件狀態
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
    """把 VLM 輸出的 Markdown 拆成結構化區塊，並維護章節路徑。"""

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
        elif line.strip().startswith(("[圖表說明]", "[圖表描述]")):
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
    """模型偶爾會把輸出包在 ```markdown ... ``` 裡，去掉外層圍欄。"""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t


def save_parsed(parsed: ParsedDocument, path) -> None:
    """把解析結果存成 JSON，供重新切塊或評測使用。"""
    import json
    from dataclasses import asdict
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "num_pages": parsed.num_pages,
        "ocr_pages": parsed.ocr_pages,
        "blocks": [{**asdict(b), "kind": b.kind.value} for b in parsed.blocks],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_parsed(path) -> ParsedDocument | None:
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    blocks = [Block(**{**b, "kind": BlockKind(b["kind"])}) for b in data.get("blocks", [])]
    return ParsedDocument(blocks, data.get("num_pages"), data.get("ocr_pages", 0))
