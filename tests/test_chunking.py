from enterprise_mind.chunking import chunk_blocks, split_long_text, split_table
from enterprise_mind.parsing.base import Block, BlockKind


def H(text, level=1, headings=(), page=1):
    return Block(BlockKind.HEADING, text, page=page, headings=list(headings), level=level)


def T(text, headings=(), page=1, kind=BlockKind.TEXT, sheet=None):
    return Block(kind, text, page=page, headings=list(headings), sheet=sheet)


def test_chunks_do_not_cross_sections():
    blocks = [
        H("第一章", 1),
        T("甲" * 50, ["第一章"]),
        H("第二章", 1, page=2),
        T("乙" * 50, ["第二章"], page=2),
    ]
    chunks = chunk_blocks(blocks, chunk_size=800)
    assert len(chunks) == 2
    assert chunks[0].headings == ["第一章"] and chunks[0].text.startswith("## 第一章")
    assert chunks[1].headings == ["第二章"] and chunks[1].page_start == 2
    assert [c.index for c in chunks] == [0, 1]


def test_consecutive_headings_merge_into_next_chunk():
    blocks = [H("第一章", 1), H("1.1 節", 2, ["第一章"]), T("內容", ["第一章", "1.1 節"])]
    [chunk] = chunk_blocks(blocks)
    assert chunk.headings == ["第一章", "1.1 節"]
    assert "第一章" in chunk.text and "內容" in chunk.text


def test_small_blocks_merge_until_size_and_keep_section():
    blocks = [H("規章", 1)] + [T("段落" * 20, ["規章"], page=i) for i in range(1, 6)]
    chunks = chunk_blocks(blocks, chunk_size=100)
    assert len(chunks) > 1
    assert all(c.headings == ["規章"] for c in chunks)
    assert all(len(c.text) <= 120 for c in chunks)


def test_long_text_split_with_overlap():
    text = "".join(f"這是第{i}句話，內容足夠長。" for i in range(60))
    pieces = split_long_text(text, size=100, overlap=20)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)
    assert pieces[0][-10:] in pieces[1]  # 有重疊


def test_long_table_split_repeats_header():
    md = "| 名稱 | 值 |\n| --- | --- |\n" + "\n".join(f"| 項目{i} | {i} |" for i in range(50))
    parts = split_table(md, size=120)
    assert len(parts) > 1
    assert all(p.startswith("| 名稱 | 值 |\n| --- | --- |") for p in parts)
    rows = sum(len(p.splitlines()) - 2 for p in parts)
    assert rows == 50


def test_long_block_in_section_keeps_heading_and_pages():
    long = "".join(f"第{i}條規定說明。" for i in range(100))
    blocks = [H("附則", 1, page=4), T(long, ["附則"], page=4)]
    chunks = chunk_blocks(blocks, chunk_size=200, overlap=0)
    assert len(chunks) > 2
    assert chunks[0].text.startswith("## 附則")
    assert all(c.headings == ["附則"] and c.page_start == 4 for c in chunks)


def test_sheets_never_share_chunk():
    blocks = [
        T("| a |\n| --- |\n| 1 |", kind=BlockKind.TABLE, sheet="S1"),
        T("| b |\n| --- |\n| 2 |", kind=BlockKind.TABLE, sheet="S2"),
    ]
    chunks = chunk_blocks(blocks)
    assert [c.sheet for c in chunks] == ["S1", "S2"]


def test_embedding_text_includes_context():
    [chunk] = chunk_blocks([H("請假", 1), T("內容", ["請假"])])
    emb = chunk.embedding_text("人事規章.docx")
    assert emb.startswith("File: 人事規章.docx\nSection: 請假")
