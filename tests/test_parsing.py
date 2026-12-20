from pathlib import Path

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    TableCell,
    TableData,
)

from enterprise_mind.parsing import BlockKind, markdown_to_blocks, parse_file
from enterprise_mind.parsing import pdf as pdf_mod
from enterprise_mind.parsing.docling_parser import docling_to_blocks
from enterprise_mind.parsing.office import parse_docx_basic, rows_to_markdown

from .conftest import FAKE_OCR_MARKDOWN, FakeOcr
from .fixtures import make_docx, make_pdf, make_png, make_xlsx


def _prov(page: int) -> ProvenanceItem:
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))


def _fake_pdf_doc() -> DoclingDocument:
    doc = DoclingDocument(name="handbook")
    doc.add_title("員工手冊", prov=_prov(1))
    doc.add_heading("第一章 請假", level=1, prov=_prov(1))
    doc.add_text(DocItemLabel.TEXT, "特休需提前三天申請。", prov=_prov(1))
    data = TableData(num_rows=2, num_cols=2)
    for r, row in enumerate([["假別", "天數"], ["特休", "7"]]):
        for c, text in enumerate(row):
            data.table_cells.append(
                TableCell(
                    text=text,
                    start_row_offset_idx=r,
                    end_row_offset_idx=r + 1,
                    start_col_offset_idx=c,
                    end_col_offset_idx=c + 1,
                    column_header=r == 0,
                )
            )
    doc.add_table(data=data, prov=_prov(1))
    doc.add_heading("第二章 出差", level=1, prov=_prov(2))
    doc.add_text(DocItemLabel.TEXT, "國內出差日支費 800 元。", prov=_prov(2))
    # 第 3 頁在 Docling 裡只有雜訊，應被 OCR 結果取代
    doc.add_text(DocItemLabel.TEXT, "IGNORED-NOISE", prov=_prov(3))
    return doc


def test_markdown_to_blocks_keeps_structure():
    blocks = markdown_to_blocks(FAKE_OCR_MARKDOWN, page=3, base_headings=["員工手冊"], ocr=True)
    kinds = [b.kind for b in blocks]
    assert kinds == [
        BlockKind.HEADING,
        BlockKind.HEADING,
        BlockKind.TEXT,
        BlockKind.TABLE,
        BlockKind.FIGURE,
    ]
    assert blocks[2].headings == ["員工手冊", "掃描公告", "一、加班規定"]
    assert all(b.page == 3 and b.ocr for b in blocks)
    assert blocks[3].text.count("\n") == 3  # 表頭＋分隔列＋2 列


def test_markdown_strips_code_fence():
    blocks = markdown_to_blocks("```markdown\n# 標題\n內文\n```")
    assert [b.text for b in blocks] == ["標題", "內文"]


def test_docling_to_blocks_headings_pages_tables(settings):
    blocks = docling_to_blocks(_fake_pdf_doc(), settings, FakeOcr(), skip_pages={3})
    texts = [b.text for b in blocks]
    assert "IGNORED-NOISE" not in texts
    table = next(b for b in blocks if b.kind == BlockKind.TABLE)
    assert "假別" in table.text and table.page == 1
    assert table.headings == ["員工手冊", "第一章 請假"]
    travel = next(b for b in blocks if "出差日支費" in b.text)
    assert travel.headings == ["員工手冊", "第二章 出差"] and travel.page == 2


def test_parse_pdf_routes_scanned_pages_to_ocr(tmp_path, settings, monkeypatch):
    path = make_pdf(tmp_path / "handbook.pdf")
    num_pages, scanned = pdf_mod.detect_scanned_pages(path, settings.scanned_page_min_chars)
    assert num_pages == 3 and scanned == {3}

    monkeypatch.setattr(pdf_mod, "convert_with_docling", lambda p, s: _fake_pdf_doc())
    ocr = FakeOcr()
    stages: list[tuple] = []
    parsed = parse_file(path, settings, ocr, on_stage=lambda *a: stages.append(a))

    assert parsed.num_pages == 3 and parsed.ocr_pages == 1
    assert ocr.ocr_calls == 1
    assert ("ocr", "page 1/1") in stages
    page3 = [b for b in parsed.blocks if b.page == 3]
    assert page3 and all(b.ocr for b in page3)
    # 掃描頁延續前一頁的章節路徑
    assert page3[0].headings[:2] == ["員工手冊", "第二章 出差"]
    assert [b.page for b in parsed.blocks] == sorted(b.page for b in parsed.blocks)


def test_parse_docx_with_docling(tmp_path, settings):
    parsed = parse_file(make_docx(tmp_path / "rules.docx"), settings, FakeOcr())
    sick = next(b for b in parsed.blocks if "診斷證明" in b.text)
    assert sick.headings == ["人事規章", "第一章 請假", "1.1 病假"]
    assert any(b.kind == BlockKind.TABLE and "病假" in b.text for b in parsed.blocks)


def test_parse_docx_basic_fallback(tmp_path):
    blocks = parse_docx_basic(make_docx(tmp_path / "rules.docx"))
    sick = next(b for b in blocks if "診斷證明" in b.text)
    assert sick.headings == ["人事規章", "第一章 請假", "1.1 病假"]
    assert any(b.kind == BlockKind.TABLE for b in blocks)
    assert any(b.kind == BlockKind.LIST for b in blocks)


def test_parse_xlsx_per_sheet(tmp_path, settings):
    settings = settings.model_copy(update={"table_rows_per_chunk": 2})
    parsed = parse_file(make_xlsx(tmp_path / "assets.xlsx", rows=5), settings, FakeOcr())
    tables = [b for b in parsed.blocks if b.kind == BlockKind.TABLE]
    assets = [b for b in tables if b.sheet == "設備清單"]
    assert len(assets) == 3  # 5 列，每段 2 列
    assert all(b.text.startswith("| 編號 | 名稱 | 部門 | 價格 |") for b in assets)  # 每段都重複表頭
    assert any(b.sheet == "聯絡人" and "王小明" in b.text for b in tables)
    assert parsed.num_pages == 2


def test_parse_image_uses_ocr(tmp_path, settings):
    ocr = FakeOcr()
    parsed = parse_file(make_png(tmp_path / "notice.png"), settings, ocr)
    assert ocr.ocr_calls == 1 and parsed.ocr_pages == 1
    assert any("46 小時" in b.text for b in parsed.blocks)


def test_rows_to_markdown_escapes_pipes():
    md = rows_to_markdown([["a", "b"], ["x|y", ""]])
    assert "x\\|y" in md and md.splitlines()[1] == "| --- | --- |"


def test_unsupported_extension(settings):
    import pytest

    from enterprise_mind.parsing import UnsupportedFileType

    with pytest.raises(UnsupportedFileType):
        parse_file(Path("a.pptx"), settings, FakeOcr())


def test_picture_description_reports_progress(settings):
    from PIL import Image as PILImage

    doc = _fake_pdf_doc()
    for _ in range(2):
        doc.add_picture(image=None, prov=_prov(1))
    # 用假的 get_image 取代：回傳夠大的圖片
    from docling_core.types.doc import PictureItem

    orig = PictureItem.get_image
    PictureItem.get_image = lambda self, d, prov_index=0: PILImage.new("RGB", (400, 400))
    try:
        stages: list[tuple] = []
        ocr = FakeOcr()
        blocks = docling_to_blocks(doc, settings, ocr, on_stage=lambda *a: stages.append(a))
    finally:
        PictureItem.get_image = orig
    assert stages == [("describing", "1/2 pictures"), ("describing", "2/2 pictures")]
    assert sum(b.kind == BlockKind.FIGURE for b in blocks) == 2
