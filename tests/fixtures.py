"""測試用文件產生器。"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw


def make_docx(path: Path, extra: str = "") -> Path:
    import docx

    d = docx.Document()
    d.add_heading("人事規章", 0)
    d.add_heading("第一章 請假", 1)
    d.add_paragraph("員工請特休需提前三天於系統申請，經主管核准後生效。" + extra)
    d.add_paragraph("事假每年上限 14 天", style="List Bullet")
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("假別", "天數"), ("特休", "7"), ("病假", "30")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.add_heading("1.1 病假", 2)
    d.add_paragraph("病假超過三天需附醫院診斷證明。")
    d.add_heading("第二章 出差", 1)
    d.add_paragraph("國內出差日支費 800 元。")
    d.save(str(path))
    return path


def make_xlsx(path: Path, rows: int = 5) -> Path:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "設備清單"
    ws.append(["編號", "名稱", "部門", "價格"])
    for i in range(rows):
        ws.append([f"A{i:03d}", f"筆電 {i}", "IT", 35000 + i])
    ws2 = wb.create_sheet("聯絡人")
    ws2.append(["姓名", "分機"])
    ws2.append(["王小明", 1234])
    wb.save(str(path))
    return path


def text_image(text: str = "SCANNED", size=(800, 1000)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((50, 50), text, fill="black")
    return img


def make_png(path: Path) -> Path:
    text_image().save(path)
    return path


def make_pdf(path: Path) -> Path:
    """第 1、2 頁是文字頁，第 3 頁只有一張圖片（模擬掃描頁）。"""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("Helvetica", 12)
    c.drawString(72, 800, "Employee Handbook - Chapter 1 Leave policy and annual leave rules.")
    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(72, 800, "Chapter 2 Travel policy: domestic allowance is 800 per day.")
    c.showPage()
    buf = io.BytesIO()
    text_image().save(buf, format="PNG")
    buf.seek(0)
    c.drawImage(ImageReader(buf), 0, 0, width=A4[0], height=A4[1])
    c.showPage()
    c.save()
    return path
