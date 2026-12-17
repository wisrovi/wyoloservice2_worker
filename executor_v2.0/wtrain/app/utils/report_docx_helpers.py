"""Editorial Word (.docx) formatting helpers following NeuralForge AI brand guidelines."""

import os
from typing import Any, List
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

NAVY_HEX = "0F172A"
ICE_HEX = "F8FAFC"
NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)
BLUE_RGB = RGBColor(0x3B, 0x82, 0xF6)
SLATE_RGB = RGBColor(0x33, 0x41, 0x55)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)


def create_neuralforge_document() -> Document:
    """Initialize an A4 Word document with official NeuralForge AI margins and typography.

    Returns:
        Document: Configured python-docx Document instance.
    """
    doc = Document()
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(2.5), Cm(2.2)
        section.left_margin, section.right_margin = Cm(2.5), Cm(2.5)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = SLATE_RGB
    return doc


def add_section_heading(doc: Document, title: str, level: int = 1) -> None:
    """Append a styled heading using the NeuralForge AI color hierarchy.

    Args:
        doc (Document): Target Word document.
        title (str): Heading text.
        level (int): Heading level (1, 2, or 3).
    """
    heading = doc.add_heading(title, level=level)
    sizes = {1: 16, 2: 13}
    for run in heading.runs:
        run.font.name, run.font.bold = "Calibri", True
        run.font.color.rgb = NAVY_RGB if level == 1 else BLUE_RGB
        run.font.size = Pt(sizes.get(level, 11))


def _shade_cell(cell: object, fill_hex: str) -> None:
    """Apply background shading color to a table cell.

    Args:
        cell (object): python-docx table cell.
        fill_hex (str): 6-character hex RGB color.
    """
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shading)


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
) -> Any:
    """Insert a clean, repeating-header NeuralForge AI styled table.

    Args:
        doc (Document): Target Word document.
        headers (List[str]): Column header labels.
        rows (List[List[str]]): Table data rows.

    Returns:
        Any: Created python-docx Table instance, or None if headers is empty.
    """
    if not headers:
        return None
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_row = table.rows[0]
    tr_pr = hdr_row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))

    for idx, label in enumerate(headers):
        cell = hdr_row.cells[idx]
        _shade_cell(cell, NAVY_HEX)
        para = cell.paragraphs[0]
        run = para.add_run(str(label))
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.add_row().cells
        for c_idx in range(len(headers)):
            val = str(row_vals[c_idx]) if c_idx < len(row_vals) else ""
            if r_idx % 2 == 1:
                _shade_cell(row_cells[c_idx], ICE_HEX)
            para = row_cells[c_idx].paragraphs[0]
            run = para.add_run(val)
            run.font.size = Pt(9.0)
            run.font.color.rgb = SLATE_RGB
    return table


def add_image_block(
    doc: Document,
    image_path: str,
    caption: str,
    explanation: str,
    width_inches: float = 5.8,
) -> None:
    """Embed an image with caption and VLM/metric explanation if file exists.

    Args:
        doc (Document): Target Word document.
        image_path (str): Path to local image file.
        caption (str): Figure title/caption.
        explanation (str): Descriptive analysis paragraph for the figure.
        width_inches (float): Target display width in inches.
    """
    if not image_path or not os.path.isfile(image_path):
        return
    doc.add_picture(image_path, width=Inches(width_inches))
    cap_p = doc.add_paragraph()
    cap_run = cap_p.add_run(caption)
    cap_run.bold = True
    cap_run.font.size = Pt(9.5)
    cap_run.font.color.rgb = NAVY_RGB

    if explanation:
        exp_p = doc.add_paragraph(explanation)
        for run in exp_p.runs:
            run.font.size, run.font.color.rgb = Pt(10.0), SLATE_RGB


def set_paragraph_text(doc: Document, idx: int, text: str) -> None:
    """Safely replace text of a paragraph index while keeping template style intact.

    Args:
        doc (Document): Target Word document.
        idx (int): Paragraph index.
        text (str): Replacement text.
    """
    if 0 <= idx < len(doc.paragraphs):
        doc.paragraphs[idx].text = text


def set_cell_text(table: Any, row_idx: int, col_idx: int, text: str) -> None:
    """Safely replace cell text inside a Word table.

    Args:
        table (Any): python-docx Table object.
        row_idx (int): Target row index.
        col_idx (int): Target column index.
        text (str): Replacement text.
    """
    if row_idx < len(table.rows) and col_idx < len(table.rows[row_idx].cells):
        table.rows[row_idx].cells[col_idx].text = str(text)


def set_cell_image(table: Any, row_idx: int, col_idx: int, img_path: str, width_in: float = 5.4) -> None:
    """Insert an image into a Word table cell if the file exists.

    Args:
        table (Any): python-docx Table object.
        row_idx (int): Target row index.
        col_idx (int): Target column index.
        img_path (str): Path to local image file.
        width_in (float): Target display width in inches.
    """
    if not img_path or not os.path.isfile(img_path):
        return
    if row_idx < len(table.rows) and col_idx < len(table.rows[row_idx].cells):
        cell = table.rows[row_idx].cells[col_idx]
        cell.text = ""
        cell.paragraphs[0].add_run().add_picture(img_path, width=Inches(width_in))


def sanitize_and_enable_toc(doc: Document) -> None:
    """Round float twips in XML margins and enable automatic TOC updates on open.

    Args:
        doc (Document): Loaded Word document.
    """
    for section in doc.sections:
        for tag in ("w:pgMar", "w:pgSz"):
            el = section._sectPr.find(qn(tag))
            if el is not None:
                for attr, val in list(el.attrib.items()):
                    if "." in val:
                        el.set(attr, str(int(round(float(val)))))
    if doc.settings.element.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        doc.settings.element.append(upd)
