"""Word layout polish: blank-page removal, keep-with-next, cantSplit, and XML page numbering."""

from datetime import datetime
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

OFFICIAL_WEB_DOMAIN = "neuralforge.wisrovi.dev"
FOOTER_NAVY = RGBColor(0x0F, 0x17, 0x2A)


def _append_xml_field(paragraph: object, field_name: str) -> None:
    """Append a Word XML dynamic field (e.g. PAGE or NUMPAGES) to a paragraph."""
    run = paragraph.add_run()
    run.font.name, run.font.size, run.font.bold = "Calibri", Pt(8.5), True
    run.font.color.rgb = FOOTER_NAVY
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def remove_leading_blank_pages(doc: Document) -> None:
    """Remove redundant leading empty paragraphs and stray page breaks in memory.

    Args:
        doc (Document): Target Word document.
    """
    removed = 0
    for para in list(doc.paragraphs[:28]):
        if para.text.strip():
            continue
        has_img = bool(para._p.xpath(".//w:drawing | .//w:pict"))
        if has_img:
            continue
        has_br = bool(para._p.xpath(".//w:br[@w:type='page']"))
        if has_br or removed < 12:
            parent = para._p.getparent()
            if parent is not None:
                parent.remove(para._p)
                removed += 1

    consecutive_empty = 0
    for para in list(doc.paragraphs):
        is_empty = not para.text.strip() and not para._p.xpath(".//w:drawing | .//w:pict | .//w:br")
        if is_empty:
            consecutive_empty += 1
            if consecutive_empty > 1:
                parent = para._p.getparent()
                if parent is not None:
                    parent.remove(para._p)
        else:
            consecutive_empty = 0


def polish_word_layout(doc: Document, study_name: str, run_id: str) -> None:
    """Apply cantSplit, heading keep_with_next, elevated footer margin, and page numbers.

    Args:
        doc (Document): Target Word document.
        study_name (str): Study name identifier.
        run_id (str): MLflow run UUID.
    """
    for tbl in doc.tables:
        for row in tbl.rows:
            tr_pr = row._tr.get_or_add_trPr()
            if tr_pr.find(qn("w:cantSplit")) is None:
                tr_pr.append(OxmlElement("w:cantSplit"))

    for para in doc.paragraphs:
        if para.style.name.startswith("Heading"):
            para.paragraph_format.keep_with_next = True
            para.paragraph_format.keep_together = True

    if not doc.sections:
        return
    sec = doc.sections[0]
    sec.bottom_margin = Cm(2.7)
    sec.footer_distance = Cm(1.45)
    footer = sec.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.text = ""
    today = datetime.utcnow().strftime("%d/%m/%Y")
    short_run = (run_id or "local")[:8]
    prefix = f"NeuralForge AI | Estudio: {study_name} | Run: {short_run} | {today} | Pág. "
    r1 = fp.add_run(prefix)
    r1.font.name, r1.font.size, r1.font.bold = "Calibri", Pt(8.5), True
    r1.font.color.rgb = FOOTER_NAVY
    _append_xml_field(fp, "PAGE")
    r_mid = fp.add_run(" / ")
    r_mid.font.name, r_mid.font.size, r_mid.font.bold = "Calibri", Pt(8.5), True
    r_mid.font.color.rgb = FOOTER_NAVY
    _append_xml_field(fp, "NUMPAGES")
    r2 = fp.add_run(f" | {OFFICIAL_WEB_DOMAIN}")
    r2.font.name, r2.font.size, r2.font.bold = "Calibri", Pt(8.5), True
    r2.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
