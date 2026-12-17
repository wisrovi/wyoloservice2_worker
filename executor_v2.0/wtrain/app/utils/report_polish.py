"""Word layout polish: blank-page removal, keep-with-next, cantSplit, and XML page numbering."""

from datetime import datetime
from typing import Any
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from utils.report_docx_helpers import _shade_cell, set_cell_image

OFFICIAL_WEB_DOMAIN = "neuralforge.wisrovi.dev"
FOOTER_NAVY = RGBColor(0x0F, 0x17, 0x2A)


def apply_cell_padding(doc: Document) -> None:
    """Set uniform cell margins (top/bottom 70 twips, left/right 110 twips) on tables.

    Args:
        doc (Document): Target Word document.
    """
    for tbl in doc.tables:
        tbl_pr = tbl._tbl.tblPr
        if tbl_pr is not None and tbl_pr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblCellMar") is None:
            mar = parse_xml(
                f'<w:tblCellMar {nsdecls("w")}>'
                f'<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
                f'<w:left w:w="110" w:type="dxa"/><w:right w:w="110" w:type="dxa"/>'
                f'</w:tblCellMar>'
            )
            tbl_pr.append(mar)


def shade_annex_status(table: Any, col_idx: int) -> None:
    """Apply soft green, amber, or slate cell shading based on status label.

    Args:
        table (Any): python-docx Table instance.
        col_idx (int): Column index to shade.
    """
    if table is None:
        return
    for row in table.rows[1:]:
        txt = row.cells[col_idx].text.strip().upper()
        if txt in ("VERIFICADO", "LISTO", "APROBADO"):
            _shade_cell(row.cells[col_idx], "DCFCE7")
        elif txt in ("PARCIAL", "REVISAR", "PENDIENTE"):
            _shade_cell(row.cells[col_idx], "FEF3C7")
        else:
            _shade_cell(row.cells[col_idx], "F1F5F9")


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


def fill_batch_visual_tables(
    doc: Document,
    results_root: str,
    meta: dict,
    ds_stats: dict,
    i18n: dict,
    find_fn: Any,
) -> None:
    """Populate batch preview tables (1, 2, 3) with images and concise expert notes.

    Args:
        doc (Document): Target Word document.
        results_root (str): Worker results directory.
        meta (dict): Study metadata dictionary.
        ds_stats (dict): Dataset split and class statistics.
        i18n (dict): Localized template strings.
        find_fn (Any): File lookup helper function.
    """
    classes = ds_stats.get("classes", ["target"])
    cls_str = ", ".join(classes[:4])
    specs = [
        (1, ("train_batch0.jpg", "labels.jpg"), "batch_train_note"),
        (2, ("val_batch0_labels.jpg",), "batch_val_lbl_note"),
        (3, ("val_batch0_pred.jpg",), "batch_val_pred_note"),
    ]
    for tbl_i, names, key in specs:
        img_p = find_fn(results_root, names)
        set_cell_image(doc.tables[tbl_i], 0, 0, img_p, 4.8)
        if img_p and key in i18n:
            note = i18n[key].format(
                train_cnt=ds_stats["train_count"], val_cnt=ds_stats["val_count"],
                imgsz=meta["imgsz"], mosaic=meta["mosaic"], cls_str=cls_str, fit=float(meta["fitness"]),
            )
            p_note = doc.tables[tbl_i].cell(0, 0).add_paragraph(note)
            for r in p_note.runs:
                r.font.size, r.font.color.rgb = Pt(9), RGBColor(0x33, 0x41, 0x55)


def replace_template_placeholders(doc: Document, classes: list) -> None:
    """Replace template class placeholders across body paragraphs and TOC SDT XML nodes.

    Args:
        doc (Document): Target Word document.
        classes (list): Dataset class names.
    """
    c1 = str(classes[0]) if classes else "Class_1"
    c2 = str(classes[1]) if len(classes) > 1 else c1
    for t_node in doc.element.body.xpath(".//w:t"):
        if t_node.text:
            updated = t_node.text.replace("<Nombre de la clase 1>", c1).replace("<Nombre de la clase 2>", c2)
            if updated != t_node.text:
                t_node.text = updated


def remove_leading_blank_pages(doc: Document) -> None:
    """Remove redundant blank paragraphs while preserving the cover page break.

    Args:
        doc (Document): Target Word document.
    """
    cover_break_kept = False
    for para in list(doc.paragraphs[:28]):
        if para.text.strip():
            continue
        if para._p.xpath(".//w:drawing | .//w:pict"):
            continue
        has_br = bool(para._p.xpath(".//w:br[@w:type='page']"))
        if has_br and not cover_break_kept:
            cover_break_kept = True
            continue
        parent = para._p.getparent()
        if parent is not None:
            parent.remove(para._p)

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
            if para.style.name == "Heading 1" and para.text.strip():
                para.paragraph_format.page_break_before = True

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
