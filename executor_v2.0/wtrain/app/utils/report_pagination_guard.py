"""Strict widow/orphan, keep_with_next, repeating table-header, and PDF integrity guard."""

import json
import os
import re
from typing import Any, Callable, Dict, List

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Pt, RGBColor

NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)
_CAPTION_PREFIXES = ("figura:", "figure:", "gráfico (", "chart:", "xai #")


def apply_dynamic_chapter_header(doc: Document, study_name: str) -> None:
    """Add a right-aligned dynamic StyleRef Heading 1 header on interior pages.

    Args:
        doc (Document): Target Word document.
        study_name (str): Study name identifier.
    """
    for sec in doc.sections:
        sec.different_first_page_header_footer = True
        p = sec.header.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_pre = p.add_run(f"{study_name}  |  ")
        r_pre.font.name, r_pre.font.size, r_pre.font.color.rgb = "Calibri", Pt(8.5), RGBColor(0x64, 0x74, 0x8B)
        r_fld = p.add_run()
        r_fld.font.name, r_fld.font.size, r_fld.font.bold, r_fld.font.color.rgb = "Calibri", Pt(8.5), True, NAVY_RGB
        t_el = OxmlElement("w:t")
        t_el.text = "NeuralForge AI"
        for node in (
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'),
            parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> STYLEREF "Heading 1" \\* MERGEFORMAT </w:instrText>'),
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'),
            t_el,
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'),
        ):
            r_fld._r.append(node)


def enforce_strict_widow_orphan_control(doc: Document) -> int:
    """Apply widow/orphan control, keep_with_next on headings/figures/captions, and tblHeader.

    Args:
        doc (Document): Target Word document.

    Returns:
        int: Number of paragraphs protected with keep_with_next.
    """
    protected = 0
    for para in doc.paragraphs:
        fmt = para.paragraph_format
        fmt.widow_control = True
        style_name = para.style.name if para.style else ""
        low = para.text.strip().lower()
        has_img = bool(para._p.xpath(".//w:drawing | .//w:pict"))
        is_cap = low.startswith(_CAPTION_PREFIXES) or bool(
            para.runs and para.runs[0].bold and para.runs[0].font.size == Pt(9.5) and len(low) > 4
        )
        if style_name in ("Heading 1", "Heading 2", "Heading 3") or has_img or is_cap:
            fmt.keep_with_next = True
            fmt.keep_together = True
            protected += 1

    for tbl in doc.tables:
        for r_idx, row in enumerate(tbl.rows):
            tr_pr = row._tr.get_or_add_trPr()
            if not tr_pr.xpath("./w:cantSplit"):
                tr_pr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            if r_idx == 0 and len(tbl.rows) > 1 and not tr_pr.xpath("./w:tblHeader"):
                tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.widow_control = True
    return protected


_PLACEHOLDER_RE = re.compile(r"<[A-Z0-9_]{3,}>|\{\{[A-Za-z0-9_]+\}\}")


def validate_pdf_integrity(
    pdf_path: str,
    report_dir: str,
    extract_pages_fn: Callable[[str], List[str]],
    min_pages: int = 15,
    min_bytes: int = 500 * 1024,
) -> Dict[str, Any]:
    """Validate compiled PDF page count, byte size, and zero leftover template placeholders.

    Args:
        pdf_path (str): Path to the compiled PDF file.
        report_dir (str): Directory where pdf_integrity_report.json will be written.
        extract_pages_fn (Callable[[str], List[str]]): Function returning per-page extracted text.
        min_pages (int, optional): Minimum required page count exclusive threshold. Defaults to 15.
        min_bytes (int, optional): Minimum required file size in bytes. Defaults to 512000.

    Returns:
        Dict[str, Any]: Integrity audit summary including pass/fail status.
    """
    exists = bool(pdf_path and os.path.isfile(pdf_path))
    size_bytes = os.path.getsize(pdf_path) if exists else 0
    pages_text = extract_pages_fn(pdf_path) if exists else []
    page_count = len(pages_text)
    placeholders: List[str] = []
    for txt in pages_text:
        for hit in _PLACEHOLDER_RE.findall(txt or ""):
            if hit not in placeholders:
                placeholders.append(hit)
    passed = bool(exists and page_count > min_pages and size_bytes > min_bytes and not placeholders)
    summary: Dict[str, Any] = {
        "passed": passed,
        "pdf_exists": exists,
        "page_count": page_count,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "placeholders_found": placeholders,
        "min_pages_required": min_pages + 1,
        "min_bytes_required": min_bytes,
    }
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
        with open(os.path.join(report_dir, "pdf_integrity_report.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    return summary
