"""Two-pass Table of Contents builder with real PDF page numbers."""

import subprocess
from typing import Any, Dict, List, Optional, Tuple
from docx import Document
from docx.shared import Pt, RGBColor

from utils.report_docx_helpers import add_styled_table

NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)


def collect_document_headings(doc: Document) -> List[str]:
    """Collect non-empty Heading 1 titles in document order.

    Args:
        doc (Document): Target Word document.

    Returns:
        List[str]: Ordered list of unique Heading 1 titles.
    """
    titles: List[str] = []
    for para in doc.paragraphs:
        if para.style.name == "Heading 1":
            txt = para.text.strip()
            if txt and txt not in titles:
                titles.append(txt)
    return titles


def insert_toc_table(doc: Document, i18n: Dict[str, Any]) -> Tuple[Optional[Any], List[str]]:
    """Insert a Table of Contents section before the first Heading 1.

    Args:
        doc (Document): Target Word document.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        Tuple[Optional[Any], List[str]]: Created python-docx Table and ordered heading titles.
    """
    titles = collect_document_headings(doc)
    if not titles:
        return None, []

    anchor = None
    for para in doc.paragraphs:
        if para.style.name == "Heading 1" and para.text.strip():
            anchor = para
            break
    if anchor is None:
        return None, []

    toc_title = i18n.get("toc_title", "Table of Contents")
    h = anchor.insert_paragraph_before(toc_title, style="Heading 1")
    h.paragraph_format.page_break_before = True
    for r in h.runs:
        r.font.name, r.font.bold, r.font.color.rgb = "Calibri", True, NAVY_RGB

    rows = [[t, "—"] for t in titles]
    headers = i18n.get("toc_headers", ["Chapter / Section", "Page"])
    tbl = add_styled_table(doc, headers, rows)
    if tbl is not None:
        anchor._p.addprevious(tbl._tbl)
    return tbl, titles


def extract_pdf_pages_text(pdf_path: str) -> List[str]:
    """Extract per-page plain text from a compiled PDF via pdftotext.

    Args:
        pdf_path (str): Compiled PDF file path.

    Returns:
        List[str]: Text extracted per PDF page.
    """
    try:
        proc = subprocess.run(
            ["pdftotext", pdf_path, "-"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        raw = proc.stdout.decode("utf-8", errors="ignore")
        return raw.split("\x0c")
    except (OSError, subprocess.SubprocessError):
        return []


def populate_toc_page_numbers(
    toc_table: Any,
    titles: List[str],
    pages_text: List[str],
) -> int:
    """Fill real 1-based page numbers into the TOC table from extracted PDF pages.

    Args:
        toc_table (Any): python-docx Table created by insert_toc_table.
        titles (List[str]): Ordered chapter titles.
        pages_text (List[str]): Per-page text extracted from the first-pass PDF.

    Returns:
        int: Count of headings matched with a real page number.
    """
    if toc_table is None or not titles or not pages_text:
        return 0

    start_idx = 0
    for i, page_body in enumerate(pages_text):
        low_hdr = page_body.lower()
        if "tabla de contenidos" in low_hdr or "table of contents" in low_hdr:
            start_idx = i + 1

    matched = 0
    for idx, title in enumerate(titles):
        row_idx = idx + 1
        if row_idx >= len(toc_table.rows):
            break
        key = title.split("\n")[0].strip().lower()
        found_page = ""
        for page_idx in range(start_idx, len(pages_text)):
            low = pages_text[page_idx].lower()
            if key and key[:28] in " ".join(low.split()):
                found_page = str(page_idx + 1)
                break
        if found_page:
            cell = toc_table.rows[row_idx].cells[1]
            cell.text = found_page
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.name, r.font.size, r.font.bold = "Calibri", Pt(9.5), True
            matched += 1
    return matched
