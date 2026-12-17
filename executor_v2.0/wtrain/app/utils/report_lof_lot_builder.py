"""Two-pass List of Figures (LoF) and List of Tables (LoT) builder."""

from typing import Any, Dict, List, Optional, Tuple
from docx import Document
from docx.shared import Pt, RGBColor

from utils.report_docx_helpers import add_styled_table

NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)
_FIG_PREFIXES = ("figura:", "figure:", "gráfico (", "chart:", "matriz de confusión", "curva")
_SKIP_TBL_PREFIXES = (
    "parámetro de trazabilidad",
    "indicador clave",
    "capítulo / sección",
    "chapter / section",
    "figura / gráfico",
    "figure",
    "tabla / resumen",
    "table",
    "nota de control",
    "regla de ",
    "debug:",
    "[insertar",
    "xai #",
    "lote de entrenamiento",
    "ground truth de ",
    "predicciones sobre ",
)


def collect_figure_captions(doc: Document, limit: int = 30) -> List[str]:
    """Collect ordered figure caption strings added to the document.

    Args:
        doc (Document): Target Word document.
        limit (int): Maximum number of figure entries to include.

    Returns:
        List[str]: Deduplicated list of figure captions.
    """
    captions: List[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt or txt in captions:
            continue
        low = txt.lower()
        if low.startswith(_FIG_PREFIXES):
            captions.append(txt[:96])
            if len(captions) >= limit:
                break
    return captions


def collect_table_entries(doc: Document, limit: int = 20) -> List[Tuple[str, str]]:
    """Collect ordered summary table titles and lookup keys from document tables.

    Args:
        doc (Document): Target Word document.
        limit (int): Maximum number of table entries to include.

    Returns:
        List[Tuple[str, str]]: Pairs of (display_title, search_key).
    """
    entries: List[Tuple[str, str]] = []
    seen_keys = set()
    for tbl in doc.tables:
        if not tbl.rows or len(tbl.rows[0].cells) == 0:
            continue
        col0 = tbl.rows[0].cells[0].text.strip()
        low0 = col0.lower()
        if not col0 or any(low0.startswith(p) for p in _SKIP_TBL_PREFIXES):
            continue
        cols = [c.text.strip() for c in tbl.rows[0].cells[:2] if c.text.strip()]
        key = " ".join(cols).lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        title = " | ".join(cols)[:90]
        entries.append((title, low0[:36]))
        if len(entries) >= limit:
            break
    return entries


def insert_lof_lot_tables(
    doc: Document,
    i18n: Dict[str, Any],
) -> Tuple[Optional[Any], List[str], Optional[Any], List[Tuple[str, str]]]:
    """Insert List of Figures and List of Tables immediately after the TOC.

    Args:
        doc (Document): Target Word document.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        Tuple[Optional[Any], List[str], Optional[Any], List[Tuple[str, str]]]:
            (lof_table, fig_captions, lot_table, tbl_entries).
    """
    toc_title = i18n.get("toc_title", "Table of Contents").strip().lower()
    anchor = None
    for para in doc.paragraphs:
        txt = para.text.strip()
        if para.style.name == "Heading 1" and txt and txt.lower() != toc_title:
            anchor = para
            break
    if anchor is None:
        return None, [], None, []

    fig_captions = collect_figure_captions(doc)
    tbl_entries = collect_table_entries(doc)
    lof_table, lot_table = None, None

    if fig_captions:
        h_lof = anchor.insert_paragraph_before(i18n.get("lof_title", "List of Figures"), style="Heading 1")
        h_lof.paragraph_format.page_break_before = True
        for r in h_lof.runs:
            r.font.name, r.font.bold, r.font.color.rgb = "Calibri", True, NAVY_RGB
        lof_table = add_styled_table(doc, i18n.get("lof_headers", ["Figure", "Page"]), [[c, "—"] for c in fig_captions])
        if lof_table is not None:
            anchor._p.addprevious(lof_table._tbl)

    if tbl_entries:
        h_lot = anchor.insert_paragraph_before(i18n.get("lot_title", "List of Tables"), style="Heading 2")
        if not fig_captions:
            h_lot.paragraph_format.page_break_before = True
        for r in h_lot.runs:
            r.font.name, r.font.bold, r.font.color.rgb = "Calibri", True, NAVY_RGB
        lot_table = add_styled_table(doc, i18n.get("lot_headers", ["Table", "Page"]), [[t, "—"] for t, _ in tbl_entries])
        if lot_table is not None:
            anchor._p.addprevious(lot_table._tbl)

    return lof_table, fig_captions, lot_table, tbl_entries


def populate_lof_lot_page_numbers(
    lof_table: Any,
    fig_captions: List[str],
    lot_table: Any,
    tbl_entries: List[Tuple[str, str]],
    pages_text: List[str],
) -> int:
    """Fill real 1-based PDF page numbers into LoF and LoT tables.

    Args:
        lof_table (Any): python-docx List of Figures table.
        fig_captions (List[str]): Figure captions matching LoF rows.
        lot_table (Any): python-docx List of Tables table.
        tbl_entries (List[Tuple[str, str]]): (display_title, search_key) pairs.
        pages_text (List[str]): Per-page plain text from first-pass PDF.

    Returns:
        int: Total number of LoF and LoT rows matched to a real page.
    """
    if not pages_text:
        return 0
    start_idx = 0
    for i, body in enumerate(pages_text):
        low = body.lower()
        if any(m in low for m in ("tabla de contenidos", "table of contents", "índice de figuras", "list of figures", "índice de tablas", "list of tables")):
            start_idx = i + 1

    matched = 0
    matched += _fill_index_table(lof_table, [c.lower()[:32] for c in fig_captions], pages_text, start_idx)
    matched += _fill_index_table(lot_table, [k for _, k in tbl_entries], pages_text, start_idx)
    return matched


def _fill_index_table(tbl: Any, keys: List[str], pages_text: List[str], start_idx: int) -> int:
    """Populate column 1 of an index table with first matching page index."""
    if tbl is None or not keys:
        return 0
    count = 0
    for idx, key in enumerate(keys):
        row_idx = idx + 1
        if row_idx >= len(tbl.rows) or not key:
            continue
        for page_idx in range(start_idx, len(pages_text)):
            norm = " ".join(pages_text[page_idx].lower().split())
            if key in norm:
                cell = tbl.rows[row_idx].cells[1]
                cell.text = str(page_idx + 1)
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.name, r.font.size, r.font.bold = "Calibri", Pt(9.5), True
                count += 1
                break
    return count
