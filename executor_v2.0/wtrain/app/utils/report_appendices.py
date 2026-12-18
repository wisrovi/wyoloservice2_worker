"""Append XAI heatmap gallery and all extras visual appendices to Word report."""

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
from docx import Document
from docx.shared import Inches, Pt

from utils.chart_explainer import explain_extras_chart, explain_xai_sample
from utils.extras_formatter import format_extras_section
from utils.report_docx_helpers import _shade_cell, add_image_block, add_section_heading, add_styled_table, NAVY_HEX, RGBColor, SLATE_RGB
from utils.study_telemetry_reader import load_json_dict
from utils.xai_fp_fn_diagnoser import build_xai_fp_fn_summary_rows, diagnose_eigencam_fp_fn


def _add_xai_pair_card(
    doc: Document,
    idx: int,
    fname: str,
    clean_p: str,
    heat_p: str,
    explanation: str,
) -> None:
    """Render Original vs Eigen-CAM Heatmap side-by-side in a styled 2-column card."""
    has_clean = bool(clean_p and clean_p != heat_p and os.path.isfile(clean_p))
    if not has_clean:
        add_image_block(doc, heat_p, f"XAI #{idx + 1} (Eigen-CAM Heatmap): {fname}", explanation, width_inches=4.8)
        return
    tbl = doc.add_table(rows=2, cols=2)
    tbl.style = "Table Grid"
    for c_i, label in enumerate([f"XAI #{idx + 1} Original: {fname}", "Eigen-CAM Heatmap"]):
        cell = tbl.rows[0].cells[c_i]
        _shade_cell(cell, NAVY_HEX)
        run = cell.paragraphs[0].add_run(label)
        run.bold, run.font.size = True, Pt(9.0)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for c_i, img_p in enumerate([clean_p, heat_p]):
        cell = tbl.rows[1].cells[c_i]
        cell.text = ""
        if os.path.isfile(img_p):
            cell.paragraphs[0].add_run().add_picture(img_p, width=Inches(2.7))
    exp_p = doc.add_paragraph(explanation)
    for r in exp_p.runs:
        r.font.size, r.font.color.rgb = Pt(9.5), SLATE_RGB


def append_xai_and_extras_appendices(
    doc: Document,
    results_root: str,
    xai_pairs: List[Tuple[str, str, str]],
    i18n: Dict[str, str],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Append Annex A (all XAI heatmaps with VLM explanations) and Annex B (all extras charts).

    Args:
        doc (Document): Word document populated from official template.
        results_root (str): Worker results root directory.
        xai_pairs (List[Tuple[str, str, str]]): List of (filename, clean_path, heatmap_path).
        i18n (Dict[str, str]): Localized prompts dictionary.

    Returns:
        Tuple[List[Dict[str, str]], List[Dict[str, str]]]: XAI entries and extras appendix summaries.
    """
    doc.add_page_break()
    add_section_heading(doc, i18n.get("annex_a_title", "Annex A: Explained XAI Heatmaps"), level=1)
    fp_fn_rows = build_xai_fp_fn_summary_rows(xai_pairs)
    if fp_fn_rows:
        add_section_heading(doc, i18n.get("xai_fp_fn_title", "Annex A.0: FP vs FN Activation Diagnosis"), level=2)
        add_styled_table(doc, i18n.get("xai_fp_fn_headers", ["Sample", "Center", "Border", "Coverage", "Diagnosis"]), fp_fn_rows)
    xai_entries: List[Dict[str, str]] = []
    qxai = load_json_dict(os.path.join(results_root, "extras", "quantitative_xai", "xai_validation_results.json"))
    del_auc = float(qxai.get("deletion_auc", qxai.get("Deletion AUC Score", 0.5)) or 0.5)
    for idx, (fname, clean_p, heat_p) in enumerate(xai_pairs[:10]):
        diag = diagnose_eigencam_fp_fn(heat_p)
        diag_note = i18n.get(diag["detail_key"], "{tag} (center={c}, border={b}, cov={cov}%)").format(
            tag=diag["risk_tag"], c=diag["center_score"], b=diag["border_score"], cov=diag["coverage_pct"],
        )
        desc = f"{explain_xai_sample(heat_p, fname, del_auc, i18n)} {diag_note}".strip()
        _add_xai_pair_card(doc, idx, fname, clean_p, heat_p, desc)
        xai_entries.append({"title": f"XAI #{idx + 1}: {fname}", "explanation": desc})

    doc.add_page_break()
    add_section_heading(doc, i18n.get("annex_b_title", "Annex B: Extras Charts and Forensic Metrics"), level=1)
    extras_entries: List[Dict[str, str]] = []
    extras_root = Path(results_root) / "extras"
    if not extras_root.is_dir():
        return xai_entries, extras_entries

    for subdir in sorted(extras_root.iterdir()):
        if not subdir.is_dir() or subdir.name in ("report", "post_train_results", "llm", "paper_table_results", "inference_examples"):
            continue
        add_section_heading(doc, f"Anexo B.{len(extras_entries) + 1}: {subdir.name.replace('_', ' ').title()}", level=2)
        json_file = next(iter(sorted(subdir.glob("*.json"))), None)
        json_data = load_json_dict(str(json_file)) if json_file else {}
        narrative, metric_table = format_extras_section(subdir.name, json_data)
        doc.add_paragraph(narrative)
        if metric_table:
            add_styled_table(doc, ["Métrica / Indicador", "Valor Observado"], metric_table)

        pngs = [p for p in sorted(subdir.glob("*.png")) if p.name != "DESCRIPTION.md"]
        if subdir.name == "model_focus":
            pngs = [p for p in pngs if p.name == "model_focus_summary.png"]

        for p_idx, png_path in enumerate(pngs[:3]):
            vlm_desc = explain_extras_chart(str(png_path), subdir.name, json_data, narrative, i18n)
            add_image_block(
                doc,
                str(png_path),
                f"Gráfico ({subdir.name}) #{p_idx + 1}: {png_path.name}",
                vlm_desc,
                width_inches=5.4,
            )
        extras_entries.append({"folder": subdir.name, "summary": narrative})

    return xai_entries, extras_entries
