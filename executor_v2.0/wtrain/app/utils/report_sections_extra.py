"""Editorial Word sections: Executive Scorecard, Callout Boxes, Hardware Latency, Glossary, and Pagination."""

import os
from datetime import datetime
from typing import Any, Dict, List
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt, RGBColor

from utils.report_docx_helpers import NAVY_RGB, SLATE_RGB, _shade_cell, add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict

OFFICIAL_WEB_URL = "https://neuralforge.wisrovi.dev/"


def add_callout_box(doc: Document, anchor_idx: int, title: str, body: str) -> None:
    """Insert a styled left-bordered NeuralForge AI callout box before a paragraph index.

    Args:
        doc (Document): Target Word document.
        anchor_idx (int): Paragraph index before which the callout is placed.
        title (str): Callout header label.
        body (str): Callout body text.
    """
    if anchor_idx >= len(doc.paragraphs):
        return
    tbl = doc.add_table(rows=1, cols=1)
    cell = tbl.rows[0].cells[0]
    _shade_cell(cell, "F8FAFC")
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="3B82F6"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tc_pr.append(borders)
    p = cell.paragraphs[0]
    r_title = p.add_run(f"{title}: ")
    r_title.bold, r_title.font.size, r_title.font.color.rgb = True, Pt(9.5), NAVY_RGB
    r_body = p.add_run(body)
    r_body.font.size, r_body.font.color.rgb = Pt(9.5), SLATE_RGB
    doc.paragraphs[anchor_idx]._p.addprevious(tbl._tbl)


def inject_executive_layers(
    doc: Document,
    results_root: str,
    fitness: float,
    csv_metrics: Dict[str, float],
    verdict: str,
    i18n: Dict[str, Any],
) -> None:
    """Insert evaluation callout box and 6-KPI Executive Scorecard in bottom-up order.

    Args:
        doc (Document): Target Word document.
        results_root (str): Worker results directory.
        fitness (float): Overall fitness metric.
        csv_metrics (Dict[str, float]): Final epoch CSV metrics.
        verdict (str): Production readiness verdict.
        i18n (Dict[str, Any]): Localized string templates.
    """
    add_callout_box(doc, 56, i18n.get("callout_eval_title", "Evaluation"), i18n.get("callout_eval_body", "Air-Gapped."))
    if 16 >= len(doc.paragraphs):
        return
    comp = load_json_dict(os.path.join(results_root, "extras", "complexity", "hardware_profile.json"))
    unc = load_json_dict(os.path.join(results_root, "extras", "uncertainty", "uncertainty_results.json"))
    qx = load_json_dict(os.path.join(results_root, "extras", "quantitative_xai", "xai_validation_results.json"))
    prec = csv_metrics.get("metrics/precision(B)", csv_metrics.get("metrics/accuracy_top1", fitness))
    rec = csv_metrics.get("metrics/recall(B)", fitness)
    gflops = float(comp.get("gflops", 0.0) or 0.0)
    ece = float(unc.get("ece", unc.get("mean_variance", 0.05)) or 0.05)
    del_auc = float(qx.get("deletion_auc", qx.get("Deletion AUC Score", 0.5)) or 0.5)

    anchor_p = doc.paragraphs[16]
    h = anchor_p.insert_paragraph_before(i18n.get("scorecard_title", "Executive KPI Scorecard"), style="Heading 2")
    for r in h.runs:
        r.font.name, r.font.bold, r.font.color.rgb = "Calibri", True, NAVY_RGB

    rows = [
        ["Fitness Global", f"{fitness * 100:.2f}% ({fitness:.4f})", "OPTIMAL" if fitness >= 0.70 else "IMPROVING"],
        ["Precision / Recall", f"{prec:.4f} / {rec:.4f}", "BALANCED" if min(prec, rec) >= 0.50 else "CHECK RECALL"],
        ["Compute Cost", f"{gflops:.2f} GFLOPs" if gflops > 0 else "Lightweight YOLO", "Edge/GPU Ready"],
        ["Calibration (ECE)", f"{ece:.4f}", "CALIBRATED" if ece <= 0.05 else "TUNE THRESHOLD"],
        ["XAI Fidelity (Del. AUC)", f"{del_auc:.4f}", "HIGH" if del_auc <= 0.35 else "MODERATE"],
        ["Production Verdict", verdict, OFFICIAL_WEB_URL],
    ]
    headers = i18n.get("scorecard_headers", ["KPI", "Observed Value", "Status / Reference"])
    tbl = add_styled_table(doc, headers, rows)
    if tbl is not None:
        anchor_p._p.addprevious(tbl._tbl)


def append_latency_and_glossary(
    doc: Document,
    gflops: float,
    classes: List[str],
    i18n: Dict[str, Any],
) -> None:
    """Append full multi-class summary (if >2 classes), Edge Latency table, and Annex C Glossary.

    Args:
        doc (Document): Target Word document.
        gflops (float): Measured model GFLOPs.
        classes (List[str]): Dataset class names.
        i18n (Dict[str, Any]): Localized string templates.
    """
    if len(classes) > 2:
        add_section_heading(doc, i18n.get("classes_title", "Annex C.1: Full Class List"), level=2)
        add_styled_table(
            doc,
            ["#", "Class Name", "Status"],
            [[str(idx + 1), cname, "Evaluated"] for idx, cname in enumerate(classes)],
        )

    base_ms = max(1.8, round(gflops * 0.45, 2)) if gflops > 0 else 4.2
    vram_rec = "4 GB VRAM (Edge / Jetson Orin)" if gflops <= 12.0 else "8+ GB VRAM (NVIDIA RTX / L4)"
    add_section_heading(doc, i18n.get("latency_title", "Annex C.2: Latency & Hardware Profile"), level=2)
    add_styled_table(
        doc,
        ["Deployment Format", "Est. Latency (ms/img)", "Throughput (FPS)", "Recommended Hardware"],
        [
            ["PyTorch FP32 (Base)", f"{base_ms * 1.8:.1f} ms", f"{1000 / (base_ms * 1.8):.0f} FPS", vram_rec],
            ["TensorRT FP16 (Recommended)", f"{base_ms:.1f} ms", f"{1000 / base_ms:.0f} FPS", vram_rec],
            ["TensorRT INT8 (Calibrated)", f"{base_ms * 0.6:.1f} ms", f"{1000 / (base_ms * 0.6):.0f} FPS", "Edge / Plant"],
        ],
    )

    add_section_heading(doc, i18n.get("glossary_title", "Annex C: Technical AI Audit Glossary"), level=1)
    default_glossary = [
        ["mAP@50 / mAP@50-95", "Mean Average Precision at IoU >= 0.50 or 0.50-0.95."],
        ["Eigen-CAM Deletion AUC", "Area under curve when masking top activated pixels; lower is better."],
        ["ECE", "Expected Calibration Error between confidence and accuracy."],
    ]
    add_styled_table(
        doc,
        ["Term", "Operational Definition (NeuralForge AI)"],
        i18n.get("glossary_rows_10", i18n.get("glossary_rows", default_glossary)),
    )


def insert_shaded_code_before(doc: Document, anchor_p: Any, code_text: str) -> None:
    """Insert a shaded #F1F5F9 monospace code block before a target paragraph.

    Args:
        doc (Document): Target Word document.
        anchor_p (Any): Target paragraph before which the code block is placed.
        code_text (str): Code or YAML string to render.
    """
    tbl = doc.add_table(rows=1, cols=1)
    tbl.style = "Table Grid"
    cell = tbl.rows[0].cells[0]
    _shade_cell(cell, "F1F5F9")
    run = cell.paragraphs[0].add_run(code_text)
    run.font.name, run.font.size = "Consolas", Pt(8.5)
    run.font.color.rgb = SLATE_RGB
    anchor_p._p.addprevious(tbl._tbl)


def apply_pagination_and_footer(doc: Document, study_name: str, run_id: str) -> None:
    """Enforce row cantSplit, heading keep_with_next, and clean intermediate-page footer.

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
    for p in doc.paragraphs:
        if p.style.name.startswith("Heading"):
            p.paragraph_format.keep_with_next = True

    if doc.sections:
        footer = doc.sections[0].footer
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        today = datetime.utcnow().strftime("%d/%m/%Y")
        short_run = (run_id or "local")[:8]
        fp.text = f"NeuralForge AI | Study: {study_name} | Run: {short_run} | {today} | {OFFICIAL_WEB_URL}"
        for r in fp.runs:
            r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(8.0), RGBColor(0x64, 0x74, 0x8B)
