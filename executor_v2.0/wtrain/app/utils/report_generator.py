"""Generate Word (.docx), PDF, HTML, and suggested config_train.yaml inside extras/report/."""

import json
import os
import subprocess
from typing import Any, Dict, List, Tuple
import yaml

from utils.hyperparam_advisor import export_suggested_config_yaml
from utils.report_appendices import append_xai_and_extras_appendices
from utils.report_deep_audit import append_deep_forensic_annex
from utils.report_docx_helpers import _shade_cell
from utils.report_enterprise_blocks import append_enterprise_audit_chapters
from utils.report_html_helper import build_html_report
from utils.report_polish import remove_leading_blank_pages
from utils.report_sections_extra import append_latency_and_glossary, apply_pagination_and_footer
from utils.report_template_filler import fill_official_template
from utils.report_lof_lot_builder import insert_lof_lot_tables, populate_lof_lot_page_numbers
from utils.report_pagination_guard import validate_pdf_integrity
from utils.report_toc_builder import extract_pdf_pages_text, insert_toc_table, populate_toc_page_numbers
from utils.study_telemetry_reader import (
    collect_dataset_stats,
    collect_hardware_info,
    collect_xai_pairs,
    load_json_dict,
    read_last_csv_metrics,
)
from utils.wyolo_patches import resolve_last_mlflow_run_id


def _apply_intermediate_page_bg(doc: Any, bg_image_path: str) -> None:
    """Swap the intermediate-page header background image in memory without altering the template file.

    Args:
        doc (Any): Populated python-docx Document.
        bg_image_path (str): Path to updated paginas_intermedias_word.jpeg.
    """
    if not os.path.isfile(bg_image_path) or not doc.sections:
        return
    with open(bg_image_path, "rb") as fh:
        img_bytes = fh.read()
    for rel in doc.sections[0].header.part.rels.values():
        if "image" in rel.reltype:
            rel.target_part._blob = img_bytes


def _load_i18n(templates_dir: str) -> Dict[str, Any]:
    """Load localized report prompts from templates/report_i18n_es.json and extra strings."""
    merged: Dict[str, Any] = {}
    for fname in ("report_i18n_es.json", "report_i18n_extra_es.json", "report_i18n_word30_es.json", "report_i18n_word50_es.json"):
        path = os.path.join(templates_dir, fname)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                merged.update(json.load(fh))
    return merged


def _convert_docx_to_pdf(docx_path: str, out_dir: str) -> str:
    """Convert a .docx report to .pdf via headless LibreOffice when installed.

    Args:
        docx_path (str): Source Word file path.
        out_dir (str): Destination output directory.

    Returns:
        str: Generated PDF file path or empty string if unavailable.
    """
    for cmd_name in ("libreoffice", "soffice"):
        try:
            subprocess.run(
                [cmd_name, "--headless", "--convert-to", "pdf", "--outdir", out_dir, docx_path],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=90,
            )
            pdf_candidate = os.path.splitext(docx_path)[0] + ".pdf"
            if os.path.isfile(pdf_candidate):
                return pdf_candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


def _resolve_model_name(raw_model: Any) -> str:
    """Extract clean model name whether configured as string, dict, or object."""
    if isinstance(raw_model, str):
        return raw_model or "yolo"
    if isinstance(raw_model, dict):
        return str(raw_model.get("weights") or "yolo")
    return str(raw_model.weights or "yolo")


def generate_neuralforge_reports(results_root: str, user_config: Any) -> Dict[str, str]:
    """Generate Word, PDF, HTML reports and suggested config_train.yaml in extras/report/.

    Args:
        results_root (str): Worker results directory (/wyolo/worker/train_service_results).
        user_config (Any): Parsed UserConfig instance.

    Returns:
        Dict[str, str]: Mapping of generated artifact keys to local file paths.
    """
    report_dir = os.path.join(results_root, "extras", "report")
    os.makedirs(report_dir, exist_ok=True)
    study_name = str(user_config.sweeper.study_name or "neuralforge_study")
    model_name = _resolve_model_name(user_config.model)
    safe_study = "".join(c if c.isalnum() or c in "-_" else "_" for c in study_name)

    results_data = load_json_dict(os.path.join(results_root, "results.json"))
    fitness = float(results_data.get("fitness", results_data.get("accuracy", 0.0)) or 0.0)
    dq_data = load_json_dict(os.path.join(results_root, "extras", "data_quality", "quality_report.json"))
    source_yaml = os.path.join(results_root, "config", "train_config.yaml")
    suggested_yaml, hp_rows = export_suggested_config_yaml(
        source_yaml, os.path.join(report_dir, "config_train.yaml"), fitness, dq_data
    )
    suggested_yaml_text = open(suggested_yaml, "r", encoding="utf-8").read() if os.path.isfile(suggested_yaml) else ""
    src_cfg = yaml.safe_load(open(source_yaml, "r", encoding="utf-8")) if os.path.isfile(source_yaml) else {}
    train_blk = src_cfg.get("train", {}) if isinstance(src_cfg, dict) else {}
    raw_style = str((src_cfg.get("style") if isinstance(src_cfg, dict) else "") or train_blk.get("task") or user_config.type or "detect")
    task_style = raw_style if raw_style.lower() != "yolo" else str(train_blk.get("task", "detect"))

    dataset_path = str(train_blk.get("data", ""))
    if "/datasets/" in dataset_path:
        dataset_path = os.path.join("/wyolo/control_server/datasets/", dataset_path.split("/datasets/")[-1])

    templates_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")
    i18n = _load_i18n(templates_dir)
    ds_stats = collect_dataset_stats(dataset_path)
    hw_info = collect_hardware_info(results_root)
    csv_metrics = read_last_csv_metrics(results_root)
    xai_pairs = collect_xai_pairs(results_root)

    meta = {
        "study_name": study_name,
        "task_style": task_style,
        "model_name": model_name,
        "fitness": fitness,
        "dataset_path": str(train_blk.get("data", "N/A")),
        "run_id": resolve_last_mlflow_run_id(study_name) or "",
        "batch": train_blk.get("batch", 16),
        "epochs": train_blk.get("epochs", 10),
        "imgsz": train_blk.get("imgsz", 640),
        "optimizer": train_blk.get("optimizer", "auto"),
        "lr0": train_blk.get("lr0", 0.01),
        "mosaic": train_blk.get("mosaic", 1.0),
    }

    template_docx = os.path.join(templates_dir, "report_template.docx")
    doc, conclusion, _ = fill_official_template(
        template_docx, results_root, meta, ds_stats, hw_info, csv_metrics,
        xai_pairs, hp_rows, suggested_yaml_text, i18n,
    )
    remove_leading_blank_pages(doc)
    xai_entries, extras_entries = append_xai_and_extras_appendices(doc, results_root, xai_pairs, i18n)
    comp = load_json_dict(os.path.join(results_root, "extras", "complexity", "hardware_profile.json"))
    gflops = float(comp.get("gflops", comp.get("GFLOPs", 0.0)) or 0.0)
    append_latency_and_glossary(doc, gflops, ds_stats.get("classes", []), i18n, report_dir=report_dir)
    append_enterprise_audit_chapters(doc, results_root, report_dir, study_name, meta["run_id"], fitness, ds_stats, csv_metrics, i18n)
    append_deep_forensic_annex(
        doc, results_root, report_dir, study_name, fitness, csv_metrics,
        src_cfg if isinstance(src_cfg, dict) else {}, i18n,
        task_style=task_style, model_name=model_name,
    )
    _apply_intermediate_page_bg(doc, os.path.join(templates_dir, "paginas_intermedias_word.jpeg"))
    toc_table, toc_titles = insert_toc_table(doc, i18n)
    lof_tbl, fig_caps, lot_tbl, tbl_entries = insert_lof_lot_tables(doc, i18n)
    apply_pagination_and_footer(doc, study_name, meta["run_id"])

    docx_path = os.path.join(report_dir, f"{safe_study}_report.docx")
    doc.save(docx_path)
    pdf_path = _convert_docx_to_pdf(docx_path, report_dir)
    if pdf_path and (toc_table is not None or lof_tbl is not None or lot_tbl is not None):
        pages_text = extract_pdf_pages_text(pdf_path)
        updated = populate_toc_page_numbers(toc_table, toc_titles, pages_text)
        updated += populate_lof_lot_page_numbers(lof_tbl, fig_caps, lot_tbl, tbl_entries, pages_text)
        if updated > 0:
            doc.save(docx_path)
            pdf_path = _convert_docx_to_pdf(docx_path, report_dir) or pdf_path

    pdf_integrity = validate_pdf_integrity(pdf_path, report_dir, extract_pdf_pages_text) if pdf_path else {"passed": False}

    metrics_rows: List[Tuple[str, str]] = [
        ("Study", study_name), ("Task", task_style), ("Model", model_name), ("Fitness", f"{fitness:.4f}")
    ]
    html_path = build_html_report(
        os.path.join(report_dir, "report.html"),
        study_name, task_style, model_name, fitness, conclusion,
        metrics_rows, xai_entries, extras_entries, hp_rows,
    )
    return {"docx": docx_path, "pdf": pdf_path, "html": html_path, "config_train_yaml": suggested_yaml, "pdf_integrity": pdf_integrity}
