"""Per-class confusion matrix analyzer and critical-class Word/PDF reporter."""

import json
import os
from typing import Any, Dict, List
import yaml

from utils.model_complexity_enricher import _find_best_weights
from utils.report_docx_helpers import add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict


def analyze_confusion_matrix_array(matrix: Any, class_names: List[str]) -> Dict[str, Any]:
    """Compute per-class precision/recall/F1, top confused pairs, and critical class.

    Args:
        matrix (Any): 2D confusion matrix array (rows=predicted, cols=true).
        class_names (List[str]): Ordered list of class names.

    Returns:
        Dict[str, Any]: Structured per_class, confused_pairs, and critical_class summary.
    """
    n_cls = len(class_names)
    if n_cls == 0 or matrix is None:
        return {"per_class": [], "confused_pairs": [], "critical_class": {}}

    per_class: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []
    for idx, cname in enumerate(class_names):
        tp = float(matrix[idx][idx])
        support = float(sum(matrix[r][idx] for r in range(len(matrix))))
        pred_total = float(sum(matrix[idx][c] for c in range(len(matrix[idx]))))
        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({
            "class": cname,
            "tp": int(round(tp)),
            "support": int(round(support)),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })
        for r_idx, pred_name in enumerate(class_names):
            if r_idx == idx:
                continue
            errs = int(round(float(matrix[r_idx][idx])))
            if errs > 0:
                pairs.append({"true_class": cname, "pred_class": pred_name, "errors": errs})

    pairs.sort(key=lambda item: item["errors"], reverse=True)
    candidates = [c for c in per_class if c["support"] > 0] or per_class
    critical = min(candidates, key=lambda c: (c["f1"], c["recall"]))
    return {"per_class": per_class, "confused_pairs": pairs[:5], "critical_class": critical}


def enrich_confusion_matrix(results_root: str) -> Dict[str, Any]:
    """Extract real per-class confusion matrix metrics from best.pt on validation data.

    Args:
        results_root (str): Worker results directory.

    Returns:
        Dict[str, Any]: Saved or existing confusion matrix summary dictionary.
    """
    out_path = os.path.join(results_root, "extras", "report", "confusion_matrix_summary.json")
    existing = load_json_dict(out_path)
    if existing.get("per_class"):
        return existing

    weights = _find_best_weights(results_root)
    cfg_path = os.path.join(results_root, "config", "train_config.yaml")
    if not weights or not os.path.isfile(cfg_path):
        return existing
    try:
        cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8")) or {}
        train_blk = cfg.get("train", {}) if isinstance(cfg, dict) else {}
        data_path = str(train_blk.get("data", ""))
        if "/datasets/" in data_path:
            data_path = os.path.join("/wyolo/control_server/datasets/", data_path.split("/datasets/")[-1])
        task_style = str(cfg.get("style") or train_blk.get("task") or "classify")
        if task_style.lower() == "yolo":
            task_style = str(train_blk.get("task", "classify"))
        from ultralytics import YOLO

        yolo_model = YOLO(weights)
        res = yolo_model.val(data=data_path, task=task_style, plots=False, verbose=False)
        cm_obj = res.confusion_matrix
        names_map = yolo_model.names if isinstance(yolo_model.names, dict) else {}
        cls_names = [str(names_map[k]) for k in sorted(names_map.keys())]
        summary = analyze_confusion_matrix_array(cm_obj.matrix, cls_names)
        if summary.get("per_class"):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
            return summary
    except Exception:
        return existing
    return existing


def append_per_class_confusion_section(
    doc: Any,
    results_root: str,
    i18n: Dict[str, Any],
    shade_fn: Any,
) -> None:
    """Append per-class confusion matrix table, top confused pairs, and critical class note.

    Args:
        doc (Any): Target Word document.
        results_root (str): Worker results directory.
        i18n (Dict[str, Any]): Localized template strings.
        shade_fn (Any): Cell status shading helper function.
    """
    summary = load_json_dict(os.path.join(results_root, "extras", "report", "confusion_matrix_summary.json"))
    per_class = summary.get("per_class", [])
    if not per_class:
        return

    add_section_heading(doc, i18n.get("per_class_cm_title", "Per-Class Confusion Analysis & Critical Class"), level=2)
    rows = []
    for item in per_class:
        f1 = float(item.get("f1", 0.0))
        state = "ÓPTIMO" if f1 >= 0.80 else ("ATENCIÓN" if f1 >= 0.60 else "CRÍTICO")
        rows.append([
            str(item.get("class", "")),
            str(item.get("support", 0)),
            f"{float(item.get('precision', 0.0)):.4f}",
            f"{float(item.get('recall', 0.0)):.4f}",
            f"{f1:.4f}",
            state,
        ])
    headers = i18n.get("per_class_cm_headers", ["Class", "Support", "Precision", "Recall", "F1-Score", "Status"])
    tbl = add_styled_table(doc, headers, rows)
    if tbl is not None:
        shade_fn(tbl, 5)

    pairs = summary.get("confused_pairs", [])
    crit = summary.get("critical_class", {})
    pair_str = ", ".join(f"{p['true_class']} -> {p['pred_class']} ({p['errors']})" for p in pairs[:3]) or "N/A"
    note = i18n.get(
        "per_class_cm_note",
        "Critical class: '{cls}' (F1={f1:.4f}, Recall={rec:.4f}). Top confused pairs: {pairs}.",
    ).format(
        cls=crit.get("class", "N/A"),
        f1=float(crit.get("f1", 0.0)),
        rec=float(crit.get("recall", 0.0)),
        pairs=pair_str,
    )
    doc.add_paragraph(note)
