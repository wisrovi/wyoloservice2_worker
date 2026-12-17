"""Quantitative EDA checklist builder for pre-retraining dataset remediation."""

import json
import os
from typing import Any, Callable, Dict, List

from docx import Document

from utils.report_docx_helpers import add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict


def _extract_class_balance(ds_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute class imbalance ratio and split totals from dataset statistics.

    Args:
        ds_stats (Dict[str, Any]): Aggregated dataset statistics dictionary.

    Returns:
        Dict[str, Any]: Class balance metrics including ratio and split counts.
    """
    counts: Dict[str, int] = {}
    for split_key in ("train", "val", "test"):
        split_data = ds_stats.get(split_key)
        if not isinstance(split_data, dict):
            continue
        cls_map = split_data.get("class_counts") or split_data.get("classes") or {}
        if isinstance(cls_map, dict):
            for name, val in cls_map.items():
                counts[str(name)] = counts.get(str(name), 0) + int(val or 0)
    if not counts and isinstance(ds_stats.get("class_counts"), dict):
        counts = {str(k): int(v or 0) for k, v in ds_stats["class_counts"].items()}

    vals = [v for v in counts.values() if v > 0]
    min_c = min(vals) if vals else 0
    max_c = max(vals) if vals else 0
    ratio = (max_c / min_c) if min_c > 0 else 1.0
    val_obj = ds_stats.get("val")
    train_obj = ds_stats.get("train")
    val_total = int(
        val_obj if isinstance(val_obj, int)
        else (val_obj if isinstance(val_obj, dict) else {}).get("total_images", 0)
        or ds_stats.get("val_images", 0)
        or 0
    )
    train_total = int(
        train_obj if isinstance(train_obj, int)
        else (train_obj if isinstance(train_obj, dict) else {}).get("total_images", 0)
        or ds_stats.get("train_images", 0)
        or 0
    )
    return {
        "n_classes": len(counts),
        "min_count": min_c,
        "max_count": max_c,
        "ratio": round(ratio, 2),
        "train_total": train_total,
        "val_total": val_total,
        "has_background": any("bg" in k.lower() or "back" in k.lower() for k in counts),
    }


def build_dataset_remediation_rows(
    results_root: str,
    ds_stats: Dict[str, Any],
    i18n: Dict[str, Any] = None,
) -> List[List[str]]:
    """Build quantitative dataset remediation rows from EDA, CM, and confidence artifacts.

    Args:
        results_root (str): Root output directory for the current training run.
        ds_stats (Dict[str, Any]): Aggregated dataset statistics dictionary.
        i18n (Dict[str, Any], optional): Localized string templates. Defaults to None.

    Returns:
        List[List[str]]: Table rows for the dataset remediation checklist.
    """
    tr = i18n or {}
    rep_dir = os.path.join(results_root, "extras", "report")
    qr = load_json_dict(os.path.join(results_root, "extras", "eda", "quality_report.json"))
    if not qr:
        qr = load_json_dict(os.path.join(rep_dir, "quality_report.json"))
    cm = load_json_dict(os.path.join(rep_dir, "confusion_matrix_summary.json"))
    conf = load_json_dict(os.path.join(rep_dir, "confidence_summary.json"))
    if not conf:
        conf = load_json_dict(os.path.join(rep_dir, "confidence_histogram.json"))

    corrupt = int(qr.get("corrupted_images", 0) or 0)
    dups = int(qr.get("duplicate_images", 0) or 0)
    empty_lbl = int(qr.get("empty_labels", 0) or 0)
    bal = _extract_class_balance(ds_stats or {})

    st_ok = tr.get("dr_status_ok", "PASS")
    st_warn = tr.get("dr_status_warn", "ATTENTION")
    st_crit = tr.get("dr_status_crit", "CRITICAL")

    rows: List[List[str]] = [
        [
            tr.get("dr_chk_integrity", "File Integrity (Corrupted / Duplicates / Empty)"),
            tr.get("dr_obs_integrity", "Corrupt={c}, Dup={d}, Empty={e}").format(c=corrupt, d=dups, e=empty_lbl),
            st_ok if (corrupt + dups + empty_lbl) == 0 else st_crit,
            tr.get("dr_act_integrity_ok", "Dataset intact; no structural cleanup required.")
            if (corrupt + dups + empty_lbl) == 0
            else tr.get("dr_act_integrity_fix", "Remove corrupted images, deduplicate by hash, and fix empty labels."),
        ],
        [
            tr.get("dr_chk_balance", "Class Balance"),
            tr.get("dr_obs_balance", "Ratio={r:.2f}x (min={mn}, max={mx})").format(r=bal["ratio"], mn=bal["min_count"], mx=bal["max_count"]),
            st_ok if bal["ratio"] <= 1.5 else (st_warn if bal["ratio"] <= 2.5 else st_crit),
            tr.get("dr_act_balance_ok", "Balanced distribution across classes.")
            if bal["ratio"] <= 1.5
            else tr.get("dr_act_balance_fix", "Apply oversampling or copy-paste/mixup on minority classes."),
        ],
        [
            tr.get("dr_chk_val_size", "Validation Split Size"),
            tr.get("dr_obs_val_size", "{n} imgs ({c} classes)").format(n=bal["val_total"], c=bal["n_classes"]),
            st_ok if bal["val_total"] >= 50 else st_warn,
            tr.get("dr_act_val_ok", "Sufficient sample volume for stable metrics.")
            if bal["val_total"] >= 50
            else tr.get("dr_act_val_fix", "Expand validation split to >=50 samples per class to stabilize F1/mAP."),
        ],
    ]

    per_cls = cm.get("per_class") or []
    worst_entry = min(per_cls, key=lambda x: float(x.get("f1", 1.0))) if per_cls else {}
    worst_cls = str(cm.get("worst_class") or worst_entry.get("class") or "N/A")
    worst_f1 = float(cm.get("worst_f1", worst_entry.get("f1", 0.0)) or 0.0)
    confs = cm.get("top_confusions") or cm.get("confused_pairs") or []
    c0 = confs[0] if confs else {}
    top_pair = f"{c0.get('true') or c0.get('true_class')}->{c0.get('pred') or c0.get('pred_class')} ({c0.get('count') if c0.get('count') is not None else c0.get('errors')})" if confs else "N/A"
    rows.append([
        tr.get("dr_chk_confusion", "Critical Class and Confused Pairs"),
        f"{worst_cls} (F1={worst_f1:.4f}, {top_pair})",
        st_crit if worst_f1 < 0.50 else (st_warn if worst_f1 < 0.75 else st_ok),
        tr.get("dr_act_confusion_fix", "Audit labels and add varied lighting/angle captures for critical class.")
        if worst_f1 < 0.75
        else tr.get("dr_act_confusion_ok", "Inter-class separability is adequate; keep current sampling."),
    ])

    low_obj = conf.get("low")
    low_pct = float(low_obj.get("pct", 0.0) if isinstance(low_obj, dict) else conf.get("low_pct", 0.0) or 0.0)
    rows.append([
        tr.get("dr_chk_low_conf", "Low-Confidence Predictions (<0.50)"),
        tr.get("dr_obs_low_conf", "{p:.1f}% of val batch").format(p=low_pct),
        st_ok if low_pct <= 10.0 else st_warn,
        tr.get("dr_act_low_conf_ok", "Boundary calibration is acceptable.")
        if low_pct <= 10.0
        else tr.get("dr_act_low_conf_fix", "Add hard-example boundary samples and vary contrast/exposure."),
    ])

    rows.append([
        tr.get("dr_chk_bg", "Negative / Background Samples"),
        tr.get("dr_obs_bg_yes", "Present") if bal["has_background"] else tr.get("dr_obs_bg_no", "Not explicitly detected"),
        st_ok if bal["has_background"] else st_warn,
        tr.get("dr_act_bg_ok", "Negative coverage verified.")
        if bal["has_background"]
        else tr.get("dr_act_bg_fix", "Inject 10-15% pure background images to reduce plant false positives."),
    ])
    return rows


def append_dataset_remediation_section(
    doc: Document,
    results_root: str,
    ds_stats: Dict[str, Any],
    i18n: Dict[str, Any],
    shade_fn: Callable[[Any, int], None],
) -> None:
    """Append the quantitative pre-retraining dataset remediation checklist to the report.

    Args:
        doc (Document): Target Word document.
        results_root (str): Root output directory for the current training run.
        ds_stats (Dict[str, Any]): Aggregated dataset statistics dictionary.
        i18n (Dict[str, Any]): Localized string dictionary.
        shade_fn (Callable[[Any, int], None]): Table cell status shading callback.
    """
    rows = build_dataset_remediation_rows(results_root, ds_stats, i18n=i18n)
    if not rows:
        return
    add_section_heading(
        doc,
        i18n.get("dataset_remediation_title", "Pre-Retraining Dataset Remediation Checklist (EDA)"),
        level=2,
    )
    tbl = add_styled_table(
        doc,
        i18n.get("dataset_remediation_headers", ["EDA Checkpoint", "Observed Metric", "Status", "Action Before Retraining"]),
        rows,
    )
    shade_fn(tbl, 2)
    crit_keys = {i18n.get("dr_status_crit", "CRITICAL"), i18n.get("dr_status_warn", "ATTENTION")}
    critical = [r[0] for r in rows if r[2] in crit_keys]
    summary = (
        i18n.get("dr_summary_warn", "Detected priorities before next training: {items}.").format(items=", ".join(critical[:3]))
        if critical
        else i18n.get("dr_summary_ok", "All quantitative dataset gates passed the EDA audit without blockers.")
    )
    doc.add_paragraph(summary)
