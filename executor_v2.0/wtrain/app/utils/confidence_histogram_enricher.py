"""Validation prediction confidence histogram extractor and Word/PDF reporter."""

import glob
import json
import os
from typing import Any, Dict, List
import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.model_complexity_enricher import _find_best_weights
from utils.report_docx_helpers import add_image_block, add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict


def compute_confidence_buckets(confidences: List[float]) -> Dict[str, Any]:
    """Group prediction confidence scores into >=0.8, 0.5-0.8, and <0.5 buckets.

    Args:
        confidences (List[float]): Confidence scores in [0, 1].

    Returns:
        Dict[str, Any]: Bucket counts, percentages, and mean confidence.
    """
    total = len(confidences)
    high = sum(1 for c in confidences if c >= 0.8)
    mid = sum(1 for c in confidences if 0.5 <= c < 0.8)
    low = sum(1 for c in confidences if c < 0.5)
    mean_c = round(sum(confidences) / total, 4) if total else 0.0
    return {
        "total": total,
        "high": high,
        "mid": mid,
        "low": low,
        "high_pct": round(high * 100.0 / total, 1) if total else 0.0,
        "mid_pct": round(mid * 100.0 / total, 1) if total else 0.0,
        "low_pct": round(low * 100.0 / total, 1) if total else 0.0,
        "mean_conf": mean_c,
    }


def _collect_val_images(data_path: str, limit: int = 64) -> List[str]:
    """Resolve up to `limit` validation image paths from dataset directory or YAML."""
    base = data_path
    if os.path.isfile(data_path) and data_path.endswith((".yaml", ".yml")):
        cfg = yaml.safe_load(open(data_path, "r", encoding="utf-8")) or {}
        val_rel = str(cfg.get("val", "val"))
        base = val_rel if os.path.isabs(val_rel) else os.path.join(os.path.dirname(data_path), val_rel)
    elif os.path.isdir(data_path):
        for sub in ("val", "valid", "test"):
            cand = os.path.join(data_path, sub)
            if os.path.isdir(cand):
                base = cand
                break
    imgs: List[str] = []
    if os.path.isdir(base):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            imgs.extend(glob.glob(os.path.join(base, "**", ext), recursive=True))
    return sorted(imgs)[:limit]


def enrich_val_confidences(results_root: str) -> Dict[str, Any]:
    """Run best.pt over validation images and persist confidence bucket statistics.

    Args:
        results_root (str): Worker results directory.

    Returns:
        Dict[str, Any]: Persisted confidence summary dictionary.
    """
    out_path = os.path.join(results_root, "extras", "report", "confidence_summary.json")
    existing = load_json_dict(out_path)
    if existing.get("total"):
        return existing

    weights = _find_best_weights(results_root)
    cfg_path = os.path.join(results_root, "config", "train_config.yaml")
    if not weights or not os.path.isfile(cfg_path):
        return existing
    try:
        cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8")) or {}
        data_path = str((cfg.get("train") or {}).get("data", ""))
        if "/datasets/" in data_path:
            data_path = os.path.join("/wyolo/control_server/datasets/", data_path.split("/datasets/")[-1])
        imgs = _collect_val_images(data_path)
        if not imgs:
            return existing
        from ultralytics import YOLO

        preds = YOLO(weights).predict(source=imgs, verbose=False)
        scores: List[float] = []
        for res in preds:
            if res.probs is not None:
                scores.append(round(float(res.probs.top1conf), 4))
            elif res.boxes is not None and len(res.boxes.conf) > 0:
                scores.extend(round(float(c), 4) for c in res.boxes.conf.tolist())
            else:
                scores.append(0.0)
        summary = compute_confidence_buckets(scores)
        summary["confidences"] = scores
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return summary
    except Exception:
        return existing


def render_confidence_histogram(summary: Dict[str, Any], output_path: str) -> str:
    """Render a 300 DPI confidence bucket histogram PNG.

    Args:
        summary (Dict[str, Any]): Confidence summary dictionary.
        output_path (str): Destination PNG path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    if not summary.get("total") or not output_path:
        return ""
    labels = ["High (>=0.80)", "Medium (0.50-0.80)", "Low (<0.50)"]
    counts = [int(summary.get("high", 0)), int(summary.get("mid", 0)), int(summary.get("low", 0))]
    pcts = [float(summary.get("high_pct", 0.0)), float(summary.get("mid_pct", 0.0)), float(summary.get("low_pct", 0.0))]
    colors = ["#10B981", "#F59E0B", "#EF4444"]

    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    bars = ax.bar(labels, counts, color=colors, edgecolor="#0F172A", linewidth=0.6, width=0.48)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f" {cnt} ({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_title(f"Validation Confidence Distribution (Mean={summary.get('mean_conf', 0.0):.3f})", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left")
    ax.set_ylabel("Predictions", fontsize=9, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def append_confidence_histogram_section(
    doc: Any,
    results_root: str,
    report_dir: str,
    i18n: Dict[str, Any],
) -> None:
    """Append validation confidence distribution chart and bucket table to the report.

    Args:
        doc (Any): Target Word document.
        results_root (str): Worker results directory.
        report_dir (str): Report output directory.
        i18n (Dict[str, Any]): Localized template strings.
    """
    summary = load_json_dict(os.path.join(results_root, "extras", "report", "confidence_summary.json"))
    if not summary.get("total"):
        return
    add_section_heading(doc, i18n.get("conf_hist_title", "Prediction Confidence Distribution"), level=2)
    chart_p = render_confidence_histogram(summary, os.path.join(report_dir, "confidence_histogram.png"))
    if chart_p:
        note = i18n.get(
            "conf_hist_note",
            "Mean validation confidence={mean:.4f} across {tot} predictions ({hi:.1f}% >=0.80, {lo:.1f}% <0.50).",
        ).format(
            mean=float(summary.get("mean_conf", 0.0)),
            tot=int(summary.get("total", 0)),
            hi=float(summary.get("high_pct", 0.0)),
            lo=float(summary.get("low_pct", 0.0)),
        )
        add_image_block(doc, chart_p, i18n.get("conf_hist_caption", "Figure: Confidence bucket distribution."), note, width_inches=5.2)
    rows = [
        ["Alta (>= 0.80)", str(summary["high"]), f"{summary['high_pct']:.1f}%", "Apto para decisión automática"],
        ["Media (0.50 - 0.80)", str(summary["mid"]), f"{summary['mid_pct']:.1f}%", "Revisar umbral / calibración ECE"],
        ["Baja (< 0.50)", str(summary["low"]), f"{summary['low_pct']:.1f}%", "Reforzar datos y épocas"],
    ]
    add_styled_table(doc, i18n.get("conf_hist_headers", ["Confidence Range", "Count", "Share", "Action"]), rows)
