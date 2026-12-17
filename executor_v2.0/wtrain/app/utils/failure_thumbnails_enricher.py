"""Critical failure sample thumbnail extractor (ground truth vs predicted) for Word/PDF."""

import json
import os
from typing import Any, Dict, List
from PIL import Image
from docx.shared import Inches
import yaml

from utils.confidence_histogram_enricher import _collect_val_images
from utils.model_complexity_enricher import _find_best_weights
from utils.report_docx_helpers import add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict


def _make_thumbnail(src_path: str, dst_path: str, size: int = 220) -> str:
    """Save a square-fit RGB thumbnail for clean table embedding."""
    try:
        img = Image.open(src_path).convert("RGB")
        img.thumbnail((size, size))
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        img.save(dst_path, quality=88)
        return dst_path
    except OSError:
        return ""


def enrich_failure_samples(results_root: str, limit: int = 6) -> Dict[str, Any]:
    """Identify misclassified or lowest-confidence validation samples and save thumbnails.

    Args:
        results_root (str): Worker results directory.
        limit (int): Maximum number of failure thumbnails to store.

    Returns:
        Dict[str, Any]: Summary containing critical failure sample metadata.
    """
    out_path = os.path.join(results_root, "extras", "report", "failure_samples.json")
    existing = load_json_dict(out_path)
    if existing.get("samples"):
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
        imgs = _collect_val_images(data_path, limit=64)
        if not imgs:
            return existing
        from ultralytics import YOLO

        model = YOLO(weights)
        preds = model.predict(source=imgs, verbose=False)
        names_map = model.names if isinstance(model.names, dict) else {}
        candidates: List[Dict[str, Any]] = []
        for img_p, res in zip(imgs, preds):
            true_cls = os.path.basename(os.path.dirname(img_p))
            if res.probs is not None:
                pred_idx = int(res.probs.top1)
                pred_cls = str(names_map.get(pred_idx, pred_idx))
                conf = round(float(res.probs.top1conf), 4)
                is_err = bool(true_cls and true_cls != pred_cls)
                err_type = "MISCLASSIFIED" if is_err else "LOW_CONF"
            elif res.boxes is not None and len(res.boxes.conf) > 0:
                pred_idx = int(res.boxes.cls[0])
                pred_cls = str(names_map.get(pred_idx, pred_idx))
                conf = round(float(res.boxes.conf[0]), 4)
                is_err = conf < 0.50
                err_type = "LOW_CONF"
            else:
                pred_cls, conf, is_err, err_type = "none", 0.0, True, "MISSED_DET"
            candidates.append({
                "src_path": img_p,
                "filename": os.path.basename(img_p),
                "true_class": true_cls or "val",
                "pred_class": pred_cls,
                "confidence": conf,
                "is_error": is_err,
                "error_type": err_type,
            })

        candidates.sort(key=lambda s: (0 if s["is_error"] else 1, s["confidence"]))
        selected: List[Dict[str, Any]] = []
        thumb_dir = os.path.join(results_root, "extras", "report", "fail_thumbs")
        for idx, item in enumerate(candidates[:limit]):
            thumb = _make_thumbnail(item["src_path"], os.path.join(thumb_dir, f"fail_{idx + 1}.jpg"))
            if thumb:
                item["thumb_path"] = thumb
                selected.append(item)

        payload = {"total_evaluated": len(candidates), "samples": selected}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return payload
    except Exception:
        return existing


def append_failure_thumbnails_section(
    doc: Any,
    results_root: str,
    i18n: Dict[str, Any],
) -> None:
    """Append critical failure thumbnails table (real vs predicted) to the Word report.

    Args:
        doc (Any): Target Word document.
        results_root (str): Worker results directory.
        i18n (Dict[str, Any]): Localized template strings.
    """
    data = load_json_dict(os.path.join(results_root, "extras", "report", "failure_samples.json"))
    samples = data.get("samples", [])
    if not samples:
        return

    add_section_heading(doc, i18n.get("fail_thumbs_title", "Critical Failure Analysis (Thumbnails)"), level=2)
    headers = i18n.get("fail_thumbs_headers", ["Sample", "File", "Real vs Predicted", "Confidence / Type"])
    rows = [
        [
            "",
            str(s.get("filename", ""))[:26],
            f"{s.get('true_class', '')} -> {s.get('pred_class', '')}",
            f"{float(s.get('confidence', 0.0)):.2%} ({s.get('error_type', '')})",
        ]
        for s in samples[:6]
    ]
    tbl = add_styled_table(doc, headers, rows)
    if tbl is not None:
        for idx, s in enumerate(samples[:6]):
            thumb = str(s.get("thumb_path", ""))
            if thumb and os.path.isfile(thumb) and idx + 1 < len(tbl.rows):
                cell = tbl.rows[idx + 1].cells[0]
                cell.text = ""
                cell.paragraphs[0].add_run().add_picture(thumb, width=Inches(1.1))
