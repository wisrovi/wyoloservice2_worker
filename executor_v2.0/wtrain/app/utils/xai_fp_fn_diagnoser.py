"""Automatic False Positive vs False Negative risk diagnoser for Eigen-CAM heatmaps."""

import os
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def diagnose_eigencam_fp_fn(heatmap_path: str) -> Dict[str, Any]:
    """Quantify central vs peripheral activation on an Eigen-CAM heatmap to flag FP/FN risk.

    Args:
        heatmap_path (str): Path to the Eigen-CAM overlay image.

    Returns:
        Dict[str, Any]: Metrics (center_score, border_score, coverage_pct, risk_tag, detail_key).
    """
    if not heatmap_path or not os.path.isfile(heatmap_path):
        return {
            "center_score": 0.0,
            "border_score": 0.0,
            "coverage_pct": 0.0,
            "risk_tag": "N/A",
            "detail_key": "xai_risk_na",
        }
    bgr = cv2.imread(heatmap_path)
    if bgr is None or bgr.size == 0:
        return {
            "center_score": 0.0,
            "border_score": 0.0,
            "coverage_pct": 0.0,
            "risk_tag": "N/A",
            "detail_key": "xai_risk_na",
        }
    # Warm JET/TURBO heatmap activations exhibit elevated Red minus Blue intensity.
    act = np.clip(bgr[:, :, 2].astype(np.float32) - bgr[:, :, 0].astype(np.float32), 0.0, 255.0)
    h, w = act.shape[:2]
    y0, y1 = max(1, h // 4), max(2, (3 * h) // 4)
    x0, x1 = max(1, w // 4), max(2, (3 * w) // 4)

    mask_center = np.zeros_like(act, dtype=bool)
    mask_center[y0:y1, x0:x1] = True
    center_val = float(act[mask_center].mean()) if mask_center.any() else 0.0
    border_val = float(act[~mask_center].mean()) if (~mask_center).any() else 0.0
    peak = float(act.max())
    thresh = max(20.0, 0.50 * peak)
    coverage = float((act >= thresh).mean() * 100.0)

    if border_val > center_val * 0.95 or coverage > 55.0:
        risk_tag, detail_key = "RIESGO FP", "xai_risk_fp"
    elif peak < 25.0 or coverage < 8.0:
        risk_tag, detail_key = "RIESGO FN", "xai_risk_fn"
    else:
        risk_tag, detail_key = "FOCO ÓPTIMO", "xai_risk_ok"

    return {
        "center_score": round(center_val, 1),
        "border_score": round(border_val, 1),
        "coverage_pct": round(coverage, 1),
        "risk_tag": risk_tag,
        "detail_key": detail_key,
    }


def build_xai_fp_fn_summary_rows(xai_pairs: List[Tuple[str, str, str]]) -> List[List[str]]:
    """Build summary table rows diagnosing FP vs FN risk across XAI heatmap pairs.

    Args:
        xai_pairs (List[Tuple[str, str, str]]): List of (filename, clean_path, heatmap_path).

    Returns:
        List[List[str]]: Table rows for Annex A summary table.
    """
    rows: List[List[str]] = []
    for idx, (fname, _clean_p, heat_p) in enumerate(xai_pairs[:10]):
        diag = diagnose_eigencam_fp_fn(heat_p)
        rows.append([
            f"XAI #{idx + 1}: {fname[:28]}",
            f"{diag['center_score']:.1f}",
            f"{diag['border_score']:.1f}",
            f"{diag['coverage_pct']:.1f}%",
            str(diag["risk_tag"]),
        ])
    return rows
