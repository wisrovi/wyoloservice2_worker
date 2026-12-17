"""Enrich model complexity hardware_profile.json with exact parameter counts and GFLOPs."""

import glob
import json
import os
from typing import Any, Dict, Optional
from loguru import logger


def _find_best_weights(results_root: str) -> Optional[str]:
    """Locate best.pt inside the YOLO training results directory at any depth."""
    matches = sorted(glob.glob(os.path.join(results_root, "**", "best.pt"), recursive=True))
    return matches[0] if matches else None


def _compute_weights_stats(weights_path: str) -> Dict[str, Any]:
    """Compute exact parameter count and GFLOPs from a YOLO checkpoint."""
    stats: Dict[str, Any] = {}
    try:
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import get_flops, get_num_params

        model = YOLO(weights_path)
        nn_model = model.model
        params = int(get_num_params(nn_model))
        flops = float(get_flops(nn_model, imgsz=640))
        if params > 0:
            stats["parameters"] = params
            stats["Params_M"] = round(params / 1e6, 3)
        if flops > 0:
            stats["GFLOPs"] = round(flops, 2)
            stats["gflops"] = round(flops, 2)
    except Exception as exc:
        logger.warning(f"Could not compute weights complexity stats for {weights_path}: {exc}")
    return stats


def enrich_complexity_profile(results_root: str) -> Dict[str, Any]:
    """Ensure hardware_profile.json has non-zero Params_M, parameters, and GFLOPs.

    Args:
        results_root (str): Root training results directory.

    Returns:
        Dict[str, Any]: Updated hardware profile dictionary.
    """
    comp_dir = os.path.join(results_root, "extras", "complexity")
    profile_path = os.path.join(comp_dir, "hardware_profile.json")
    profile: Dict[str, Any] = {}
    if os.path.isfile(profile_path):
        try:
            with open(profile_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                profile = loaded
        except Exception as exc:
            logger.warning(f"Failed reading existing hardware_profile.json: {exc}")

    existing_params = float(profile.get("Params_M") or profile.get("parameters") or 0.0)
    existing_gflops = float(profile.get("GFLOPs") or profile.get("gflops") or 0.0)

    if existing_params <= 0.0 or existing_gflops <= 0.0:
        weights_path = _find_best_weights(results_root)
        if weights_path:
            computed = _compute_weights_stats(weights_path)
            if existing_params <= 0.0 and "parameters" in computed:
                profile["parameters"] = computed["parameters"]
                profile["Params_M"] = computed["Params_M"]
            if existing_gflops <= 0.0 and "GFLOPs" in computed:
                profile["GFLOPs"] = computed["GFLOPs"]
                profile["gflops"] = computed["gflops"]

    if "GFLOPs" in profile and "gflops" not in profile:
        profile["gflops"] = profile["GFLOPs"]
    elif "gflops" in profile and "GFLOPs" not in profile:
        profile["GFLOPs"] = profile["gflops"]

    if "Params_M" in profile and "parameters" not in profile and float(profile["Params_M"] or 0.0) > 0:
        profile["parameters"] = int(round(float(profile["Params_M"]) * 1e6))

    if profile:
        os.makedirs(comp_dir, exist_ok=True)
        with open(profile_path, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2)

    return profile
