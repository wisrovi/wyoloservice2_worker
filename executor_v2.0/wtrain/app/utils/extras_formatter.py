"""Human-readable formatter for NeuralForge AI extras analysis JSON reports."""

from typing import Any, Dict, List, Tuple


MODULE_DESCRIPTIONS: Dict[str, str] = {
    "data_quality": "Audits training and validation images for file corruption, sub-minimum resolution (<64px), and cross-split pixel duplicates.",
    "adversarial": "Evaluates model robustness against FGSM/PGD adversarial perturbations and measures accuracy retention under attack.",
    "bootstrap": "Estimates 95% confidence intervals for primary performance metrics via bootstrap resampling on the evaluation set.",
    "complexity": "Profiles parameter count, computational cost (GFLOPs), memory footprint, and inference latency.",
    "cross_domain": "Measures generalization stability under domain shifts (lighting, contrast, blur, and weather variations).",
    "failures": "Identifies critical false positives, false negatives, and hard-example failure patterns.",
    "feature_space": "Analyzes latent embedding separability, cluster cohesion, and inter-class margin in feature space.",
    "quantitative_xai": "Quantifies Eigen-CAM faithfulness using Deletion AUC, Insertion AUC, and Monte Carlo variance.",
    "robustness": "Evaluates performance degradation across progressive Gaussian noise, blur, and brightness corruptions.",
    "uncertainty": "Measures prediction calibration, Expected Calibration Error (ECE), and predictive entropy.",
}


def _flatten_clean(payload: Any, prefix: str = "") -> List[Tuple[str, str]]:
    """Flatten nested JSON metrics into readable label-value pairs.

    Args:
        payload (Any): Parsed JSON object.
        prefix (str): Nested key prefix.

    Returns:
        List[Tuple[str, str]]: Human-readable metric name and formatted value pairs.
    """
    rows: List[Tuple[str, str]] = []
    if isinstance(payload, dict):
        for key, val in payload.items():
            clean_key = str(key).replace("_", " ").title()
            label = f"{prefix} - {clean_key}" if prefix else clean_key
            if isinstance(val, bool):
                rows.append((label, "Yes" if val else "No"))
            elif isinstance(val, int):
                rows.append((label, f"{val:,}"))
            elif isinstance(val, float):
                rows.append((label, f"{val:.4f}"))
            elif isinstance(val, str) and len(val) <= 80:
                rows.append((label, val))
            elif isinstance(val, dict):
                rows.extend(_flatten_clean(val, label))
    return rows[:10]


def format_extras_section(folder_name: str, json_data: Dict[str, Any]) -> Tuple[str, List[List[str]]]:
    """Build a polished technical narrative and structured metric table for an extras module.

    Args:
        folder_name (str): Subdirectory name under extras/.
        json_data (Dict[str, Any]): Parsed JSON payload from that subdirectory.

    Returns:
        Tuple[str, List[List[str]]]: Narrative summary paragraph and table rows [Metric, Value].
    """
    base_desc = MODULE_DESCRIPTIONS.get(
        folder_name,
        f"Technical evaluation module '{folder_name.replace('_', ' ')}' summarizing model behavior.",
    )
    rows = _flatten_clean(json_data)
    if not rows:
        narrative = f"{base_desc} No numeric summary metrics were emitted for this run."
        return narrative, []

    highlights = ", ".join(f"{label}: {val}" for label, val in rows[:4])
    narrative = f"{base_desc} Observed key indicators: {highlights}."
    table_rows = [[label, val] for label, val in rows]
    return narrative, table_rows
