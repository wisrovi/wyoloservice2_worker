"""Hyperparameter recommendation and next-run config_train.yaml generator."""

from copy import deepcopy
import os
from typing import Any, Dict, List, Tuple
import yaml


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    """Convert Pydantic model or dict into a plain dictionary.

    Args:
        obj (Any): Input configuration object.

    Returns:
        Dict[str, Any]: Plain Python dictionary representation.
    """
    if isinstance(obj, dict):
        return deepcopy(obj)
    try:
        return obj.model_dump()
    except AttributeError:
        return {}


def build_hyperparam_recommendations(
    base_config: Dict[str, Any],
    fitness: float,
    data_quality: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Generate suggested next-run YAML configuration and human-readable rationale rows.

    Args:
        base_config (Dict[str, Any]): Original training configuration dictionary.
        fitness (float): Achieved primary validation/test fitness metric (0.0 - 1.0).
        data_quality (Dict[str, Any]): Summary dictionary from pre-train data quality audit.

    Returns:
        Tuple[Dict[str, Any], List[Dict[str, str]]]: Suggested YAML config and rationale list.
    """
    suggested = deepcopy(base_config)
    train_cfg = suggested.setdefault("train", {})
    reasons: List[Dict[str, str]] = []

    current_epochs = int(train_cfg.get("epochs", 10) or 10)
    current_lr0 = float(train_cfg.get("lr0", 0.01) or 0.01)
    current_imgsz = int(train_cfg.get("imgsz", 640) or 640)
    current_patience = int(train_cfg.get("patience", 50) or 50)

    if fitness < 0.70:
        new_epochs = min(max(current_epochs * 2, current_epochs + 20), 150)
        new_lr0 = round(max(current_lr0 * 0.5, 0.001), 5)
        train_cfg["epochs"] = new_epochs
        train_cfg["lr0"] = new_lr0
        train_cfg["cos_lr"] = True
        reasons.append({
            "parameter": "epochs / lr0 / cos_lr",
            "current": f"epochs={current_epochs}, lr0={current_lr0}",
            "suggested": f"epochs={new_epochs}, lr0={new_lr0}, cos_lr=True",
            "rationale": "Fitness below 0.70; extended training with cosine LR decay improves convergence.",
        })
    elif fitness < 0.90:
        new_epochs = min(current_epochs + 25, 120)
        train_cfg["epochs"] = new_epochs
        train_cfg["lrf"] = 0.01
        train_cfg["patience"] = min(current_patience, 25)
        reasons.append({
            "parameter": "epochs / lrf / patience",
            "current": f"epochs={current_epochs}, patience={current_patience}",
            "suggested": f"epochs={new_epochs}, lrf=0.01, patience={train_cfg['patience']}",
            "rationale": "Moderate fitness (0.70-0.90); fine-grained schedule refinement.",
        })
    else:
        train_cfg["patience"] = min(current_patience, 15)
        train_cfg["weight_decay"] = 0.0005
        reasons.append({
            "parameter": "patience / weight_decay",
            "current": f"patience={current_patience}",
            "suggested": f"patience={train_cfg['patience']}, weight_decay=0.0005",
            "rationale": "High fitness (>=0.90); regularize and stop early to avoid overfitting.",
        })

    if current_imgsz < 640 and str(suggested.get("type", "")).lower() != "classify":
        train_cfg["imgsz"] = 640
        reasons.append({
            "parameter": "imgsz",
            "current": str(current_imgsz),
            "suggested": "640",
            "rationale": "Standard 640px resolution improves small-object recall.",
        })

    dup_count = int(data_quality.get("duplicate_count", 0) or 0)
    if dup_count > 0:
        train_cfg["mosaic"] = 0.8
        train_cfg["mixup"] = 0.1
        reasons.append({
            "parameter": "mosaic / mixup",
            "current": "default",
            "suggested": "mosaic=0.8, mixup=0.1",
            "rationale": f"Detected {dup_count} duplicate images; augmentation reduces memorization.",
        })

    return suggested, reasons


def _sanitize_yaml_value(val: Any) -> Any:
    """Recursively keep only clean YAML-serializable primitives, stripping live object reprs."""
    if isinstance(val, dict):
        return {str(k): _sanitize_yaml_value(v) for k, v in val.items() if not (isinstance(v, str) and "object at 0x" in v)}
    if isinstance(val, list):
        return [_sanitize_yaml_value(item) for item in val]
    if isinstance(val, (str, int, float, bool)) or val is None:
        return None if (isinstance(val, str) and "object at 0x" in val) else val
    return str(val)


def export_suggested_config_yaml(
    source_yaml_path: str,
    output_yaml_path: str,
    fitness: float,
    data_quality: Dict[str, Any],
) -> Tuple[str, List[Dict[str, str]]]:
    """Load base YAML, apply hyperparameter recommendations, and write config_train.yaml.

    Args:
        source_yaml_path (str): Path to original user train_config.yaml.
        output_yaml_path (str): Destination path for suggested config_train.yaml.
        fitness (float): Achieved fitness score.
        data_quality (Dict[str, Any]): Pre-train data quality summary.

    Returns:
        Tuple[str, List[Dict[str, str]]]: Written YAML path and list of recommendation rows.
    """
    base_cfg: Dict[str, Any] = {}
    if source_yaml_path and os.path.isfile(source_yaml_path):
        with open(source_yaml_path, "r", encoding="utf-8") as fh:
            base_cfg = _sanitize_yaml_value(yaml.safe_load(fh) or {})

    suggested, reasons = build_hyperparam_recommendations(base_cfg, fitness, data_quality)
    os.makedirs(os.path.dirname(output_yaml_path), exist_ok=True)
    with open(output_yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(suggested, fh, default_flow_style=False, sort_keys=False, allow_unicode=True)

    return output_yaml_path, reasons
