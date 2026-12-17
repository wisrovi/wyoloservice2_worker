"""GPU compute time and energy/cost estimation for the next suggested experiment."""

import os
from typing import Any, Dict, List

import yaml
from docx import Document

from utils.report_docx_helpers import add_section_heading, add_styled_table
from utils.study_telemetry_reader import load_json_dict


def _read_suggested_config(report_dir: str, fallback_epochs: int, fallback_model: str) -> Dict[str, Any]:
    """Read suggested hyperparameters from config_train.yaml if present.

    Args:
        report_dir (str): Report output directory containing config_train.yaml.
        fallback_epochs (int): Fallback epoch count when config_train.yaml is absent.
        fallback_model (str): Fallback model name when config_train.yaml is absent.

    Returns:
        Dict[str, Any]: Suggested epochs, imgsz, and model name.
    """
    cfg_path = os.path.join(report_dir, "config_train.yaml")
    suggested_epochs = max(int(fallback_epochs or 2) * 10, 30)
    suggested_model = fallback_model or "yolo26n-cls.pt"
    suggested_imgsz = 640
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            if isinstance(data, dict):
                train_cfg = data.get("train") if isinstance(data.get("train"), dict) else data
                suggested_epochs = int(train_cfg.get("epochs") or suggested_epochs)
                suggested_imgsz = int(train_cfg.get("imgsz") or suggested_imgsz)
                suggested_model = str(data.get("model") or train_cfg.get("model") or suggested_model)
        except Exception:
            pass
    return {
        "epochs": max(suggested_epochs, 1),
        "imgsz": suggested_imgsz,
        "model": suggested_model,
    }


def estimate_next_experiment_compute(
    results_root: str,
    report_dir: str,
    observed_epochs: int,
    model_name: str,
    kwh_rate_usd: float = 0.18,
    cloud_gpu_hourly_usd: float = 0.65,
) -> Dict[str, Any]:
    """Estimate GPU duration, energy consumption, and reference cost for suggested retraining.

    Args:
        results_root (str): Root output directory for the current training run.
        report_dir (str): Report output directory containing config_train.yaml.
        observed_epochs (int): Epochs completed in the current run.
        model_name (str): Current model architecture name.
        kwh_rate_usd (float, optional): Reference electricity rate in USD/kWh. Defaults to 0.18.
        cloud_gpu_hourly_usd (float, optional): Reference cloud GPU rate in USD/h. Defaults to 0.65.

    Returns:
        Dict[str, Any]: Structured compute estimation metrics and scenario rows.
    """
    prof = load_json_dict(os.path.join(results_root, "extras", "complexity", "complexity_profile.json"))
    hw = load_json_dict(os.path.join(report_dir, "hardware_telemetry.json"))
    sugg = _read_suggested_config(report_dir, observed_epochs, model_name)

    obs_ep = max(int(observed_epochs or 1), 1)
    obs_sec = float(hw.get("train_duration_sec") or prof.get("train_duration_sec") or obs_ep * 18.0)
    sec_per_epoch = max(obs_sec / obs_ep, 2.0)
    gpu_watts = float(hw.get("gpu_power_watts") or 220.0)
    total_kw = (gpu_watts + 80.0) / 1000.0

    sug_ep = sugg["epochs"]
    est_hours_1 = (sec_per_epoch * sug_ep) / 3600.0
    est_kwh_1 = est_hours_1 * total_kw
    est_cost_local_1 = est_kwh_1 * kwh_rate_usd
    est_cost_cloud_1 = est_hours_1 * cloud_gpu_hourly_usd

    return {
        "observed_epochs": obs_ep,
        "sec_per_epoch": round(sec_per_epoch, 2),
        "suggested": sugg,
        "gpu_watts": round(gpu_watts, 1),
        "est_minutes_single": round(est_hours_1 * 60.0, 1),
        "est_kwh_single": round(est_kwh_1, 4),
        "est_cost_local_usd": round(est_cost_local_1, 4),
        "est_cost_cloud_usd": round(est_cost_cloud_1, 4),
        "hpo_5_minutes": round(est_hours_1 * 60.0 * 5.0, 1),
        "hpo_5_cloud_usd": round(est_cost_cloud_1 * 5.0, 4),
        "ft_half_minutes": round(est_hours_1 * 30.0, 1),
        "ft_half_cloud_usd": round(est_cost_cloud_1 * 0.5, 4),
    }


def append_compute_cost_section(
    doc: Document,
    results_root: str,
    report_dir: str,
    observed_epochs: int,
    model_name: str,
    i18n: Dict[str, Any],
) -> None:
    """Append GPU time, energy, and cost estimation table for the next suggested experiment.

    Args:
        doc (Document): Target Word document.
        results_root (str): Root output directory for the current training run.
        report_dir (str): Report output directory containing config_train.yaml.
        observed_epochs (int): Epochs completed in the current run.
        model_name (str): Current model architecture name.
        i18n (Dict[str, Any]): Localized string templates.
    """
    est = estimate_next_experiment_compute(results_root, report_dir, observed_epochs, model_name)
    sugg = est["suggested"]
    add_section_heading(
        doc,
        i18n.get("compute_est_title", "Next Experiment GPU Time & Cost Estimation"),
        level=2,
    )
    rows: List[List[str]] = [
        [
            i18n.get("ce_row_single", "Suggested config_train.yaml ({ep} epochs, {mdl})").format(ep=sugg["epochs"], mdl=sugg["model"]),
            f"{est['est_minutes_single']:.1f} min",
            f"{est['est_kwh_single']:.4f} kWh",
            f"${est['est_cost_local_usd']:.4f} USD",
            f"${est['est_cost_cloud_usd']:.4f} USD",
        ],
        [
            i18n.get("ce_row_ft", "Light Fine-Tuning (50% epochs)"),
            f"{est['ft_half_minutes']:.1f} min",
            f"{est['est_kwh_single'] * 0.5:.4f} kWh",
            f"${est['est_cost_local_usd'] * 0.5:.4f} USD",
            f"${est['ft_half_cloud_usd']:.4f} USD",
        ],
        [
            i18n.get("ce_row_hpo", "Distributed Optuna HPO (5 trials)"),
            f"{est['hpo_5_minutes']:.1f} min",
            f"{est['est_kwh_single'] * 5.0:.4f} kWh",
            f"${est['est_cost_local_usd'] * 5.0:.4f} USD",
            f"${est['hpo_5_cloud_usd']:.4f} USD",
        ],
    ]
    add_styled_table(
        doc,
        i18n.get("compute_est_headers", ["Scenario", "Estimated GPU Time", "Energy (kWh)", "On-Prem Power", "Cloud GPU Ref."]),
        rows,
    )
    doc.add_paragraph(
        i18n.get(
            "compute_est_note",
            "Baseline pace: {spe:.1f}s/epoch at {w:.0f}W GPU TDP (+80W host overhead).",
        ).format(spe=est["sec_per_epoch"], w=est["gpu_watts"])
    )
