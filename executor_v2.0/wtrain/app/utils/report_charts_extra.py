"""Generate 300 DPI performance summary and learning-rate schedule charts for Word/PDF reports."""

import csv
import os
from typing import Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NF_NAVY = "#0F172A"
NF_BLUE = "#3B82F6"
NF_EMERALD = "#10B981"
NF_AMBER = "#F59E0B"
NF_INDIGO = "#6366F1"
NF_SLATE = "#334155"
NF_ICE = "#F8FAFC"


def generate_final_metrics_bar(
    output_path: str,
    fitness: float,
    precision: float,
    recall: float,
    map50: float,
    map95: float,
) -> str:
    """Render a 300 DPI horizontal bar chart of core model performance metrics.

    Args:
        output_path (str): Destination PNG file path.
        fitness (float): Overall fitness metric.
        precision (float): Precision or top-1 accuracy.
        recall (float): Recall metric.
        map50 (float): mAP@50 metric.
        map95 (float): mAP@50-95 metric.

    Returns:
        str: Output PNG path if generated.
    """
    items = [
        ("Fitness", fitness),
        ("Precision / Top-1", precision),
        ("Recall", recall),
        ("mAP@50", map50),
        ("mAP@50-95", map95),
    ]
    labels = [k for k, _ in items][::-1]
    vals = [max(0.0, min(1.0, float(v))) * 100.0 for _, v in items][::-1]
    colors = [NF_BLUE, NF_EMERALD, NF_AMBER, NF_INDIGO, NF_NAVY]

    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, vals, color=colors, edgecolor=NF_NAVY, linewidth=0.5, height=0.58)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold", color=NF_NAVY)
    ax.set_xlim(0, 114)
    ax.set_title("Final Performance Metrics (%)", fontsize=11, fontweight="bold", color=NF_NAVY, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_lr_schedule_chart(results_csv_path: str, output_path: str) -> str:
    """Plot learning rate progression (lr/pg0) across epochs at 300 DPI.

    Args:
        results_csv_path (str): Path to Ultralytics results.csv.
        output_path (str): Destination PNG file path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    if not results_csv_path or not os.path.isfile(results_csv_path):
        return ""
    epochs: List[int] = []
    lrs: List[float] = []
    with open(results_csv_path, "r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh), start=1):
            clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k}
            lr_raw = clean.get("lr/pg0")
            if lr_raw:
                try:
                    epochs.append(int(float(clean.get("epoch", idx))))
                    lrs.append(float(lr_raw))
                except ValueError:
                    continue
    if not epochs:
        return ""
    fig, ax = plt.subplots(figsize=(6.8, 3.0), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    ax.plot(epochs, lrs, marker="o", color=NF_INDIGO, linewidth=2.0)
    ax.set_title("Learning Rate Schedule (lr/pg0)", fontsize=10.5, fontweight="bold", color=NF_NAVY, loc="left")
    ax.set_xlabel("Epoch", fontsize=9, color=NF_SLATE)
    ax.set_ylabel("LR", fontsize=9, color=NF_SLATE)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
