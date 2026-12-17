"""Generate 300 DPI task-aware performance summary and learning-rate schedule charts."""

import csv
import os
from typing import List, Tuple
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
    task_style: str = "detect",
    top5: float = 1.0,
    val_loss: float = 0.0,
    study_name: str = "",
    model_name: str = "",
) -> str:
    """Render a 300 DPI task-aware horizontal bar chart of core model metrics.

    Args:
        output_path (str): Destination PNG file path.
        fitness (float): Overall fitness metric.
        precision (float): Precision or top-1 accuracy.
        recall (float): Recall metric.
        map50 (float): mAP@50 metric.
        map95 (float): mAP@50-95 metric.
        task_style (str): Task type ('classify', 'detect', 'segment').
        top5 (float): Top-5 accuracy for classification.
        val_loss (float): Validation loss for stability proxy.
        study_name (str): Study identifier for subtitle.
        model_name (str): Model weights name for subtitle.

    Returns:
        str: Output PNG path if generated.
    """
    if "class" in task_style.lower():
        stability = max(0.0, min(1.0, 1.0 / (1.0 + max(0.0, val_loss))))
        items: List[Tuple[str, float]] = [
            ("Fitness Global", fitness),
            ("Accuracy Top-1", precision),
            ("Accuracy Top-5", top5),
            ("Estabilidad (1/(1+Loss))", stability),
        ]
    else:
        items = [
            ("Fitness Global", fitness),
            ("Precisión", precision),
            ("Recall", recall),
            ("mAP@50", map50),
            ("mAP@50-95", map95),
        ]

    labels = [k for k, _ in items][::-1]
    vals = [max(0.0, min(1.0, float(v))) * 100.0 for _, v in items][::-1]
    palette = [NF_BLUE, NF_EMERALD, NF_AMBER, NF_INDIGO, NF_NAVY][: len(items)]

    fig, ax = plt.subplots(figsize=(7.0, 3.3), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, vals, color=palette, edgecolor=NF_NAVY, linewidth=0.5, height=0.56)
    ax.axvline(80.0, color="#94A3B8", linestyle=":", linewidth=1.2, label="Objetivo 80%")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold", color=NF_NAVY)
    ax.set_xlim(0, 116)
    ax.set_title("Métricas Finales de Rendimiento (%)", fontsize=10.5, fontweight="bold", color=NF_NAVY, loc="left", pad=16 if study_name else 8)
    if study_name:
        sub_txt = f"{study_name} ({model_name})"[:68]
        ax.text(0.0, 1.02, sub_txt, transform=ax.transAxes, fontsize=8.2, color=NF_SLATE, va="bottom")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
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
    ax.plot(epochs, lrs, marker="o", color=NF_INDIGO, linewidth=2.2)
    ax.fill_between(epochs, lrs, color=NF_INDIGO, alpha=0.10)
    ax.annotate(f"{lrs[0]:.5f}", (epochs[0], lrs[0]), textcoords="offset points", xytext=(6, 6), fontsize=8, color=NF_NAVY)
    if len(epochs) > 1:
        ax.annotate(f"{lrs[-1]:.5f}", (epochs[-1], lrs[-1]), textcoords="offset points", xytext=(-36, 6), fontsize=8, color=NF_NAVY)
    ax.set_title("Evolución de la Tasa de Aprendizaje (lr/pg0)", fontsize=10.5, fontweight="bold", color=NF_NAVY, loc="left")
    ax.set_xlabel("Época", fontsize=9, color=NF_SLATE)
    ax.set_ylabel("Tasa (LR)", fontsize=9, color=NF_SLATE)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
