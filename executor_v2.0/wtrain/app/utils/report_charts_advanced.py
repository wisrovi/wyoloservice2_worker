"""Generate 300 DPI executive radar, epoch loss curve, and split balance charts."""

import csv
import os
from typing import Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NF_NAVY = "#0F172A"
NF_BLUE = "#3B82F6"
NF_EMERALD = "#10B981"
NF_AMBER = "#F59E0B"
NF_SLATE = "#334155"
NF_ICE = "#F8FAFC"


def generate_executive_radar_chart(
    output_path: str,
    fitness: float,
    precision: float,
    recall: float,
    xai_score: float,
    calib_score: float,
    robust_score: float,
) -> str:
    """Render a 6-axis 300 DPI radar chart summarizing model readiness.

    Args:
        output_path (str): Destination PNG path.
        fitness (float): Normalized fitness [0, 1].
        precision (float): Normalized precision [0, 1].
        recall (float): Normalized recall [0, 1].
        xai_score (float): Normalized XAI faithfulness [0, 1].
        calib_score (float): Normalized calibration [0, 1].
        robust_score (float): Normalized robustness [0, 1].

    Returns:
        str: Output PNG path if created.
    """
    labels = ["Fitness", "Precision", "Recall", "XAI Fidelity", "Calibration", "Robustness"]
    vals = [max(0.0, min(1.0, v)) * 100.0 for v in [fitness, precision, recall, xai_score, calib_score, robust_score]]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals += vals[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.4, 4.4), subplot_kw={"polar": True}, dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    ax.plot(angles, vals, color=NF_BLUE, linewidth=2.2)
    ax.fill(angles, vals, color=NF_BLUE, alpha=0.22)
    ax.set_ylim(0, 100)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold", color=NF_NAVY)
    ax.set_title("NeuralForge AI 6-Axis Quality Profile (%)", fontsize=10.5, fontweight="bold", color=NF_NAVY, pad=14)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_loss_convergence_chart(results_csv_path: str, output_path: str) -> str:
    """Plot epoch-by-epoch Train vs Validation loss from Ultralytics results.csv at 300 DPI.

    Args:
        results_csv_path (str): Path to results.csv.
        output_path (str): Destination PNG path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    if not results_csv_path or not os.path.isfile(results_csv_path):
        return ""
    epochs: List[int] = []
    train_vals: List[float] = []
    val_vals: List[float] = []
    with open(results_csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k}
            t_raw = clean.get("train/loss") or clean.get("train/box_loss")
            v_raw = clean.get("val/loss") or clean.get("val/box_loss")
            if t_raw and v_raw:
                try:
                    epochs.append(int(float(clean.get("epoch", idx))))
                    train_vals.append(float(t_raw))
                    val_vals.append(float(v_raw))
                except ValueError:
                    continue
    if not epochs:
        return ""
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    ax.plot(epochs, train_vals, marker="o", color=NF_BLUE, linewidth=2.0, label="Train Loss")
    ax.plot(epochs, val_vals, marker="s", color=NF_AMBER, linewidth=2.0, label="Val Loss")
    best_i = min(range(len(val_vals)), key=lambda i: val_vals[i])
    ax.axvline(epochs[best_i], color=NF_EMERALD, linestyle="--", linewidth=1.2, alpha=0.85)
    ax.annotate(
        f"Best Epoch {epochs[best_i]}\n(Val={val_vals[best_i]:.3f})",
        xy=(epochs[best_i], val_vals[best_i]),
        xytext=(0, -28),
        textcoords="offset points",
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#ECFDF5", "ec": NF_EMERALD, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": NF_EMERALD, "lw": 0.9},
    )
    gap_i = max(range(len(epochs)), key=lambda i: val_vals[i] - train_vals[i])
    max_gap = val_vals[gap_i] - train_vals[gap_i]
    if max_gap > 0.25:
        ax.fill_between(epochs, train_vals, val_vals, color="#FCA5A5", alpha=0.22, label=f"Divergence ({max_gap:+.2f})")
        ax.annotate(
            f"Max Gap {max_gap:+.2f}",
            xy=(epochs[gap_i], (val_vals[gap_i] + train_vals[gap_i]) / 2.0),
            xytext=(12, 8),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FEF2F2", "ec": "#EF4444", "lw": 0.8},
        )
    ax.set_title("Epoch Convergence: Train vs Validation Loss", fontsize=11, fontweight="bold", color=NF_NAVY, loc="left")
    ax.set_xlabel("Epoch", fontsize=9, color=NF_SLATE)
    ax.set_ylabel("Loss", fontsize=9, color=NF_SLATE)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_split_balance_chart(ds_stats: Dict[str, int], output_path: str) -> str:
    """Render a 300 DPI bar chart of Train / Val / Test split sizes.

    Args:
        ds_stats (Dict[str, int]): Dataset split counts dictionary.
        output_path (str): Destination PNG path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    counts = [int(ds_stats.get("train_count", 0)), int(ds_stats.get("val_count", 0)), int(ds_stats.get("test_count", 0))]
    if sum(counts) <= 0:
        return ""
    labels = ["Train", "Validation", "Test"]
    colors = [NF_BLUE, NF_EMERALD, NF_AMBER]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    bars = ax.bar(labels, counts, color=colors, edgecolor=NF_NAVY, linewidth=0.6, width=0.5)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f" {cnt}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NF_NAVY)
    ax.set_title("Dataset Split Distribution (Images)", fontsize=10.5, fontweight="bold", color=NF_NAVY, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
