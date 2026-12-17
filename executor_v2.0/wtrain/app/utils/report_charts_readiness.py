"""Generate 300 DPI readiness breakdown gauge and train/val loss gap charts."""

import csv
import os
from typing import List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NF_NAVY = "#0F172A"
NF_BLUE = "#3B82F6"
NF_CYAN = "#06B6D4"
NF_EMERALD = "#10B981"
NF_AMBER = "#F59E0B"
NF_RED = "#EF4444"
NF_SLATE = "#334155"
NF_ICE = "#F8FAFC"


def generate_readiness_gauge_chart(
    output_path: str,
    fitness_pts: int,
    dq_pts: int,
    xai_pts: int,
    ece_pts: int,
    total_score: int,
) -> str:
    """Render a 300 DPI horizontal breakdown of the 0-100 Production Readiness Score.

    Args:
        output_path (str): Destination PNG file path.
        fitness_pts (int): Points from model fitness (max 55).
        dq_pts (int): Points from dataset quality (max 15).
        xai_pts (int): Points from XAI faithfulness (max 15).
        ece_pts (int): Points from calibration ECE (max 15).
        total_score (int): Total readiness score (0-100).

    Returns:
        str: Output PNG file path.
    """
    labels = ["Calibración ECE (15)", "Fidelidad XAI (15)", "Higiene Datos (15)", "Rendimiento (55)"]
    obtained = [ece_pts, xai_pts, dq_pts, fitness_pts]
    maximums = [15, 15, 15, 55]
    colors = [NF_CYAN, NF_BLUE, NF_EMERALD, NF_NAVY]

    fig, ax = plt.subplots(figsize=(7.0, 2.9), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    ax.barh(labels, maximums, color="#E2E8F0", height=0.52, label="Máximo")
    bars = ax.barh(labels, obtained, color=colors, height=0.52, label="Obtenido")
    for bar, got, mx in zip(bars, obtained, maximums):
        ax.text(mx + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{got}/{mx} pts", va="center", fontsize=8.5, fontweight="bold", color=NF_NAVY)

    ax.set_xlim(0, 68)
    ax.set_title(f"Desglose del Índice de Madurez: {total_score}/100", fontsize=11, fontweight="bold", color=NF_NAVY, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_loss_gap_chart(results_csv_path: str, output_path: str) -> str:
    """Plot train vs validation loss with shaded generalization gap at 300 DPI.

    Args:
        results_csv_path (str): Path to Ultralytics results.csv.
        output_path (str): Destination PNG file path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    if not results_csv_path or not os.path.isfile(results_csv_path):
        return ""
    epochs: List[int] = []
    tr_losses: List[float] = []
    val_losses: List[float] = []
    with open(results_csv_path, "r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh), start=1):
            clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k}
            tr_raw = clean.get("train/loss") or clean.get("train/box_loss")
            vl_raw = clean.get("val/loss") or clean.get("val/box_loss")
            if tr_raw and vl_raw:
                try:
                    epochs.append(int(float(clean.get("epoch", idx))))
                    tr_losses.append(float(tr_raw))
                    val_losses.append(float(vl_raw))
                except ValueError:
                    continue
    if not epochs:
        return ""

    fig, ax = plt.subplots(figsize=(6.8, 3.0), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")
    ax.plot(epochs, tr_losses, marker="o", color=NF_EMERALD, linewidth=2.0, label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", color=NF_AMBER, linewidth=2.0, label="Val Loss")
    ax.fill_between(epochs, tr_losses, val_losses, color=NF_RED, alpha=0.10, label="Brecha (Gap)")
    gap = val_losses[-1] - tr_losses[-1]
    ax.set_title(f"Diagnóstico de Convergencia (Gap Final: {gap:+.3f})", fontsize=10.5, fontweight="bold", color=NF_NAVY, loc="left")
    ax.set_xlabel("Época", fontsize=9, color=NF_SLATE)
    ax.set_ylabel("Pérdida (Loss)", fontsize=9, color=NF_SLATE)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
