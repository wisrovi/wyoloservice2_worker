"""Generate NeuralForge AI branded PNG visualizations for all extras analysis folders."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NF_NAVY = "#0F172A"
NF_EMERALD = "#10B981"
NF_BLUE = "#3B82F6"
NF_AMBER = "#F59E0B"
NF_SLATE = "#334155"
NF_MUTED = "#64748B"
NF_ICE = "#F8FAFC"


def _flatten_numeric_metrics(payload: Any, prefix: str = "") -> List[Tuple[str, float]]:
    """Extract readable numeric metrics from nested JSON dictionaries.

    Args:
        payload (Any): Parsed JSON object.
        prefix (str): Current key prefix for nested fields.

    Returns:
        List[Tuple[str, float]]: List of (label, float_value) pairs.
    """
    items: List[Tuple[str, float]] = []
    if isinstance(payload, dict):
        for key, val in payload.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                items.append((label, float(val)))
            elif isinstance(val, dict):
                items.extend(_flatten_numeric_metrics(val, label))
    return items[:12]


def render_metrics_bar_chart(
    title: str,
    metrics: List[Tuple[str, float]],
    output_path: str,
) -> bool:
    """Render a clean NeuralForge AI horizontal bar chart PNG for a list of metrics.

    Args:
        title (str): Chart title.
        metrics (List[Tuple[str, float]]): Metric labels and numeric values.
        output_path (str): Destination PNG file path.

    Returns:
        bool: True if a chart was generated, False if no numeric metrics existed.
    """
    if not metrics:
        return False

    labels = [m[0][-34:] for m in metrics][::-1]
    values = [m[1] for m in metrics][::-1]
    palette = [NF_BLUE, NF_EMERALD, NF_AMBER, NF_SLATE]
    colors = [palette[idx % len(palette)] for idx in range(len(values))]

    fig, ax = plt.subplots(figsize=(9, max(3.6, 0.48 * len(labels) + 1.4)), dpi=300)
    fig.patch.set_facecolor(NF_ICE)
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, values, color=colors, edgecolor=NF_NAVY, linewidth=0.5, height=0.62)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2.0,
            f"  {val:.4g}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=NF_NAVY,
            fontweight="bold",
        )

    ax.set_title(title, fontsize=12, fontweight="bold", color=NF_NAVY, pad=12, loc="left")
    ax.tick_params(axis="both", labelsize=8.5, colors=NF_SLATE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NF_MUTED)
    ax.spines["bottom"].set_color(NF_MUTED)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color=NF_MUTED)

    max_val = max(abs(v) for v in values) if values else 1.0
    if max_val > 0:
        ax.set_xlim(right=max(values) * 1.18 if max(values) > 0 else 1.0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=NF_ICE)
    plt.close(fig)
    return True


def generate_extras_charts(extras_root: str = "/wyolo/worker/train_service_results/extras") -> List[str]:
    """Generate PNG charts for every subdirectory under extras containing JSON metrics.

    Args:
        extras_root (str): Root extras artifacts directory.

    Returns:
        List[str]: Paths of generated PNG chart files.
    """
    root = Path(extras_root)
    if not root.is_dir():
        return []

    generated: List[str] = []
    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir() or subdir.name == "report":
            continue
        existing_pngs = list(subdir.glob("*.png"))
        if existing_pngs:
            generated.extend(str(p) for p in existing_pngs)
            continue

        json_files = sorted(subdir.glob("*.json"))
        metrics: List[Tuple[str, float]] = []
        for jf in json_files:
            try:
                with open(jf, "r", encoding="utf-8") as fh:
                    parsed = json.load(fh)
                metrics.extend(_flatten_numeric_metrics(parsed))
            except (OSError, ValueError):
                continue

        if not metrics:
            continue

        chart_title = f"NeuralForge AI - {subdir.name.replace('_', ' ').title()} Analysis"
        out_png = subdir / f"{subdir.name}_summary.png"
        if render_metrics_bar_chart(chart_title, metrics[:12], str(out_png)):
            generated.append(str(out_png))

    return generated
