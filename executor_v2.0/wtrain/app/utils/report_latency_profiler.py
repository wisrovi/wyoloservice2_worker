"""Multi-hardware estimated inference latency profiler (FP32 vs FP16 vs INT8 TensorRT/ONNX)."""

import os
from typing import Any, Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.report_docx_helpers import add_image_block, add_section_heading, add_styled_table

_HW_PROFILES: List[Tuple[str, float, float, bool]] = [
    ("NVIDIA RTX 4090 (Datacenter)", 0.25, 0.8, True),
    ("NVIDIA L4 / RTX 3060 (Server)", 0.48, 1.6, True),
    ("NVIDIA Jetson Orin (Edge)", 1.35, 4.2, True),
    ("CPU x86_64 AVX-512 (ONNX)", 5.80, 14.0, False),
]


def compute_multi_hardware_latency(gflops: float) -> List[Dict[str, Any]]:
    """Estimate FP32, FP16, and INT8 latency (ms) and max FPS across hardware targets.

    Args:
        gflops (float): Model computational cost in GFLOPs.

    Returns:
        List[Dict[str, Any]]: Per-hardware latency estimates and real-time viability.
    """
    eff_g = gflops if gflops > 0 else 4.0
    results: List[Dict[str, Any]] = []
    for hw_name, factor, min_fp16, has_trt in _HW_PROFILES:
        fp16_ms = round(max(min_fp16, eff_g * factor), 1)
        fp32_ms = round(fp16_ms * 1.85, 1)
        int8_ms = round(fp16_ms * (0.58 if has_trt else 0.78), 1)
        max_fps = int(round(1000.0 / max(int8_ms, 0.1)))
        results.append({
            "hardware": hw_name,
            "fp32_ms": fp32_ms,
            "fp16_ms": fp16_ms,
            "int8_ms": int8_ms,
            "max_fps": max_fps,
            "realtime": "APTO (>=30 FPS)" if max_fps >= 30 else "NO APTO (<30 FPS)",
        })
    return results


def render_latency_chart(profiles: List[Dict[str, Any]], output_path: str) -> str:
    """Render a 300 DPI grouped bar chart comparing FP32, FP16, and INT8 latency.

    Args:
        profiles (List[Dict[str, Any]]): Computed hardware latency profiles.
        output_path (str): Destination PNG file path.

    Returns:
        str: Output PNG path if created, else empty string.
    """
    if not profiles or not output_path:
        return ""
    labels = [p["hardware"].split(" (")[0] for p in profiles]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    ax.bar(x - w, [p["fp32_ms"] for p in profiles], width=w, color="#64748B", label="PyTorch / ONNX FP32")
    ax.bar(x, [p["fp16_ms"] for p in profiles], width=w, color="#3B82F6", label="TensorRT / ONNX FP16")
    ax.bar(x + w, [p["int8_ms"] for p in profiles], width=w, color="#10B981", label="TensorRT INT8")
    ax.axhline(33.3, color="#EF4444", linestyle="--", linewidth=1.0, label="30 FPS Threshold (33.3 ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color="#0F172A")
    ax.set_ylabel("Est. Latency (ms/img)", fontsize=9, color="#334155")
    ax.set_title("Multi-Hardware Inference Latency Profile (FP32 vs FP16 vs INT8)", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def append_multi_hardware_latency_section(
    doc: Any,
    gflops: float,
    i18n: Dict[str, Any],
    report_dir: str = "",
) -> None:
    """Append the multi-hardware FP32/FP16/INT8 latency table and 300 DPI chart.

    Args:
        doc (Any): Target Word document.
        gflops (float): Measured model GFLOPs.
        i18n (Dict[str, Any]): Localized template strings.
        report_dir (str): Report output directory for PNG chart artifact.
    """
    profiles = compute_multi_hardware_latency(gflops)
    add_section_heading(doc, i18n.get("latency_title", "Annex C.2: Multi-Hardware Latency Profile"), level=2)
    headers = i18n.get(
        "latency_headers",
        ["Target Hardware", "FP32 (ms)", "FP16 (ms)", "INT8 (ms)", "Max FPS", "Real-Time"],
    )
    rows = [
        [p["hardware"], f"{p['fp32_ms']} ms", f"{p['fp16_ms']} ms", f"{p['int8_ms']} ms", f"{p['max_fps']} FPS", p["realtime"]]
        for p in profiles
    ]
    add_styled_table(doc, headers, rows)
    if report_dir:
        chart_p = render_latency_chart(profiles, os.path.join(report_dir, "latency_multi_hardware.png"))
        if chart_p:
            add_image_block(
                doc,
                chart_p,
                i18n.get("latency_caption", "Figure: Estimated inference latency across Edge and Datacenter targets."),
                i18n.get("latency_note", "Quantizing to FP16/INT8 halves latency and unlocks >30 FPS on Edge hardware."),
                width_inches=5.4,
            )
