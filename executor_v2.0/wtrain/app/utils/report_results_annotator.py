"""Annotate Ultralytics results.png with Best Epoch and divergence audit banner."""

import csv
import os
from typing import List
from PIL import Image, ImageDraw


def annotate_results_png(results_png_path: str, results_csv_path: str, output_path: str) -> str:
    """Add a top diagnostic banner with Best Epoch and train/val divergence onto results.png.

    Args:
        results_png_path (str): Path to original Ultralytics results.png.
        results_csv_path (str): Path to results.csv.
        output_path (str): Destination PNG path.

    Returns:
        str: Output PNG path if created, else original results_png_path.
    """
    if not results_png_path or not os.path.isfile(results_png_path):
        return results_png_path
    if not results_csv_path or not os.path.isfile(results_csv_path):
        return results_png_path

    rows: List[tuple] = []
    with open(results_csv_path, "r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh), start=1):
            clean = {str(k).strip(): str(v).strip() for k, v in row.items() if k}
            t_raw = clean.get("train/loss") or clean.get("train/box_loss")
            v_raw = clean.get("val/loss") or clean.get("val/box_loss")
            if t_raw and v_raw:
                try:
                    rows.append((int(float(clean.get("epoch", idx))), float(t_raw), float(v_raw)))
                except ValueError:
                    continue
    if not rows:
        return results_png_path
    best_ep, _bt, best_v = min(rows, key=lambda r: r[2])
    last_ep, last_t, last_v = rows[-1]
    gap = last_v - last_t
    tag = "DIVERGENT" if gap > 0.35 else "CONVERGENT"
    banner = f"NeuralForge Audit | Best Epoch: {best_ep} (Val={best_v:.4f}) | Ep.{last_ep} Gap={gap:+.4f} | {tag}"

    src = Image.open(results_png_path).convert("RGB")
    canvas = Image.new("RGB", (src.width, src.height + 34), (15, 23, 42))
    canvas.paste(src, (0, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), banner, fill=(248, 250, 252))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)
    return output_path


def compose_side_by_side_cm(cm_norm_path: str, cm_abs_path: str, output_path: str) -> str:
    """Combine normalized and absolute confusion matrices side-by-side in 2 columns.

    Args:
        cm_norm_path (str): Path to confusion_matrix_normalized.png.
        cm_abs_path (str): Path to confusion_matrix.png.
        output_path (str): Destination composite PNG path.

    Returns:
        str: Composite PNG path if both exist, else whichever image exists.
    """
    has_norm = bool(cm_norm_path and os.path.isfile(cm_norm_path))
    has_abs = bool(cm_abs_path and os.path.isfile(cm_abs_path))
    if not (has_norm and has_abs):
        return cm_norm_path if has_norm else (cm_abs_path if has_abs else "")

    img_l = Image.open(cm_norm_path).convert("RGB")
    img_r = Image.open(cm_abs_path).convert("RGB")
    target_h = max(img_l.height, img_r.height)
    img_l = img_l.resize((int(img_l.width * target_h / img_l.height), target_h))
    img_r = img_r.resize((int(img_r.width * target_h / img_r.height), target_h))

    gap, hdr_h = 20, 32
    canvas = Image.new("RGB", (img_l.width + img_r.width + gap, target_h + hdr_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, hdr_h], fill=(15, 23, 42))
    draw.text((16, 9), "Normalized Confusion Matrix (%)", fill=(248, 250, 252))
    draw.text((img_l.width + gap + 16, 9), "Absolute Confusion Matrix (Counts)", fill=(248, 250, 252))
    canvas.paste(img_l, (0, hdr_h))
    canvas.paste(img_r, (img_l.width + gap, hdr_h))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)
    return output_path
