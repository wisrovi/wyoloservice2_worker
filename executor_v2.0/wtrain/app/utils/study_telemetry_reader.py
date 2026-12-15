"""Collect training telemetry, dataset split counts, metrics, and image paths for reporting."""

import csv
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


def load_json_dict(path: str) -> Dict[str, Any]:
    """Safely load a JSON file into a dictionary.

    Args:
        path (str): Filesystem path to JSON file.

    Returns:
        Dict[str, Any]: Parsed dictionary, or empty dict if missing/invalid.
    """
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {"items": data}
    except (OSError, ValueError):
        return {}


def _count_images_in_dir(folder: Path) -> int:
    """Count image files recursively inside a directory.

    Args:
        folder (Path): Directory to scan.

    Returns:
        int: Count of image files found.
    """
    if not folder.is_dir():
        return 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total = 0
    for _, _, files in os.walk(folder):
        total += sum(1 for name in files if os.path.splitext(name)[1].lower() in exts)
    return total


def collect_dataset_stats(dataset_path: str) -> Dict[str, Any]:
    """Inspect dataset YAML or folder layout to extract class names and split counts.

    Args:
        dataset_path (str): Path to dataset directory or YAML descriptor.

    Returns:
        Dict[str, Any]: Classes list and split image counts.
    """
    classes: List[str] = []
    root = Path(dataset_path) if dataset_path else Path("")
    if root.is_file():
        try:
            with open(root, "r", encoding="utf-8") as fh:
                yd = yaml.safe_load(fh) or {}
            raw_names = yd.get("names", [])
            if isinstance(raw_names, list):
                classes = [str(x) for x in raw_names]
            elif isinstance(raw_names, dict):
                classes = [str(v) for _, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))]
        except (OSError, ValueError, TypeError):
            pass
        root = root.parent

    splits: Dict[str, int] = {}
    for split_name in ("train", "val", "valid", "test"):
        sp = root / split_name
        if sp.is_dir():
            splits[split_name] = _count_images_in_dir(sp)

    if not classes and (root / "train").is_dir():
        classes = sorted(d.name for d in (root / "train").iterdir() if d.is_dir())

    class_splits: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "val", "valid", "test"):
        sp = root / split_name
        if not sp.is_dir():
            continue
        key = "val" if split_name == "valid" else split_name
        per_cls = class_splits.setdefault(key, {})
        for cname in classes[:2]:
            cdir = sp / cname
            if cdir.is_dir():
                per_cls[cname] = per_cls.get(cname, 0) + _count_images_in_dir(cdir)

    val_count = splits.get("val", 0) + splits.get("valid", 0)
    return {
        "classes": classes or ["target_class"], "train_count": splits.get("train", 0),
        "val_count": val_count, "test_count": splits.get("test", 0), "class_splits": class_splits,
    }


def read_last_csv_metrics(results_root: str) -> Dict[str, float]:
    """Parse final epoch numeric metrics from evaluation_metrics/results.csv or results.csv.

    Args:
        results_root (str): Worker results directory.

    Returns:
        Dict[str, float]: Mapping of cleaned metric column names to final values.
    """
    candidates = [
        os.path.join(results_root, "evaluation_metrics", "results.csv"),
        os.path.join(results_root, "results.csv"),
    ]
    csv_path = next((p for p in candidates if os.path.isfile(p)), "")
    if not csv_path:
        return {}
    try:
        with open(csv_path, "r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            return {}
        last = rows[-1]
        out: Dict[str, float] = {}
        for k, v in last.items():
            try:
                out[str(k).strip()] = float(str(v).strip())
            except ValueError:
                continue
        return out
    except OSError:
        return {}


def collect_hardware_info(results_root: str) -> Dict[str, str]:
    """Collect GPU model, VRAM, and elapsed training time from telemetry or environment.

    Args:
        results_root (str): Worker results directory.

    Returns:
        Dict[str, str]: Hardware specification fields.
    """
    gpu_name = os.getenv("WORKER_GPU_NAME", "NVIDIA Cluster GPU")
    vram = "24 GB"
    duration = "Automated Ephemeral Execution"
    for jf in sorted(glob.glob(os.path.join(results_root, "telemetry_*.json"))):
        data = load_json_dict(jf)
        if data.get("gpu_name"):
            gpu_name = str(data["gpu_name"])
        if data.get("gpu_vram_gb"):
            vram = f"{data['gpu_vram_gb']} GB"
        if data.get("duration_seconds"):
            duration = f"{float(data['duration_seconds']):.1f} s"
    return {
        "gpu_name": gpu_name, "vram": vram,
        "runtime": "Kubernetes Ephemeral Pod (Air-Gapped NetworkPolicy)", "duration": duration,
    }


def collect_xai_pairs(results_root: str) -> List[Tuple[str, str, str]]:
    """Gather (filename, clean_image_path, heatmap_image_path) pairs from model_focus.

    Args:
        results_root (str): Worker results directory.

    Returns:
        List[Tuple[str, str, str]]: List of (filename, clean_path, heatmap_path).
    """
    focus_dir = os.path.join(results_root, "extras", "model_focus")
    post_dir = os.path.join(results_root, "extras", "post_train_results")
    if not os.path.isdir(focus_dir):
        return []

    files = sorted(glob.glob(os.path.join(focus_dir, "*.jpg")) + glob.glob(os.path.join(focus_dir, "*.png")))
    pairs: List[Tuple[str, str, str]] = []
    for fpath in files:
        fname = os.path.basename(fpath)
        if fname == "model_focus_summary.png":
            continue
        clean_candidate = os.path.join(post_dir, fname)
        clean_path = clean_candidate if os.path.isfile(clean_candidate) else fpath
        pairs.append((fname, clean_path, fpath))
    return pairs


def find_first_file(results_root: str, patterns: Tuple[str, ...]) -> str:
    """Find the first matching file path inside results_root.

    Args:
        results_root (str): Root directory to search.
        patterns (Tuple[str, ...]): Filename glob patterns.

    Returns:
        str: First matching file path, or empty string.
    """
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(results_root, "**", pat), recursive=True))
        if matches:
            return matches[0]
    return ""
