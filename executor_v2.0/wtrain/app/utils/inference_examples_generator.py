"""Generate ready-to-run Python inference examples tailored to the trained best.pt model."""

from pathlib import Path
from typing import Any, List
import os
import yaml
from loguru import logger


def _extract_class_names(data_path: str) -> List[str]:
    """Extract dataset class names from a YAML config or classification directory.

    Args:
        data_path (str): Path to data.yaml or classification dataset root.

    Returns:
        List[str]: Ordered list of class names, or fallback generic names.
    """
    if not data_path:
        return ["class_0", "class_1"]

    path_obj = Path(data_path)
    if path_obj.is_file() and path_obj.suffix.lower() in (".yaml", ".yml"):
        try:
            with open(path_obj, "r", encoding="utf-8") as fh:
                parsed = yaml.safe_load(fh) or {}
            names = parsed.get("names")
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))]
            if isinstance(names, list) and names:
                return [str(item) for item in names]
        except Exception as exc:
            logger.debug(f"Could not parse class names from {data_path}: {exc}")

    if path_obj.is_dir():
        for split_name in ("train", "val", "test"):
            split_dir = path_obj / split_name
            if split_dir.is_dir():
                classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
                if classes:
                    return classes

    return ["class_0", "class_1"]


def _safe_pipeline_name(study_name: str) -> str:
    """Convert a study name into a PascalCase pipeline identifier."""
    tokens = [tok for tok in study_name.replace("-", "_").split("_") if tok]
    if not tokens:
        return "NeuralForgeInferencePipeline"
    return "".join(tok.capitalize() for tok in tokens) + "InferencePipeline"


def generate_inference_examples(results_root: str, user_config: Any = None) -> List[str]:
    """Generate 3 tailored Python inference scripts under extras/inference_examples/.

    Creates:
      - infer_wyolo.py (wyolo.inference.YOLOInference with quantization & microbatching)
      - infer_wpipe_microservice.py (wpipe.pipeline.Pipeline + WYoloInferenceStep)
      - infer_ultralytics.py (standard ultralytics.YOLO)

    Args:
        results_root (str): Worker results root directory.
        user_config (Any): Training UserConfig object (optional).

    Returns:
        List[str]: Paths of generated Python example files.
    """
    train_cfg = getattr(user_config, "train", None)
    sweeper_cfg = getattr(user_config, "sweeper", None)

    imgsz = int(getattr(train_cfg, "imgsz", 640) or 640)
    task = str(getattr(train_cfg, "task", None) or getattr(user_config, "style", None) or "detect").lower()
    data_path = str(getattr(train_cfg, "data", "") or "")
    study_name = str(getattr(sweeper_cfg, "study_name", None) or "neuralforge_model")

    class_names = _extract_class_names(data_path)
    classes_preview = ", ".join(class_names[:8]) + ("..." if len(class_names) > 8 else "")
    classes_filter = class_names[:2] if len(class_names) >= 2 else class_names
    classes_filter_repr = repr(classes_filter)
    pipeline_name = _safe_pipeline_name(study_name)

    out_dir = Path(results_root) / "extras" / "inference_examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    wyolo_code = f'''"""Inference example using wyolo.inference.YOLOInference for {study_name} ({task})."""

import cv2
import torch
from wyolo.inference import YOLOInference

# Trained classes: {classes_preview}
# Initialize unified predictor with integer quantization (quantization=16 -> FP16 & batch=16)
# Also enables optional dynamic micro-batching and CPU/GPU latency profiling
predictor = YOLOInference(
    model_path="best.pt",
    conf=0.25,
    imgsz={imgsz},
    quantization=16,          # Integer quantization: 8 (INT8), 16 (FP16), 32 (FP32). Batch defaults to same int!
    profiling=True,           # Latency breakdown profiler with CPU bottleneck warning
    enable_microbatching=True # Micro-batching window (groups concurrent Kafka requests into GPU batches)
)

# 1. Prediction from Filepath
results = predictor.predict("test_image.jpg")
print(results)

# 2. Prediction from OpenCV / NumPy Array
img_bgr = cv2.imread("test_image.jpg")
if img_bgr is not None:
    results = predictor.predict(img_bgr)
    print(results)
'''

    wpipe_code = f'''"""Microservice inference pipeline example using wpipe + wyolo for {study_name} ({task})."""

from wpipe.pipeline import Pipeline
from wyolo.wpipe import WYoloInferenceStep

# Trained classes: {classes_preview}
pipeline = Pipeline("{pipeline_name}")
pipeline.set_steps([
    WYoloInferenceStep(
        model_path="best.pt",
        conf=0.35,
        imgsz={imgsz},
        quantization=16,
        classes_filter={classes_filter_repr},
        input_key="image",
        output_key="model_results",
        profiling=True,
    )
])

# Context can contain raw bytes, NumPy array, or Claim-Check token string!
result_ctx = pipeline.run({{"image": "wkafka:claim:abc-123-uuid"}})
print(result_ctx["model_results"])
'''

    if task == "classify":
        ultralytics_code = f'''"""Standard Ultralytics YOLO classification example for {study_name}."""

from ultralytics import YOLO

# Trained classes: {classes_preview}
model = YOLO("best.pt")
result = model("test_image.jpg", imgsz={imgsz})[0]
if result.probs is not None:
    top1_idx = int(result.probs.top1)
    print(result.names[top1_idx], float(result.probs.top1conf))
'''
    else:
        seg_hint = "\n# Segmentation masks (polygons): result.masks.xy if result.masks is not None else []\n" if task == "segment" else ""
        ultralytics_code = f'''"""Standard Ultralytics YOLO {task} example for {study_name}."""

from ultralytics import YOLO

# Trained classes: {classes_preview}
model = YOLO("best.pt")
result = model("test_image.jpg", imgsz={imgsz})[0]
if result.boxes is not None:
    for cls, score in zip(result.boxes.cls, result.boxes.conf):
        print(result.names[int(cls)], float(score)){seg_hint}
'''

    files = {
        "infer_wyolo.py": wyolo_code,
        "infer_wpipe_microservice.py": wpipe_code,
        "infer_ultralytics.py": ultralytics_code,
    }

    written: List[str] = []
    for fname, content in files.items():
        fpath = out_dir / fname
        fpath.write_text(content, encoding="utf-8")
        written.append(str(fpath))

    logger.info(f"Generated {len(written)} tailored inference examples in {out_dir}")
    return written
