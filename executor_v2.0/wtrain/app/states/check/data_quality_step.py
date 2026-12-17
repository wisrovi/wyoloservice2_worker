"""Non-destructive pre-train dataset quality audit WPipe step."""

import json
import os
from pathlib import Path
from typing import Any, Dict
from loguru import logger
from wpipe import step, to_obj

from dto.training_context import DatasetUserInput
from utils.data_quality_analyzer import DataQualityAnalyzer
from utils.extras_charts import render_metrics_bar_chart


@step(name="audit_data_quality", version="v1.0", tags=["check_dataset", "data_quality"])
@to_obj(DatasetUserInput)
def audit_data_quality(input_data: DatasetUserInput) -> Dict[str, Any]:
    """Run non-destructive image quality and duplicate audit before training.

    Args:
        input_data (DatasetUserInput): Pipeline context with user_config.

    Returns:
        Dict[str, Any]: Dictionary containing data_quality_summary metrics.
    """
    dataset_path = str(input_data.user_config.train.data)
    if "/datasets/" in dataset_path:
        dataset_path = os.path.join("/wyolo/control_server/datasets/", dataset_path.split("/datasets/")[-1])

    task_style = str(input_data.user_config.type or "detect").lower()
    dataset_type = "classification" if "classif" in task_style else "detection"

    out_dir = Path("/wyolo/worker/train_service_results/extras/data_quality")
    out_dir.mkdir(parents=True, exist_ok=True)

    analyzer = DataQualityAnalyzer()
    root = Path(dataset_path)
    if not root.is_dir():
        summary = {"corrupt_count": 0, "small_count": 0, "duplicate_count": 0, "status": "skipped"}
        return {"data_quality_summary": summary}

    corrupt, small = analyzer.validate_image_quality(root, dataset_type)
    duplicates = analyzer.detect_duplicates_and_overlaps(root, dataset_type)

    summary = {
        "dataset_path": dataset_path,
        "dataset_type": dataset_type,
        "corrupt_count": len(corrupt),
        "small_count": len(small),
        "duplicate_count": len(duplicates),
        "corrupt_samples": corrupt[:20],
        "small_samples": small[:20],
        "duplicate_samples": duplicates[:20],
    }

    report_path = out_dir / "quality_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    chart_metrics = [
        ("Corrupt Images", float(len(corrupt))),
        ("Small Images (<64px)", float(len(small))),
        ("Duplicate Images", float(len(duplicates))),
    ]
    render_metrics_bar_chart(
        "NeuralForge AI - Pre-Train Data Quality Audit",
        chart_metrics,
        str(out_dir / "quality_summary.png"),
    )
    logger.info(
        f"Data quality audit complete: corrupt={len(corrupt)}, "
        f"small={len(small)}, duplicates={len(duplicates)}"
    )
    return {"data_quality_summary": summary}
