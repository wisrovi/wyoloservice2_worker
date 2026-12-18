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

    raw_task = str(
        getattr(input_data.user_config.train, "task", "")
        or getattr(input_data.user_config, "style", "")
        or input_data.user_config.type
        or "detect"
    ).lower()
    task_style = "detect" if raw_task == "yolo" else raw_task
    dataset_type = "classification" if "classif" in task_style else "detection"

    out_dir = Path("/wyolo/worker/train_service_results/extras/data_quality")
    out_dir.mkdir(parents=True, exist_ok=True)

    analyzer = DataQualityAnalyzer()
    root = Path(dataset_path)
    scan_root = root.parent if root.is_file() else root
    if not scan_root.is_dir():
        summary = {"corrupt_count": 0, "small_count": 0, "duplicate_count": 0, "status": "skipped"}
        return {"data_quality_summary": summary}

    corrupt, small = analyzer.validate_image_quality(scan_root, dataset_type)
    duplicates = analyzer.detect_duplicates_and_overlaps(scan_root, dataset_type)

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

    eda_outputs: Dict[str, Any] = {}
    if os.getenv("ENABLE_CORPORATE_EDA", "true").lower() in {"1", "true", "yes"}:
        try:
            from wyolo_data_prep.eda import EdaConfig, run_corporate_eda
            from wyolo_data_prep.notifier import SlackNotifier

            templates_dir = Path(__file__).resolve().parents[2] / "templates"
            bg_img = templates_dir / "paginas_intermedias_word.jpeg"
            cov_img = templates_dir / "cover_bg.jpeg"
            tpl_docx = templates_dir / "report_template.docx"
            eda_cfg = EdaConfig(
                dataset_path=dataset_path,
                task_type="classify" if dataset_type == "classification" else task_style,
                report_dir="/wyolo/worker/train_service_results/extras/report",
                bg_image_path=str(bg_img) if bg_img.is_file() else None,
                cover_image_path=str(cov_img) if cov_img.is_file() else None,
                template_docx_path=str(tpl_docx) if tpl_docx.is_file() else None,
            )
            eda_outputs = run_corporate_eda(eda_cfg)
            logger.info(f"Corporate EDA generated in extras/report/: {eda_outputs}")

            slack_url = os.getenv("SLACK_WEBHOOK_URL", "").strip()
            if slack_url:
                SlackNotifier(slack_url).send_alert(
                    f"EDA Corporativo: {Path(dataset_path).name}",
                    f"Dictamen={eda_outputs.get('verdict')} | Corruptas={len(corrupt)} | Duplicados={len(duplicates)}",
                    level="warning" if eda_outputs.get("tone") == "CRITICAL" else "info",
                )
        except ImportError:
            logger.info("wyoloservice-data-prep EDA module not installed; skipping corporate EDA.")
        except Exception as exc:
            logger.warning(f"Corporate EDA generation encountered a non-fatal error: {exc}")

    if os.getenv("STRICT_EDA_GATE", "false").lower() in {"1", "true", "yes"} and eda_outputs.get("tone") == "CRITICAL":
        logger.error("STRICT_EDA_GATE triggered: aborting training before GPU execution.")
        return {"data_quality_summary": summary, "corporate_eda": eda_outputs, "dataset_status": 0}

    return {"data_quality_summary": summary, "corporate_eda": eda_outputs}
