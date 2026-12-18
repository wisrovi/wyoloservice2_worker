"""WPipe post-train step to render extras charts, build reports, and upload artifacts to MLflow."""

import os
from typing import Any, Dict
from loguru import logger
from wpipe import step, to_obj

from dto.training_context import UserInput
from utils.confidence_histogram_enricher import enrich_val_confidences
from utils.confusion_matrix_enricher import enrich_confusion_matrix
from utils.failure_thumbnails_enricher import enrich_failure_samples
from utils.extras_charts import generate_extras_charts
from utils.inference_examples_generator import generate_inference_examples
from utils.model_complexity_enricher import enrich_complexity_profile
from utils.xai_fidelity_enricher import enrich_xai_fidelity
from utils.wyolo_patches import log_directory_to_mlflow_run, resolve_last_mlflow_run_id


@step(name="finalize_extras_and_report", version="v1.0", tags=["publish", "report"])
@to_obj(UserInput)
def finalize_extras_and_report(input_data: UserInput) -> Dict[str, Any]:
    """Generate extras PNG charts, technical reports, and upload to MLflow run.

    Args:
        input_data (UserInput): Execution context with user_config.

    Returns:
        Dict[str, Any]: Summary of generated charts and MLflow upload status.
    """
    results_root = "/wyolo/worker/train_service_results"
    extras_root = os.path.join(results_root, "extras")
    config_dir = os.path.join(results_root, "config")

    enrich_complexity_profile(results_root)
    enrich_xai_fidelity(results_root)
    enrich_confusion_matrix(results_root)
    enrich_val_confidences(results_root)
    enrich_failure_samples(results_root)
    generated_charts = generate_extras_charts(extras_root)
    logger.info(f"Generated/verified {len(generated_charts)} extras PNG charts.")

    study_name = str(input_data.user_config.sweeper.study_name or "")
    report_outputs: Dict[str, Any] = {}
    try:
        from utils.report_generator import generate_neuralforge_reports

        report_outputs = generate_neuralforge_reports(
            results_root=results_root,
            user_config=input_data.user_config,
        )
    except ImportError:
        logger.info("Report generator module not yet enabled; skipping report step.")
    except Exception as exc:
        logger.warning(f"Report generation encountered a non-fatal error: {exc}")

    inference_examples: list = []
    try:
        inference_examples = generate_inference_examples(
            results_root=results_root,
            user_config=input_data.user_config,
        )
    except Exception as exc:
        logger.warning(f"Inference examples generation encountered a non-fatal error: {exc}")

    run_id = resolve_last_mlflow_run_id(study_name=study_name)
    if run_id:
        if os.path.isdir(config_dir):
            log_directory_to_mlflow_run(run_id, config_dir, artifact_path="config")
        if os.path.isdir(extras_root):
            log_directory_to_mlflow_run(run_id, extras_root, artifact_path="extras")
        logger.info(f"Synchronized config and extras artifacts to MLflow run {run_id}.")
    else:
        logger.warning("Could not resolve MLflow run_id for extras/config artifact sync.")

    return {
        "extras_charts_count": len(generated_charts),
        "report_outputs": report_outputs,
        "mlflow_sync_run_id": run_id or "",
    }
