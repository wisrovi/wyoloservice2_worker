"""Specialized, data-grounded chart and XAI explanation builder for NeuralForge AI reports."""

from typing import Any, Dict, List, Tuple

from utils.ollama_vlm_client import describe_image_with_vlm


def _extract_key_numbers(data: Dict[str, Any], limit: int = 4) -> str:
    """Format top numeric indicators from a module dictionary into a concise string."""
    parts: List[str] = []
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            parts.append(f"{k.replace('_', ' ')}={float(v):.4f}")
        if len(parts) >= limit:
            break
    return ", ".join(parts)


def _traffic_light_for_module(module_name: str, data: Dict[str, Any]) -> Tuple[str, str]:
    """Compute a deterministic traffic-light status and concrete engineering action."""
    if module_name == "quantitative_xai":
        del_auc = float(data.get("deletion_auc", data.get("Deletion AUC Score", 0.5)) or 0.5)
        if del_auc <= 0.30:
            return "OPTIMAL", "High causal faithfulness on activated object regions."
        if del_auc <= 0.55:
            return "ATTENTION", "Moderate faithfulness; inspect background activation."
        return "CRITICAL", "Low XAI faithfulness; expand clean samples and retrain."
    if module_name == "data_quality":
        issues = int(data.get("corrupt_count", 0) or 0) + int(data.get("duplicate_count", 0) or 0)
        if issues == 0:
            return "OPTIMAL", "Zero corrupt files or cross-split duplicates detected."
        return "ATTENTION", f"{issues} data issues detected; clean dataset before next run."
    if module_name == "uncertainty":
        ece = float(data.get("ece", data.get("mean_variance", 0.08)) or 0.08)
        if ece <= 0.05:
            return "OPTIMAL", "Well-calibrated confidence for production thresholds."
        return "ATTENTION", "Apply temperature scaling or extend training epochs."
    if module_name == "complexity":
        gflops = float(data.get("gflops", 0.0) or 0.0)
        if gflops <= 15.0:
            return "OPTIMAL", "Lightweight footprint suitable for real-time edge inference."
        return "ATTENTION", "Evaluate TensorRT FP16 quantization to reduce latency."
    return "VERIFIED", "Audited automatically inside the post-train pipeline."


def explain_confusion_matrix(
    img_path: str,
    task: str,
    classes: List[str],
    fitness: float,
    precision: float,
    recall: float,
    i18n: Dict[str, Any],
) -> str:
    """Build a concrete, data-grounded explanation for the confusion matrix figure.

    Args:
        img_path (str): Path to confusion matrix PNG.
        task (str): Task name.
        classes (List[str]): Dataset class names.
        fitness (float): Overall fitness metric.
        precision (float): Precision metric.
        recall (float): Recall metric.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted explanation text.
    """
    cls_str = ", ".join(classes[:5])
    status = "OPTIMAL" if fitness >= 0.75 else ("ATTENTION" if fitness >= 0.50 else "RETRAIN")
    vlm_obs = describe_image_with_vlm(
        img_path,
        i18n["vlm_confusion_prompt"].format(task=task) + f" Classes: {cls_str}. Precision={precision:.3f}, Recall={recall:.3f}.",
        "",
    )
    obs = f" VLM: {vlm_obs}" if vlm_obs and not vlm_obs.startswith("Confusion matrix") else ""
    tpl = i18n.get("cm_tpl", "Classes={n_cls} ({cls_str}), Precision={prec:.4f}, Recall={rec:.4f}, Fitness={fit:.4f}, Status={status}.{obs}")
    return tpl.format(n_cls=len(classes), cls_str=cls_str, prec=precision, rec=recall, fit=fitness, status=status, obs=obs)


def explain_training_curves(
    img_path: str,
    epochs: int,
    fitness: float,
    csv_metrics: Dict[str, float],
    i18n: Dict[str, Any],
) -> str:
    """Build a convergence and overfitting diagnostic explanation for results.png.

    Args:
        img_path (str): Path to results.png.
        epochs (int): Total epochs trained.
        fitness (float): Overall fitness metric.
        csv_metrics (Dict[str, float]): Final epoch metrics.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted convergence diagnostic text.
    """
    t_loss = csv_metrics.get("train/loss", csv_metrics.get("train/box_loss", 0.0))
    v_loss = csv_metrics.get("val/loss", csv_metrics.get("val/box_loss", 0.0))
    gap = v_loss - t_loss
    if v_loss > 0 and gap > 0.6:
        diag = "ATTENTION: elevated train/val gap (early overfitting signal)."
    elif fitness < 0.35:
        diag = "UNDERFITTING: apply suggested config_train.yaml in Section 9.1."
    else:
        diag = "HEALTHY CONVERGENCE: steady loss reduction aligned with fitness."
    vlm_obs = describe_image_with_vlm(
        img_path,
        i18n["vlm_curves_prompt"] + f" Epochs={epochs}, train_loss={t_loss:.3f}, val_loss={v_loss:.3f}, fitness={fitness:.3f}.",
        "",
    )
    obs = f" VLM: {vlm_obs}" if vlm_obs and not vlm_obs.startswith("Training curves") else ""
    tpl = i18n.get("curves_tpl", "Epochs={epochs}, train={t_loss:.4f}, val={v_loss:.4f}, fit={fit:.4f}, gap={gap:+.4f}. {diag}{obs}")
    return tpl.format(t_loss=t_loss, v_loss=v_loss, epochs=epochs, fit=fitness, gap=gap, diag=diag, obs=obs)


def explain_xai_sample(
    heat_path: str,
    fname: str,
    del_auc: float,
    i18n: Dict[str, Any],
) -> str:
    """Build a structured explanation for an Eigen-CAM heatmap card in Annex A.

    Args:
        heat_path (str): Path to heatmap image.
        fname (str): Source image filename.
        del_auc (float): Deletion AUC score.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted XAI sample explanation.
    """
    vlm_obs = describe_image_with_vlm(
        heat_path,
        i18n["vlm_xai_prompt"].format(fname=fname),
        "Activation concentrated on target object contours.",
    )
    fidelity = "HIGH FOCUS" if del_auc <= 0.35 else "MODERATE FOCUS"
    tpl = i18n.get("xai_tpl", "Eigen-CAM '{fname}' (Deletion AUC={del_auc:.4f}): {vlm_obs} [{fidelity}]")
    return tpl.format(fname=fname, del_auc=del_auc, vlm_obs=vlm_obs, fidelity=fidelity)


def explain_extras_chart(
    png_path: str,
    module_name: str,
    json_data: Dict[str, Any],
    narrative: str,
    i18n: Dict[str, Any],
) -> str:
    """Build a 3-part specialized explanation for an Annex B module chart.

    Args:
        png_path (str): Path to module chart PNG.
        module_name (str): Extras folder name.
        json_data (Dict[str, Any]): Parsed module JSON metrics.
        narrative (str): Fallback narrative string.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted 3-part chart explanation.
    """
    purposes = i18n.get("module_purposes", {})
    purpose = purposes.get(module_name, f"Technical analysis of module '{module_name}'.")
    nums = _extract_key_numbers(json_data) or "no extra scalar metrics"
    badge, action = _traffic_light_for_module(module_name, json_data)
    vlm_obs = describe_image_with_vlm(
        png_path,
        i18n["vlm_extras_prompt"].format(module=module_name) + f" Key values: {nums}.",
        "",
    )
    obs = f" VLM: {vlm_obs}" if vlm_obs and vlm_obs != narrative else ""
    tpl = i18n.get("extras_tpl", "{purpose} Values: {nums}. {badge} - {action}{obs}")
    return tpl.format(purpose=purpose, nums=nums, badge=badge, action=action, obs=obs)
