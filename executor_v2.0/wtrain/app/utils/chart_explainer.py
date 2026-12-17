"""Specialized, data-grounded chart and XAI explanation builder for NeuralForge AI reports."""

from typing import Any, Dict, List, Tuple

from utils.ollama_vlm_client import describe_image_with_vlm, summarize_study_with_llm


def _extract_key_numbers(data: Dict[str, Any], limit: int = 4) -> str:
    """Format top numeric indicators from a module dictionary into a concise string."""
    parts: List[str] = []
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            parts.append(f"{k.replace('_', ' ')}={float(v):.4f}")
        if len(parts) >= limit:
            break
    return ", ".join(parts)


def _is_english_literal_description(text: str) -> bool:
    """Detect literal English captioning output from small VLMs so it is never leaked raw."""
    low = text.lower()
    en_markers = ("the image shows", "this image", "in the image", "there is a", "wearing", "holding a", "appears to")
    return any(m in low for m in en_markers)


def _clean_vlm_insight(raw_vlm: str, fallback_context: str, i18n: Dict[str, Any]) -> str:
    """Translate or discard literal English VLM descriptions using i18n rewrite prompts."""
    cleaned = (raw_vlm or "").strip()
    if not cleaned:
        return ""
    if _is_english_literal_description(cleaned):
        tpl = i18n.get("vlm_rewrite_prompt", "Summarize in 1 technical XAI sentence: {cleaned}. Context: {fallback_context}")
        translated = summarize_study_with_llm(tpl.format(cleaned=cleaned, fallback_context=fallback_context), "")
        if translated and not _is_english_literal_description(translated):
            return translated
        return ""
    return cleaned


def _traffic_light_for_module(module_name: str, data: Dict[str, Any], i18n: Dict[str, Any]) -> Tuple[str, str]:
    """Compute a deterministic traffic-light status and engineering action from i18n."""
    if module_name == "quantitative_xai":
        del_auc = float(data.get("deletion_auc", data.get("Deletion AUC Score", 0.5)) or 0.5)
        if del_auc <= 0.30:
            pair = i18n.get("tl_xai_opt", ["OPTIMAL", "high causal faithfulness."])
        elif del_auc <= 0.55:
            pair = i18n.get("tl_xai_att", ["ATTENTION", "moderate faithfulness."])
        else:
            pair = i18n.get("tl_xai_crit", ["CRITICAL", "low faithfulness; retrain."])
        return str(pair[0]), str(pair[1])
    if module_name == "data_quality":
        issues = int(data.get("corrupt_count", 0) or 0) + int(data.get("duplicate_count", 0) or 0)
        if issues == 0:
            pair = i18n.get("tl_dq_opt", ["OPTIMAL", "zero corrupt or duplicate files."])
            return str(pair[0]), str(pair[1])
        pair = i18n.get("tl_dq_att", ["ATTENTION", "{issues} data issues detected."])
        return str(pair[0]), str(pair[1]).format(issues=issues)
    if module_name == "uncertainty":
        ece = float(data.get("ece", data.get("mean_variance", 0.08)) or 0.08)
        key = "tl_unc_opt" if ece <= 0.05 else "tl_unc_att"
        pair = i18n.get(key, ["VERIFIED", "calibrated confidence."])
        return str(pair[0]), str(pair[1])
    if module_name == "complexity":
        gflops = float(data.get("gflops", data.get("GFLOPs", 0.0)) or 0.0)
        key = "tl_cmp_opt" if gflops <= 15.0 else "tl_cmp_att"
        pair = i18n.get(key, ["VERIFIED", "edge compute profiled."])
        return str(pair[0]), str(pair[1])
    pair = i18n.get("tl_default", ["VERIFIED", "audited automatically."])
    return str(pair[0]), str(pair[1])


def explain_confusion_matrix(
    img_path: str,
    task: str,
    classes: List[str],
    fitness: float,
    precision: float,
    recall: float,
    i18n: Dict[str, Any],
) -> str:
    """Build a deep expert analysis for the confusion matrix figure without textbook definitions.

    Args:
        img_path (str): Path to confusion matrix PNG.
        task (str): Task name.
        classes (List[str]): Dataset class names.
        fitness (float): Overall fitness metric.
        precision (float): Precision metric.
        recall (float): Recall metric.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted expert analysis text.
    """
    cls_str = ", ".join(classes[:5])
    tpl_key = "cm_expert_high" if fitness >= 0.75 else "cm_expert_low"
    base_txt = i18n.get(tpl_key, "Accuracy={pct:.1f}% across {n_cls} classes ({cls_str}); Precision={prec:.4f}, Recall={rec:.4f}.").format(
        pct=fitness * 100.0, n_cls=len(classes), cls_str=cls_str, prec=precision, rec=recall
    )
    ctx = f" [Context: classes={cls_str}, fitness={fitness:.4f}, precision={precision:.4f}, recall={recall:.4f}.]"
    vlm_raw = describe_image_with_vlm(
        img_path,
        i18n.get("vlm_confusion_prompt", "Analyze confusion matrix.").format(task=task, classes=cls_str) + ctx,
        "",
    )
    obs = _clean_vlm_insight(vlm_raw, base_txt, i18n)
    return f"{base_txt} {obs}".strip() if obs else base_txt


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
    tpl_key = "curves_expert_gap" if (v_loss > 0 and gap > 0.55) else ("curves_expert_under" if fitness < 0.45 else "curves_expert_healthy")
    base_txt = i18n.get(tpl_key, "Epochs={epochs}, train={t_loss:.4f}, val={v_loss:.4f}, gap={gap:+.4f}, fit={fit:.4f}.").format(
        t_loss=t_loss, v_loss=v_loss, epochs=epochs, fit=fitness, gap=gap
    )
    ctx = f" [Context: epochs={epochs}, train_loss={t_loss:.4f}, val_loss={v_loss:.4f}, gap={gap:+.4f}, fitness={fitness:.4f}.]"
    vlm_raw = describe_image_with_vlm(img_path, i18n.get("vlm_curves_prompt", "Analyze training curves.") + ctx, "")
    obs = _clean_vlm_insight(vlm_raw, base_txt, i18n)
    return f"{base_txt} {obs}".strip() if obs else base_txt


def explain_xai_sample(
    heat_path: str,
    fname: str,
    del_auc: float,
    i18n: Dict[str, Any],
) -> str:
    """Build a conclusive XAI spatial attention analysis for an Eigen-CAM heatmap card.

    Args:
        heat_path (str): Path to heatmap image.
        fname (str): Source image filename.
        del_auc (float): Deletion AUC score.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted XAI sample explanation.
    """
    tpl_key = "xai_expert_high" if del_auc <= 0.35 else "xai_expert_mod"
    base_txt = i18n.get(tpl_key, "Eigen-CAM '{fname}' (Deletion AUC={del_auc:.4f}).").format(fname=fname, del_auc=del_auc)
    ctx = f" [Context: sample={fname}, deletion_auc={del_auc:.4f}.]"
    vlm_raw = describe_image_with_vlm(heat_path, i18n.get("vlm_xai_prompt", "Analyze Eigen-CAM focus.").format(fname=fname) + ctx, "")
    obs = _clean_vlm_insight(vlm_raw, base_txt, i18n)
    return f"{base_txt} {obs}".strip() if obs else base_txt


def explain_extras_chart(
    png_path: str,
    module_name: str,
    json_data: Dict[str, Any],
    narrative: str,
    i18n: Dict[str, Any],
) -> str:
    """Build a conclusive expert diagnosis for an Annex B module chart.

    Args:
        png_path (str): Path to module chart PNG.
        module_name (str): Extras folder name.
        json_data (Dict[str, Any]): Parsed module JSON metrics.
        narrative (str): Fallback narrative string.
        i18n (Dict[str, Any]): Localized string templates.

    Returns:
        str: Formatted expert chart analysis.
    """
    purposes = i18n.get("module_purposes", {})
    purpose = purposes.get(module_name, f"Module '{module_name}'")
    nums = _extract_key_numbers(json_data) or "N/A"
    badge_es, action_es = _traffic_light_for_module(module_name, json_data, i18n)
    base_txt = i18n.get("extras_expert_tpl", "{purpose} ({nums}) -> {badge_es}: {action_es}").format(
        purpose=purpose, nums=nums, badge_es=badge_es, action_es=action_es
    )
    ctx = f" [Context: module={module_name}, {nums}, status={badge_es}.]"
    vlm_raw = describe_image_with_vlm(png_path, i18n.get("vlm_extras_prompt", "Analyze module chart.").format(module=module_name) + ctx, "")
    obs = _clean_vlm_insight(vlm_raw, base_txt, i18n)
    return f"{base_txt} {obs}".strip() if obs else base_txt
