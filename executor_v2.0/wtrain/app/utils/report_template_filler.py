"""Template-driven Word (.docx) filler preserving official NeuralForge AI layout."""

from datetime import datetime
import os
from typing import Any, Dict, List, Tuple
from docx import Document
from docx.shared import Pt, RGBColor

from utils.chart_explainer import explain_confusion_matrix, explain_training_curves, explain_xai_sample
from utils.report_results_annotator import annotate_results_png, compose_side_by_side_cm
from utils.ollama_vlm_client import summarize_study_with_llm
from utils.report_docx_helpers import add_section_heading, add_styled_table, sanitize_and_enable_toc, set_cell_image, set_cell_text, set_paragraph_text
from utils.report_polish import fill_batch_visual_tables, replace_template_placeholders
from utils.report_sections_extra import OFFICIAL_WEB_URL, inject_executive_layers, insert_shaded_code_before
from utils.study_telemetry_reader import find_first_file, load_json_dict


def _fill_tables(
    doc: Document,
    results_root: str,
    meta: Dict[str, Any],
    ds_stats: Dict[str, Any],
    hw_info: Dict[str, str],
    csv_metrics: Dict[str, float],
    xai_pairs: List[Tuple[str, str, str]],
    i18n: Dict[str, str],
) -> List[Dict[str, str]]:
    """Populate the 16 structured tables of the official Word template."""
    if len(doc.tables) < 16:
        return []
    study, task, model = str(meta["study_name"]), str(meta["task_style"]), str(meta["model_name"])
    fitness = float(meta["fitness"])
    today_str = datetime.utcnow().strftime("%d/%m/%Y")
    classes = ds_stats.get("classes", ["target"])
    replace_template_placeholders(doc, classes)

    t0 = doc.tables[0]
    for row_i, val in [(1, study), (2, f"{model} / {meta['run_id'][:10] or 'local'}"), (3, task),
                       (5, today_str), (6, today_str), (7, str(meta["dataset_path"])), (8, f"Air-Gapped | {OFFICIAL_WEB_URL}")]:
        set_cell_text(t0, row_i, 1, val)

    fill_batch_visual_tables(doc, results_root, meta, ds_stats, i18n, find_first_file)
    set_cell_image(doc.tables[7], 0, 0, find_first_file(results_root, ("complexity_summary.png",)), 4.6)

    t5 = doc.tables[5]
    c1_name, c2_name = classes[0], (classes[1] if len(classes) > 1 else classes[0])
    set_cell_text(t5, 0, 2, i18n["t5_img_prefix"].format(cls=c1_name))
    set_cell_text(t5, 0, 3, i18n["t5_img_prefix"].format(cls=c2_name))
    tot = max(1, ds_stats["train_count"] + ds_stats["val_count"] + ds_stats["test_count"])
    cs = ds_stats.get("class_splits", {})
    c1_tot, c2_tot = 0, 0
    for r_i, sp_k, cnt in [(1, "train", ds_stats["train_count"]), (2, "val", ds_stats["val_count"]), (3, "test", ds_stats["test_count"]), (4, "inf", len(xai_pairs))]:
        v1, v2 = cs.get(sp_k, {}).get(c1_name), cs.get(sp_k, {}).get(c2_name)
        c1_tot, c2_tot = c1_tot + (v1 or 0), c2_tot + (v2 or 0)
        set_cell_text(t5, r_i, 1, f"{cnt * 100 / tot:.1f}%" if r_i < 4 else "-")
        set_cell_text(t5, r_i, 2, str(v1) if v1 is not None else "-")
        set_cell_text(t5, r_i, 3, str(v2) if v2 is not None else "-")
        set_cell_text(t5, r_i, 4, str(cnt))
    set_cell_text(t5, 5, 2, str(c1_tot) if c1_tot else "-")
    set_cell_text(t5, 5, 3, str(c2_tot) if c2_tot else "-")
    set_cell_text(t5, 5, 4, str(tot))

    t8 = doc.tables[8]
    for r_i, val in [(1, hw_info["gpu_name"]), (2, hw_info["vram"]), (3, hw_info["runtime"]), (4, hw_info["duration"])]:
        set_cell_text(t8, r_i, 1, val)

    t9 = doc.tables[9]
    for c_i, val in enumerate([meta["batch"], len(classes), meta["epochs"], meta["imgsz"], meta["optimizer"], meta["lr0"], "0.25"]):
        set_cell_text(t9, 1, c_i, str(val))

    prec = csv_metrics.get("metrics/precision(B)", csv_metrics.get("metrics/accuracy_top1", fitness))
    rec = csv_metrics.get("metrics/recall(B)", fitness)
    m50 = csv_metrics.get("metrics/mAP50(B)", fitness)
    m95 = csv_metrics.get("metrics/mAP50-95(B)", fitness)

    cm_norm = find_first_file(results_root, ("confusion_matrix_normalized.png",))
    cm_img = compose_side_by_side_cm(cm_norm, find_first_file(results_root, ("confusion_matrix.png",)), os.path.join(results_root, "extras", "report", "confusion_matrix_dual.png"))
    set_cell_image(doc.tables[10], 0, 0, cm_img, 5.6)
    set_paragraph_text(doc, 60, explain_confusion_matrix(cm_img, task, classes, fitness, prec, rec, i18n))

    t11 = doc.tables[11]
    for idx_c, cname in enumerate(classes[:2]):
        for c_i, val in enumerate([cname, str(ds_stats["test_count"] or "-"), f"{prec:.4f}", f"{rec:.4f}", f"{fitness:.4f}", f"{m50:.4f}"]):
            set_cell_text(t11, idx_c + 1, c_i, val)
    for c_i, val in enumerate([f"{fitness * 100:.2f}%", f"{prec:.4f}", f"{rec:.4f}", f"{fitness:.4f}", f"{m50:.4f}", f"{m95:.4f}"]):
        set_cell_text(doc.tables[12], 1, c_i, val)

    res_img = find_first_file(results_root, ("results.png",))
    res_csv = find_first_file(results_root, ("results.csv",))
    res_img = annotate_results_png(res_img, res_csv, os.path.join(results_root, "extras", "report", "results_annotated.png"))
    set_cell_image(doc.tables[13], 0, 0, res_img, 5.2)
    set_paragraph_text(doc, 69, explain_training_curves(res_img, int(meta["epochs"]), fitness, csv_metrics, i18n))

    t15 = doc.tables[15]
    xai_entries: List[Dict[str, str]] = []
    qxai = load_json_dict(os.path.join(results_root, "extras", "quantitative_xai", "xai_validation_results.json"))
    del_auc = float(qxai.get("deletion_auc", qxai.get("Deletion AUC Score", 0.5)) or 0.5)
    for idx, (fname, clean_p, heat_p) in enumerate(xai_pairs[:2]):
        set_cell_text(t15, idx + 1, 0, classes[0])
        set_cell_image(t15, idx + 1, 1, clean_p, 1.7)
        set_cell_image(t15, idx + 1, 2, heat_p, 1.7)
        xai_exp = explain_xai_sample(heat_p, fname, del_auc, i18n)
        set_cell_text(t15, idx + 1, 3, xai_exp)
        xai_entries.append({"title": fname, "explanation": xai_exp})
    return xai_entries


def fill_official_template(
    template_path: str,
    results_root: str,
    meta: Dict[str, Any],
    ds_stats: Dict[str, Any],
    hw_info: Dict[str, str],
    csv_metrics: Dict[str, float],
    xai_pairs: List[Tuple[str, str, str]],
    hp_rows: List[Dict[str, str]],
    suggested_yaml_text: str,
    i18n: Dict[str, str],
) -> Tuple[Document, str, List[Dict[str, str]]]:
    """Populate the official NeuralForge AI Word template with real study data and VLM insights.

    Args:
        template_path (str): Path to report_template.docx.
        results_root (str): Worker results directory.
        meta (Dict[str, Any]): Study metadata mapping.
        ds_stats (Dict[str, Any]): Dataset classes and split counts.
        hw_info (Dict[str, str]): Hardware specification fields.
        csv_metrics (Dict[str, float]): Final epoch metrics from results.csv.
        xai_pairs (List[Tuple[str, str, str]]): List of (fname, clean_path, heatmap_path).
        hp_rows (List[Dict[str, str]]): Suggested hyperparameter recommendation rows.
        suggested_yaml_text (str): Full YAML content of suggested config_train.yaml.
        i18n (Dict[str, str]): Localized template prompts and labels.

    Returns:
        Tuple[Document, str, List[Dict[str, str]]]: Populated Document, conclusion text, and XAI entries.
    """
    doc = Document(template_path) if os.path.isfile(template_path) else Document()
    sanitize_and_enable_toc(doc)
    study, task, model = str(meta["study_name"]), str(meta["task_style"]), str(meta["model_name"])
    fitness = float(meta["fitness"])
    today_str = datetime.utcnow().strftime("%d/%m/%Y")
    classes = ds_stats.get("classes", ["target"])
    replace_template_placeholders(doc, classes)
    dq = load_json_dict(os.path.join(results_root, "extras", "data_quality", "quality_report.json"))
    dq_txt = f"corrupt={dq.get('corrupt_count', 0)}, small={dq.get('small_count', 0)}, duplicates={dq.get('duplicate_count', 0)}"
    mlflow_url = f"{os.getenv('MLFLOW_TRACKING_URI', 'http://192.168.10.252:23435')} (#run={meta['run_id'] or 'N/A'})"
    verdict = "APROBADO PARA PRODUCCION" if fitness >= 0.70 else "REQUIERE REENTRENAMIENTO (ver seccion 9.1)"

    p_map = {
        7: f"{study} ({model})", 8: f"Task: {task.upper()} | Fitness: {fitness:.4f} | Date: {today_str}",
        17: i18n["problem_tpl"].format(task=task, model=model, study=study), 18: i18n["target_tpl"],
        19: i18n["objective_tpl"].format(fitness=fitness), 21: f"Dataset: '{meta['dataset_path']}'.",
        22: i18n["p22_labeling"], 23: f"MLflow Run: {meta['run_id'] or 'N/A'}",
        26: f"Class 1: {classes[0]}", 27: f"Primary class '{classes[0]}' evaluated in '{study}'.",
        29: f"Class 2: {classes[1] if len(classes) > 1 else classes[0]}",
        30: f"Secondary class '{classes[1] if len(classes) > 1 else classes[0]}' (total classes: {len(classes)}).",
        33: f"Pre-train audit: {dq_txt}.", 34: f"imgsz={meta['imgsz']}, mosaic={meta['mosaic']}, batch={meta['batch']}.",
        36: i18n["p36_aug"].format(mosaic=meta["mosaic"]), 37: i18n["p37_code"],
        40: f"Train={ds_stats['train_count']}, Val={ds_stats['val_count']}, Test={ds_stats['test_count']}.",
        45: f"Model: {model} ({task}).", 46: i18n["p46_pretrain"], 47: i18n["p47_arch"],
        53: i18n["p53_cfg"], 54: i18n["justify_text"], 55: i18n["p55_hist"].format(study=study),
        57: i18n["p57_eval"], 67: i18n["p67_url"].format(mlflow_url=mlflow_url),
        73: i18n["p73_perf"].format(gpu=hw_info["gpu_name"], vram=hw_info["vram"], duration=hw_info["duration"]),
        74: i18n["p74_verdict"].format(verdict=verdict),
        81: i18n["p81_arch"], 82: i18n["p82_deploy"], 84: i18n["p84_bib1"], 85: i18n["p85_bib2"],
    }
    for idx, text in p_map.items():
        set_paragraph_text(doc, idx, text)

    xai_entries = _fill_tables(doc, results_root, meta, ds_stats, hw_info, csv_metrics, xai_pairs, i18n)
    fallback_conc = i18n["fallback_conc"].format(study=study, model=model, task=task, fitness=fitness, dq=dq_txt, verdict=verdict)
    conclusion = summarize_study_with_llm(
        i18n["llm_conclusion_prompt"].format(model=model, task=task, study=study, fitness=fitness, dq=dq_txt),
        fallback_conc,
    )
    set_paragraph_text(doc, 65, conclusion)
    set_paragraph_text(doc, 76, i18n["fallback_c1"].format(cls=classes[0], total=len(classes), fitness=fitness))
    set_paragraph_text(doc, 77, i18n["fallback_c2"].format(cls=classes[1] if len(classes) > 1 else classes[0], cnt=ds_stats["test_count"]))
    set_paragraph_text(doc, 78, conclusion)
    set_paragraph_text(doc, 80, summarize_study_with_llm(
        i18n["llm_future_prompt"].format(model=model, task=task, fitness=fitness), i18n["fallback_future"],
    ))
    hp_table = add_styled_table(
        doc, ["Parameter", "Current", "Suggested", "Rationale"],
        [[r["parameter"], r["current"], r["suggested"], r["rationale"]] for r in hp_rows],
    )
    if len(doc.paragraphs) > 83:
        bib_p = doc.paragraphs[83]
        h91 = bib_p.insert_paragraph_before(i18n["future_hp_heading"], style="Heading 2")
        for r in h91.runs:
            r.font.name, r.font.bold = "Calibri", True
        if hp_table is not None:
            bib_p._p.addprevious(hp_table._tbl)
        insert_shaded_code_before(doc, bib_p, suggested_yaml_text[:2500])
    else:
        add_section_heading(doc, i18n["future_hp_heading"], level=2)
        yr = doc.add_paragraph().add_run(suggested_yaml_text[:2500])
        yr.font.name, yr.font.size, yr.font.color.rgb = "Consolas", Pt(8.5), RGBColor(0x33, 0x41, 0x55)
    inject_executive_layers(doc, results_root, fitness, csv_metrics, verdict, i18n)
    return doc, conclusion, xai_entries
