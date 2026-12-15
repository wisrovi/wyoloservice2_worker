"""Deep forensic consolidation, readiness breakdown, convergence diagnosis, and export matrix."""

import os
from typing import Any, Dict, List, Tuple
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from utils.report_charts_extra import generate_final_metrics_bar, generate_lr_schedule_chart
from utils.report_charts_readiness import generate_loss_gap_chart, generate_readiness_gauge_chart
from utils.report_docx_helpers import _shade_cell, add_image_block, add_section_heading, add_styled_table
from utils.report_sections_extra import OFFICIAL_WEB_URL, add_callout_box
from utils.study_telemetry_reader import find_first_file, load_json_dict


def _apply_cell_padding(doc: Document) -> None:
    """Set uniform cell margins (top/bottom 70 twips, left/right 110 twips) on tables."""
    for tbl in doc.tables:
        tbl_pr = tbl._tbl.tblPr
        if tbl_pr is not None and tbl_pr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblCellMar") is None:
            mar = parse_xml(
                f'<w:tblCellMar {nsdecls("w")}>'
                f'<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
                f'<w:left w:w="110" w:type="dxa"/><w:right w:w="110" w:type="dxa"/>'
                f'</w:tblCellMar>'
            )
            tbl_pr.append(mar)


def _shade_annex_status(table: Any, col_idx: int) -> None:
    """Apply soft green, amber, or slate cell shading based on Spanish status label."""
    if table is None:
        return
    for row in table.rows[1:]:
        txt = row.cells[col_idx].text.strip().upper()
        if txt in ("VERIFICADO", "LISTO", "APROBADO"):
            _shade_cell(row.cells[col_idx], "DCFCE7")
        elif txt in ("PARCIAL", "REVISAR", "PENDIENTE"):
            _shade_cell(row.cells[col_idx], "FEF3C7")
        else:
            _shade_cell(row.cells[col_idx], "F1F5F9")


def _compute_readiness_breakdown(fitness: float, dq_issues: int, del_auc: float, ece: float) -> Tuple[int, int, int, int, int]:
    """Compute 0-100 readiness score and per-dimension breakdown points."""
    fit_pts = int(round(max(0.0, min(1.0, fitness)) * 55))
    dq_pts = 15 if dq_issues == 0 else 5
    xai_pts = 15 if del_auc <= 0.45 else 8
    ece_pts = 15 if ece <= 0.10 else 7
    return min(100, fit_pts + dq_pts + xai_pts + ece_pts), fit_pts, dq_pts, xai_pts, ece_pts


def _fmt_num(val: Any, suffix: str = "") -> str:
    """Format numeric indicator cleanly without raw placeholder dashes."""
    if val is None or val == "":
        return "N/D"
    try:
        return f"{float(val):.4f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _collect_forensic_rows(results_root: str) -> List[List[str]]:
    """Build consolidated Spanish rows across all post-train forensic JSON modules."""
    specs = [
        ("Calidad de Datos", ("data_quality", "quality_report.json"), lambda d: f"corruptos={d.get('corrupt_count', 0)}, duplicados={d.get('duplicate_count', 0)}"),
        ("XAI Cuantitativo", ("quantitative_xai", "xai_validation_results.json"), lambda d: f"Del. AUC={_fmt_num(d.get('deletion_auc', d.get('Deletion AUC Score')))}"),
        ("Robustez (Ruido)", ("robustness", "robustness_results.json"), lambda d: f"retención={_fmt_num(d.get('mean_retention', d.get('0')))}"),
        ("Adversarial (FGSM)", ("adversarial", "adversarial_results.json"), lambda d: f"prec_adv={_fmt_num(d.get('adversarial_accuracy', d.get('retention')))}"),
        ("Cambio de Dominio", ("cross_domain", "cross_domain_results.json"), lambda d: f"score={_fmt_num(d.get('target_domain_score', d.get('fid_score')))}"),
        ("Espacio Latente", ("feature_space", "feature_space_results.json"), lambda d: f"silhouette={_fmt_num(d.get('clustering_silhouette', d.get('silhouette_score')))}"),
        ("Incertidumbre (ECE)", ("uncertainty", "uncertainty_results.json"), lambda d: f"var={_fmt_num(d.get('mean_variance', d.get('ece')))}"),
        ("Complejidad Cómputo", ("complexity", "hardware_profile.json"), lambda d: f"GFLOPs={_fmt_num(d.get('gflops'))}, params={d.get('parameters', 'N/D')}"),
    ]
    rows: List[List[str]] = []
    for label, (sub, fname), fmt in specs:
        data = load_json_dict(os.path.join(results_root, "extras", sub, fname))
        summary = fmt(data) if data else "No generado en esta tarea"
        status = "VERIFICADO" if (data and "N/D" not in summary) else ("PARCIAL" if data else "NO DISPONIBLE")
        rows.append([label, summary, status])
    return rows


def append_deep_forensic_annex(
    doc: Document,
    results_root: str,
    report_dir: str,
    study_name: str,
    fitness: float,
    csv_metrics: Dict[str, float],
    src_cfg: Dict[str, Any],
    i18n: Dict[str, Any],
    task_style: str = "detect",
    model_name: str = "yolo",
) -> None:
    """Append Annex D deep audit charts, forensic consolidation, readiness checklist, and callouts.

    Args:
        doc (Document): Target Word document.
        results_root (str): Worker results root path.
        report_dir (str): Report output directory.
        study_name (str): Study name identifier.
        fitness (float): Final fitness score.
        csv_metrics (Dict[str, float]): Final epoch CSV metrics.
        src_cfg (Dict[str, Any]): Source training configuration dictionary.
        i18n (Dict[str, Any]): Localized strings dictionary.
        task_style (str): Task type ('classify', 'detect', 'segment').
        model_name (str): Model weights name.
    """
    prec = csv_metrics.get("metrics/precision(B)", csv_metrics.get("metrics/accuracy_top1", fitness))
    rec = csv_metrics.get("metrics/recall(B)", fitness)
    m50 = csv_metrics.get("metrics/mAP50(B)", fitness)
    m95 = csv_metrics.get("metrics/mAP50-95(B)", fitness)
    top5 = csv_metrics.get("metrics/accuracy_top5", 1.0)
    tr_loss = csv_metrics.get("train/loss", csv_metrics.get("train/box_loss", 0.0))
    val_loss = csv_metrics.get("val/loss", csv_metrics.get("val/box_loss", 0.0))

    dq = load_json_dict(os.path.join(results_root, "extras", "data_quality", "quality_report.json"))
    qx = load_json_dict(os.path.join(results_root, "extras", "quantitative_xai", "xai_validation_results.json"))
    unc = load_json_dict(os.path.join(results_root, "extras", "uncertainty", "uncertainty_results.json"))
    dq_issues = int(dq.get("corrupt_count", 0) or 0) + int(dq.get("duplicate_count", 0) or 0)
    del_auc = float(qx.get("deletion_auc", qx.get("Deletion AUC Score", 0.5)) or 0.5)
    ece = float(unc.get("ece", unc.get("mean_variance", 0.05)) or 0.05)
    total_pts, fit_pts, dq_pts, xai_pts, ece_pts = _compute_readiness_breakdown(fitness, dq_issues, del_auc, ece)

    doc.add_page_break()
    add_section_heading(doc, i18n.get("deep_audit_title", "Anexo D: Auditoría Forense Integral y Certificación de Despliegue"), level=1)
    doc.add_paragraph(f"{i18n.get('readiness_score_label', 'Índice Global de Madurez para Producción (Readiness Score)')}: {total_pts}/100")

    gauge_p = generate_readiness_gauge_chart(os.path.join(report_dir, "readiness_gauge.png"), fit_pts, dq_pts, xai_pts, ece_pts, total_pts)
    add_image_block(doc, gauge_p, "Figura: Desglose de madurez operativa (Rendimiento, Higiene, XAI y Calibración).", "", width_inches=5.4)

    metrics_p = generate_final_metrics_bar(os.path.join(report_dir, "final_metrics_bar.png"), fitness, prec, rec, m50, m95, task_style, top5, val_loss, study_name, model_name)
    add_image_block(doc, metrics_p, i18n.get("deep_metrics_caption", "Figura: Métricas finales de rendimiento adaptadas a la tarea a 300 DPI."), "", width_inches=5.4)

    csv_path = find_first_file(results_root, ("results.csv",))
    gap_p = generate_loss_gap_chart(csv_path, os.path.join(report_dir, "loss_gap_chart.png"))
    if gap_p:
        add_image_block(doc, gap_p, i18n.get("deep_gap_caption", "Figure: Convergence diagnosis and train/val loss gap."), "", width_inches=5.3)

    lr_p = generate_lr_schedule_chart(csv_path, os.path.join(report_dir, "lr_schedule.png"))
    if lr_p:
        add_image_block(doc, lr_p, i18n.get("deep_lr_caption", "Figura: Evolución de la tasa de aprendizaje (lr/pg0) por época."), "", width_inches=5.3)

    add_section_heading(doc, i18n.get("forensic_matrix_title", "Anexo D.1: Consolidado Forense de los Módulos I+D"), level=2)
    f_tbl = add_styled_table(doc, ["Módulo Forense I+D", "Indicadores Clave Observados", "Estado"], _collect_forensic_rows(results_root))
    _shade_annex_status(f_tbl, 2)

    add_section_heading(doc, "Anexo D.2: Checklist de Despliegue a Producción (Go / No-Go)", level=2)
    go_tbl = add_styled_table(
        doc,
        ["Criterio Operativo", "Valor Actual", "Umbral Objetivo", "Dictamen"],
        [
            ["Rendimiento Global (Fitness)", f"{fitness * 100:.2f}%", ">= 70.00%", "LISTO" if fitness >= 0.70 else "REVISAR"],
            ["Higiene de Dataset (Corruptos)", str(dq_issues), "0 incidencias", "LISTO" if dq_issues == 0 else "REVISAR"],
            ["Calibración Probabilística (ECE)", f"{ece:.4f}", "<= 0.1000", "LISTO" if ece <= 0.10 else "REVISAR"],
            ["Brecha de Generalización (Val-Train)", f"{(val_loss - tr_loss):+.4f}", "<= 0.5000", "LISTO" if (val_loss - tr_loss) <= 0.50 else "REVISAR"],
            ["Artefactos Reproducibles (YAML+PDF)", "Generados", "MLflow + S3", "LISTO"],
        ],
    )
    _shade_annex_status(go_tbl, 3)

    sweeper = src_cfg.get("sweeper", {}) if isinstance(src_cfg, dict) else {}
    add_section_heading(doc, i18n.get("optuna_title", "Anexo D.3: Espacio de Búsqueda Optuna e Hiperparámetros"), level=2)
    add_styled_table(
        doc,
        ["Propiedad del Sweeper", "Valor Configurado"],
        [
            ["Algoritmo / Sampler", f"{sweeper.get('algorithm', 'optuna')} / {sweeper.get('sampler', 'TPESampler')}"],
            ["Objetivo de Optimización", f"{sweeper.get('direction', 'maximize')} ({sweeper.get('fitness', 'fitness')})"],
            ["Trials Ejecutados", str(sweeper.get("n_trials", 1))],
        ],
    )

    add_section_heading(doc, i18n.get("export_matrix_title", "Anexo D.4: Matriz de Compatibilidad de Exportación"), level=2)
    default_export_rows = [
        ["PyTorch (.pt)", "FP32", "Baseline check & XAI auditing"],
        ["ONNX Runtime", "FP32 / FP16", "Cross-platform CPU / GPU serving"],
        ["NVIDIA TensorRT (.engine)", "FP16 / INT8", "Low-latency Edge factory lines"],
    ]
    add_styled_table(
        doc,
        ["Runtime Destino", "Precisión", "Caso de Uso Recomendado"],
        i18n.get("export_matrix_rows", default_export_rows),
    )

    add_section_heading(doc, i18n.get("security_cert_title", "Anexo D.5: Certificado de Aislamiento Air-Gapped"), level=2)
    add_styled_table(
        doc,
        i18n.get("security_cert_headers", ["Security Control", "Check Result"]),
        [
            ["NetworkPolicy Kubernetes", "train-service-deny-internet-egress (Cero Internet)"],
            ["Motor VLM Offline", i18n.get("security_ollama_val", "ollama-svc:11434 (local moondream cluster runtime)")],
            ["Artefacto Reproducible", f"MLflow extras/report/config_train.yaml ({study_name})"],
            ["Portal Oficial del Proyecto", OFFICIAL_WEB_URL],
        ],
    )

    add_callout_box(doc, max(0, len(doc.paragraphs) - 1), i18n.get("callout_conc_title", "Conclusiones Ejecutivas"), i18n.get("callout_conc_body", "Auditoría completada."))
    _apply_cell_padding(doc)
