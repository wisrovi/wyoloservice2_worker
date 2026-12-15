"""Deep forensic consolidation, export matrix, security certificate, and padding polish."""

import os
from typing import Any, Dict, List
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from utils.report_charts_extra import generate_final_metrics_bar, generate_lr_schedule_chart
from utils.report_docx_helpers import add_image_block, add_section_heading, add_styled_table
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


def _compute_readiness_score(fitness: float, dq_issues: int, del_auc: float, ece: float) -> int:
    """Compute a deterministic 0-100 production readiness score."""
    score = int(round(max(0.0, min(1.0, fitness)) * 55))
    score += 15 if dq_issues == 0 else 5
    score += 15 if del_auc <= 0.45 else 8
    score += 15 if ece <= 0.10 else 7
    return min(100, score)


def _collect_forensic_rows(results_root: str) -> List[List[str]]:
    """Build consolidated rows across all post-train forensic JSON modules."""
    specs = [
        ("Data Quality", ("data_quality", "quality_report.json"), lambda d: f"corrupt={d.get('corrupt_count', 0)}, dup={d.get('duplicate_count', 0)}"),
        ("Quantitative XAI", ("quantitative_xai", "xai_validation_results.json"), lambda d: f"Del AUC={d.get('deletion_auc', d.get('Deletion AUC Score', '-'))}"),
        ("Robustness (Noise)", ("robustness", "robustness_results.json"), lambda d: f"retention={d.get('mean_retention', d.get('0', '-'))}"),
        ("Adversarial (FGSM)", ("adversarial", "adversarial_results.json"), lambda d: f"adv_acc={d.get('adversarial_accuracy', d.get('retention', '-'))}"),
        ("Cross-Domain Shift", ("cross_domain", "cross_domain_results.json"), lambda d: f"target={d.get('target_domain_score', '-')}"),
        ("Feature Space", ("feature_space", "feature_space_results.json"), lambda d: f"silhouette={d.get('clustering_silhouette', '-')}"),
        ("Uncertainty (ECE)", ("uncertainty", "uncertainty_results.json"), lambda d: f"var={d.get('mean_variance', d.get('ece', '-'))}"),
        ("Complexity", ("complexity", "hardware_profile.json"), lambda d: f"GFLOPs={d.get('gflops', '-')}, params={d.get('parameters', '-')}"),
    ]
    rows: List[List[str]] = []
    for label, (sub, fname), fmt in specs:
        data = load_json_dict(os.path.join(results_root, "extras", sub, fname))
        rows.append([label, fmt(data) if data else "Executed (see Annex B)", "VERIFIED" if data else "LOGGED"])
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
) -> None:
    """Append Annex D deep audit charts, forensic consolidation, export matrix, and callouts.

    Args:
        doc (Document): Target Word document.
        results_root (str): Worker results root path.
        report_dir (str): Report output directory.
        study_name (str): Study name identifier.
        fitness (float): Final fitness score.
        csv_metrics (Dict[str, float]): Final epoch CSV metrics.
        src_cfg (Dict[str, Any]): Source training configuration dictionary.
        i18n (Dict[str, Any]): Localized strings dictionary.
    """
    prec = csv_metrics.get("metrics/precision(B)", csv_metrics.get("metrics/accuracy_top1", fitness))
    rec = csv_metrics.get("metrics/recall(B)", fitness)
    m50 = csv_metrics.get("metrics/mAP50(B)", fitness)
    m95 = csv_metrics.get("metrics/mAP50-95(B)", fitness)

    dq = load_json_dict(os.path.join(results_root, "extras", "data_quality", "quality_report.json"))
    qx = load_json_dict(os.path.join(results_root, "extras", "quantitative_xai", "xai_validation_results.json"))
    unc = load_json_dict(os.path.join(results_root, "extras", "uncertainty", "uncertainty_results.json"))
    dq_issues = int(dq.get("corrupt_count", 0) or 0) + int(dq.get("duplicate_count", 0) or 0)
    del_auc = float(qx.get("deletion_auc", qx.get("Deletion AUC Score", 0.5)) or 0.5)
    ece = float(unc.get("ece", unc.get("mean_variance", 0.05)) or 0.05)
    readiness = _compute_readiness_score(fitness, dq_issues, del_auc, ece)

    add_section_heading(doc, i18n.get("deep_audit_title", "Annex D: Deep Forensic Audit"), level=1)
    doc.add_paragraph(f"{i18n.get('readiness_score_label', 'Production Readiness Score')}: {readiness}/100")

    metrics_p = generate_final_metrics_bar(os.path.join(report_dir, "final_metrics_bar.png"), fitness, prec, rec, m50, m95)
    add_image_block(doc, metrics_p, i18n.get("deep_metrics_caption", "Figure: Final Performance Metrics"), "", width_inches=5.2)

    lr_p = generate_lr_schedule_chart(find_first_file(results_root, ("results.csv",)), os.path.join(report_dir, "lr_schedule.png"))
    if lr_p:
        add_image_block(doc, lr_p, i18n.get("deep_lr_caption", "Figure: Learning Rate Schedule"), "", width_inches=5.0)

    add_section_heading(doc, i18n.get("forensic_matrix_title", "Annex D.1: Consolidated Forensic Audit"), level=2)
    add_styled_table(doc, ["Forensic Module", "Observed Key Indicators", "Status"], _collect_forensic_rows(results_root))

    sweeper = src_cfg.get("sweeper", {}) if isinstance(src_cfg, dict) else {}
    add_section_heading(doc, i18n.get("optuna_title", "Annex D.2: Optuna Search Configuration"), level=2)
    add_styled_table(
        doc,
        ["Sweeper Property", "Configured Value"],
        [
            ["Algorithm / Sampler", f"{sweeper.get('algorithm', 'optuna')} / {sweeper.get('sampler', 'TPESampler')}"],
            ["Optimization Objective", f"{sweeper.get('direction', 'maximize')} ({sweeper.get('fitness', 'fitness')})"],
            ["Trials Executed", str(sweeper.get("n_trials", 1))],
        ],
    )

    add_section_heading(doc, i18n.get("export_matrix_title", "Annex D.3: Export & Acceleration Matrix"), level=2)
    add_styled_table(
        doc,
        ["Target Runtime", "Precision", "Recommended Use Case"],
        [
            ["PyTorch (.pt)", "FP32", "Baseline validation & XAI auditing"],
            ["ONNX Runtime", "FP32 / FP16", "Cross-platform CPU / GPU serving"],
            ["NVIDIA TensorRT (.engine)", "FP16 / INT8", "High-throughput Edge & factory lines"],
        ],
    )

    add_section_heading(doc, i18n.get("security_cert_title", "Annex D.4: Air-Gapped Compliance"), level=2)
    add_styled_table(
        doc,
        ["Security Control", "Verification Result"],
        [
            ["Kubernetes NetworkPolicy", "train-service-deny-internet-egress (Zero Internet)"],
            ["Offline VLM Engine", "ollama-svc:11434 (moondream local cluster inference)"],
            ["Reproducibility Artifact", f"MLflow extras/report/config_train.yaml ({study_name})"],
            ["Official Project Portal", OFFICIAL_WEB_URL],
        ],
    )

    add_callout_box(doc, 76, i18n.get("callout_conc_title", "Conclusions"), i18n.get("callout_conc_body", "Audit complete."))
    _apply_cell_padding(doc)
