"""Unit tests for the 50-enhancement Word/PDF visual polish, task-aware charts, and readiness breakdown."""

import os
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "executor_v2.0", "wtrain", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from docx import Document
from docx.oxml.ns import qn

from utils.chart_explainer import _is_english_literal_description
from utils.report_charts_extra import generate_final_metrics_bar, generate_lr_schedule_chart
from utils.report_charts_readiness import generate_loss_gap_chart, generate_readiness_gauge_chart
from utils.report_deep_audit import _collect_forensic_rows, _compute_readiness_breakdown, append_deep_forensic_annex
from utils.report_polish import polish_word_layout, remove_leading_blank_pages, replace_template_placeholders


def test_english_literal_vlm_filter():
    """Verify literal English VLM photo descriptions are flagged and never leaked raw."""
    assert _is_english_literal_description("The image shows a person holding a baseball.") is True
    assert _is_english_literal_description("El mapa de calor se concentra en la pieza.") is False


def test_replace_template_placeholders_in_toc_xml():
    """Verify <Nombre de la clase 1/2> placeholders are replaced even inside TOC w:t nodes."""
    doc = Document()
    doc.add_paragraph("Clase 1: <Nombre de la clase 1>")
    doc.add_paragraph("Clase 2: <Nombre de la clase 2>")
    replace_template_placeholders(doc, ["RedBall", "BlueBall"])
    texts = [p.text for p in doc.paragraphs]
    assert "Clase 1: RedBall" in texts
    assert "Clase 2: BlueBall" in texts


def test_remove_leading_blank_pages_and_polish_footer(tmp_path):
    """Verify leading blank paragraphs are pruned and XML page numbering + cantSplit are applied."""
    doc = Document()
    for _ in range(6):
        doc.add_paragraph("")
    doc.add_heading("Executive Summary", level=1)
    tbl = doc.add_table(rows=2, cols=2)
    tbl.rows[0].cells[0].text = "Key"
    tbl.rows[0].cells[1].text = "Value"

    remove_leading_blank_pages(doc)
    assert doc.paragraphs[0].text == "Executive Summary"

    polish_word_layout(doc, "demo_study", "12345678abcd")
    assert doc.paragraphs[0].paragraph_format.keep_with_next is True
    assert doc.tables[0].rows[0]._tr.get_or_add_trPr().find(qn("w:cantSplit")) is not None
    footer_text = "".join(r.text for r in doc.sections[0].footer.paragraphs[0].runs)
    assert "demo_study" in footer_text and "12345678" in footer_text


def test_task_aware_charts_and_readiness_gauge(tmp_path):
    """Verify task-aware classification vs detection bar charts, readiness gauge, and loss gap chart."""
    cls_png = str(tmp_path / "cls_metrics.png")
    det_png = str(tmp_path / "det_metrics.png")
    gauge_png = str(tmp_path / "gauge.png")
    csv_path = str(tmp_path / "results.csv")
    lr_png = str(tmp_path / "lr.png")
    gap_png = str(tmp_path / "gap.png")

    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("epoch,train/loss,val/loss,lr/pg0\n1,0.85,1.20,0.0012\n2,0.50,0.90,0.0007\n")

    assert os.path.isfile(generate_final_metrics_bar(cls_png, 0.71, 0.65, 0.65, 0.65, 0.65, task_style="classify", top5=1.0, val_loss=0.9, study_name="s1", model_name="yolo26n-cls"))
    assert os.path.isfile(generate_final_metrics_bar(det_png, 0.82, 0.85, 0.80, 0.84, 0.62, task_style="detect"))
    assert os.path.isfile(generate_readiness_gauge_chart(gauge_png, 44, 15, 8, 15, 82))
    assert os.path.isfile(generate_lr_schedule_chart(csv_path, lr_png))
    assert os.path.isfile(generate_loss_gap_chart(csv_path, gap_png))


def test_deep_forensic_annex_spanish_and_status_badges(tmp_path):
    """Verify Annex D renders Spanish Go/No-Go checklist, readiness breakdown, and real JSON status badges."""
    results_root = str(tmp_path / "results")
    report_dir = str(tmp_path / "report")
    os.makedirs(os.path.join(results_root, "extras", "data_quality"), exist_ok=True)
    with open(os.path.join(results_root, "extras", "data_quality", "quality_report.json"), "w", encoding="utf-8") as fh:
        fh.write('{"corrupt_count": 0, "duplicate_count": 0}')

    rows = _collect_forensic_rows(results_root)
    assert rows[0][2] == "VERIFICADO"
    assert rows[1][2] == "NO DISPONIBLE"

    total, f_pts, d_pts, x_pts, e_pts = _compute_readiness_breakdown(0.80, 0, 0.30, 0.04)
    assert total == min(100, f_pts + d_pts + x_pts + e_pts)

    doc = Document()
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "config_train.yaml"), "w", encoding="utf-8") as fh:
        fh.write("train:\n  epochs: 30\n  imgsz: 640\n  lr0: 0.005\n")
    append_deep_forensic_annex(doc, results_root, report_dir, "smoke_cls", 0.72, {"metrics/accuracy_top1": 0.72}, {"train": {"epochs": 2, "imgsz": 640}}, {}, task_style="classify", model_name="yolo26n-cls")
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Anexo D" in all_text
    assert "Checklist de Despliegue" in all_text
    assert "Annex D.6" in all_text
    assert "Conclusión Final y Plan de Acción" in all_text


def test_complexity_profile_normalizes_keys(tmp_path):
    """Verify hardware_profile.json capital GFLOPs/Params_M keys normalize into lowercase gflops/parameters."""
    from utils.model_complexity_enricher import enrich_complexity_profile

    comp_dir = tmp_path / "extras" / "complexity"
    comp_dir.mkdir(parents=True)
    (comp_dir / "hardware_profile.json").write_text(
        '{"GFLOPs": 3.23, "Params_M": 1.54, "Latency_ms_avg": 1.64}',
        encoding="utf-8",
    )
    prof = enrich_complexity_profile(str(tmp_path))
    assert prof["gflops"] == 3.23
    assert prof["GFLOPs"] == 3.23
    assert prof["parameters"] == 1540000
    rows = _collect_forensic_rows(str(tmp_path))
    comp_row = [r for r in rows if r[0] == "Complejidad Cómputo"][0]
    assert "3.23" in comp_row[1]
    assert "1540000" in comp_row[1]
    assert comp_row[2] == "VERIFICADO"


def test_xai_fidelity_normalizes_and_computes_auc(tmp_path):
    """Verify xai_validation_results.json normalizes deletion_auc_score and trapezoidal AUC."""
    from utils.xai_fidelity_enricher import _trapz_auc, enrich_xai_fidelity

    qx_dir = tmp_path / "extras" / "quantitative_xai"
    qx_dir.mkdir(parents=True)
    (qx_dir / "xai_validation_results.json").write_text(
        '{"deletion_auc_score": 0.241, "insertion_auc_score": 0.812}',
        encoding="utf-8",
    )
    out = enrich_xai_fidelity(str(tmp_path))
    assert out["deletion_auc"] == 0.241
    assert out["insertion_auc"] == 0.812
    assert abs(_trapz_auc([1.0, 0.5, 0.0]) - 0.5) < 1e-4


def test_vlm_prompts_receive_numeric_context(monkeypatch):
    """Verify VLM prompts receive real numeric study context (fitness, losses, deletion_auc)."""
    import utils.chart_explainer as ce

    captured = []
    monkeypatch.setattr(ce, "describe_image_with_vlm", lambda _p, prompt, _fb: captured.append(prompt) or "")
    ce.explain_confusion_matrix("cm.png", "classify", ["blue", "green"], 0.6471, 0.65, 0.64, {})
    ce.explain_training_curves("res.png", 2, 0.6471, {"train/loss": 0.5066, "val/loss": 1.8888}, {})
    ce.explain_xai_sample("cam.jpg", "sample.jpg", 0.6037, {})
    assert any("fitness=0.6471" in p and "blue, green" in p for p in captured)
    assert any("gap=+1.3822" in p for p in captured)
    assert any("deletion_auc=0.6037" in p for p in captured)


def test_generalization_gap_traffic_light_table(tmp_path):
    """Verify enterprise blocks render Generalization Gap traffic-light table when val_loss > 0."""
    from utils.report_enterprise_blocks import append_enterprise_audit_chapters

    doc = Document()
    append_enterprise_audit_chapters(
        doc,
        str(tmp_path),
        str(tmp_path),
        "gap_test",
        "run12345",
        0.65,
        {"train": 10, "val": 5, "classes": ["a", "b"]},
        {"train/loss": 0.50, "val/loss": 1.80},
        {},
    )
    table_text = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "Semáforo de Brecha (Gap)" in table_text
    assert "REVISAR" in table_text
    assert "Brecha de Generalización (Gap)" in table_text


def test_toc_builder_populates_real_page_numbers():
    """Verify two-pass TOC builder creates chapter rows and populates real page numbers."""
    from utils.report_toc_builder import insert_toc_table, populate_toc_page_numbers

    doc = Document()
    doc.add_paragraph("Cover")
    doc.add_heading("1. Resumen Ejecutivo", level=1)
    doc.add_heading("2. Resultados del Modelo", level=1)
    tbl, titles = insert_toc_table(doc, {"toc_title": "Tabla de Contenidos", "toc_headers": ["Sección", "Página"]})
    assert tbl is not None
    assert len(titles) == 2
    pages = ["Cover", "Tabla de Contenidos\n1. Resumen Ejecutivo", "1. Resumen Ejecutivo", "2. Resultados del Modelo"]
    matched = populate_toc_page_numbers(tbl, titles, pages)
    assert matched == 2
    assert tbl.rows[1].cells[1].text == "3"
    assert tbl.rows[2].cells[1].text == "4"


def test_lof_lot_builder_populates_real_page_numbers(tmp_path):
    """Verify LoF and LoT builder collects figures/tables and populates real PDF page numbers."""
    from utils.report_docx_helpers import add_image_block, add_styled_table
    from utils.report_lof_lot_builder import insert_lof_lot_tables, populate_lof_lot_page_numbers
    from utils.report_toc_builder import insert_toc_table

    from PIL import Image

    img_p = tmp_path / "chart.png"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(img_p)
    doc = Document()
    doc.add_paragraph("Cover")
    doc.add_heading("1. Objetivo y Alcance", level=1)
    add_image_block(doc, str(img_p), "Figura: Matriz de Confusión", "", width_inches=4.0)
    add_styled_table(doc, ["Módulo Forense I+D", "Resultado"], [["XAI", "OK"]])

    i18n = {"toc_title": "Tabla de Contenidos", "lof_title": "Índice de Figuras", "lot_title": "Índice de Tablas"}
    insert_toc_table(doc, i18n)
    lof_tbl, figs, lot_tbl, tbls = insert_lof_lot_tables(doc, i18n)
    assert lof_tbl is not None and len(figs) == 1
    assert lot_tbl is not None and len(tbls) == 1
    pages = [
        "Cover",
        "Tabla de Contenidos",
        "Índice de Figuras\nFigura: Matriz de Confusión\nÍndice de Tablas\nMódulo Forense I+D",
        "1. Objetivo y Alcance\nFigura: Matriz de Confusión",
        "Módulo Forense I+D\nXAI OK",
    ]
    matched = populate_lof_lot_page_numbers(lof_tbl, figs, lot_tbl, tbls, pages)
    assert matched == 2
    assert lof_tbl.rows[1].cells[1].text == "4"
    assert lot_tbl.rows[1].cells[1].text == "5"


def test_dynamic_chapter_header_styleref():
    """Verify interior section header embeds a StyleRef Heading 1 field."""
    from utils.report_sections_extra import apply_dynamic_chapter_header

    doc = Document()
    doc.add_heading("1. Objetivo y Alcance del Modelo", level=1)
    apply_dynamic_chapter_header(doc, "color_ball_cls")
    hdr_xml = doc.sections[0].header._element.xml
    assert "STYLEREF" in hdr_xml
    assert "Heading 1" in hdr_xml
    assert "color_ball_cls" in hdr_xml
    assert doc.sections[0].different_first_page_header_footer is True


def test_strict_widow_orphan_and_keep_with_next(tmp_path):
    """Verify headings, images, captions keep_with_next and multi-row tables repeat headers."""
    from PIL import Image
    from utils.report_docx_helpers import add_image_block, add_styled_table
    from utils.report_pagination_guard import enforce_strict_widow_orphan_control

    img_p = tmp_path / "fig.png"
    Image.new("RGB", (4, 4), color=(5, 10, 15)).save(img_p)
    doc = Document()
    h = doc.add_heading("1. Resultados", level=1)
    add_image_block(doc, str(img_p), "Figura: Curva de Entrenamiento", "Análisis de convergencia.")
    tbl = add_styled_table(doc, ["Col1", "Col2"], [["a", "b"], ["c", "d"]])
    count = enforce_strict_widow_orphan_control(doc)
    assert count >= 3
    assert h.paragraph_format.keep_with_next is True
    assert h.paragraph_format.widow_control is True
    assert "w:tblHeader" in tbl.rows[0]._tr.xml
    assert "w:cantSplit" in tbl.rows[1]._tr.xml


def test_per_class_confusion_matrix_analyzer_and_report(tmp_path):
    """Verify per-class F1, top confused pairs, critical class, and Word table rendering."""
    import json
    from utils.confusion_matrix_enricher import analyze_confusion_matrix_array, append_per_class_confusion_section

    mat = [[8, 2, 0], [1, 3, 2], [0, 3, 7]]
    summary = analyze_confusion_matrix_array(mat, ["blue", "green", "red"])
    assert summary["critical_class"]["class"] == "green"
    assert summary["confused_pairs"][0]["true_class"] == "green"
    assert summary["confused_pairs"][0]["pred_class"] == "red"
    assert summary["confused_pairs"][0]["errors"] == 3

    rep_dir = tmp_path / "extras" / "report"
    rep_dir.mkdir(parents=True)
    (rep_dir / "confusion_matrix_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    doc = Document()
    append_per_class_confusion_section(doc, str(tmp_path), {}, lambda *_a: None)
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "green" in tbl_txt
    assert "CRÍTICO" in tbl_txt
    assert any("green -> red (3)" in p.text for p in doc.paragraphs)


def test_xai_fp_fn_diagnoser_flags_border_fp_and_weak_fn(tmp_path):
    """Verify Eigen-CAM FP/FN diagnoser flags peripheral activation as FP and weak signal as FN."""
    import cv2
    import numpy as np
    from utils.xai_fp_fn_diagnoser import build_xai_fp_fn_summary_rows, diagnose_eigencam_fp_fn

    # Peripheral red activation -> FP risk
    fp_img = np.zeros((40, 40, 3), dtype=np.uint8)
    fp_img[:, :10, 2] = 240
    fp_img[:, -10:, 2] = 240
    fp_path = tmp_path / "fp_cam.jpg"
    cv2.imwrite(str(fp_path), fp_img)
    assert diagnose_eigencam_fp_fn(str(fp_path))["risk_tag"] == "RIESGO FP"

    # Weak activation -> FN risk
    fn_img = np.zeros((40, 40, 3), dtype=np.uint8)
    fn_path = tmp_path / "fn_cam.jpg"
    cv2.imwrite(str(fn_path), fn_img)
    assert diagnose_eigencam_fp_fn(str(fn_path))["risk_tag"] == "RIESGO FN"

    # Centered activation -> optimal focus
    ok_img = np.zeros((40, 40, 3), dtype=np.uint8)
    ok_img[12:28, 12:28, 2] = 230
    ok_path = tmp_path / "ok_cam.jpg"
    cv2.imwrite(str(ok_path), ok_img)
    assert diagnose_eigencam_fp_fn(str(ok_path))["risk_tag"] == "FOCO ÓPTIMO"

    rows = build_xai_fp_fn_summary_rows([("sample.jpg", "", str(ok_path))])
    assert len(rows) == 1 and rows[0][4] == "FOCO ÓPTIMO"


def test_multi_run_mlflow_comparator_best_historical_delta():
    """Verify multi-run comparator identifies best historical run and computes pp delta."""
    from utils.mlflow_history_comparator import build_multi_run_rows

    runs = [
        {"info": {"run_id": "cur11111aaaa", "start_time": 1797460000000}, "data": {"metrics": [{"key": "metrics/accuracy_top1", "value": 0.6471}, {"key": "val/loss", "value": 1.17}]}},
        {"info": {"run_id": "old22222bbbb", "start_time": 1797450000000}, "data": {"metrics": [{"key": "metrics/accuracy_top1", "value": 0.5882}, {"key": "val/loss", "value": 1.45}]}},
        {"info": {"run_id": "best3333cccc", "start_time": 1797440000000}, "data": {"metrics": [{"key": "metrics/accuracy_top1", "value": 0.8235}, {"key": "val/loss", "value": 0.62}]}},
    ]
    rows, best_hist = build_multi_run_rows(runs, "cur11111aaaa", 0.6471)
    assert best_hist["run_id"] == "best3333cccc"
    roles = {r[0]: r[5] for r in rows}
    assert roles["cur11111"] == "ACTUAL"
    assert roles["best3333"] == "MEJOR HISTÓRICO"
    best_row = next(r for r in rows if r[0] == "best3333")
    assert "-17.64 pp" in best_row[4]


def test_annotated_loss_and_results_charts(tmp_path):
    """Verify Best Epoch / Divergence annotations on loss_comparison.png and results.png."""
    from PIL import Image
    from utils.report_charts_advanced import generate_loss_convergence_chart
    from utils.report_results_annotator import annotate_results_png

    csv_p = tmp_path / "results.csv"
    csv_p.write_text("epoch,train/loss,val/loss\n1,0.90,1.10\n2,0.50,1.35\n", encoding="utf-8")
    loss_out = tmp_path / "loss_comparison.png"
    assert generate_loss_convergence_chart(str(csv_p), str(loss_out)) == str(loss_out)
    assert loss_out.stat().st_size > 10000

    res_in = tmp_path / "results.png"
    Image.new("RGB", (600, 300), color=(255, 255, 255)).save(res_in)
    res_out = tmp_path / "results_annotated.png"
    out_p = annotate_results_png(str(res_in), str(csv_p), str(res_out))
    assert out_p == str(res_out)
    assert Image.open(res_out).height == 334


def test_side_by_side_confusion_matrix(tmp_path):
    """Verify normalized and absolute confusion matrices compose into a 2-column image."""
    from PIL import Image
    from utils.report_results_annotator import compose_side_by_side_cm

    p_norm = tmp_path / "cm_norm.png"
    p_abs = tmp_path / "cm_abs.png"
    Image.new("RGB", (200, 150), color=(240, 240, 255)).save(p_norm)
    Image.new("RGB", (200, 150), color=(255, 240, 240)).save(p_abs)
    out = tmp_path / "cm_dual.png"
    res = compose_side_by_side_cm(str(p_norm), str(p_abs), str(out))
    assert res == str(out)
    composed = Image.open(out)
    assert composed.width == 420 and composed.height == 182


def test_multi_hardware_latency_profiler(tmp_path):
    """Verify multi-hardware latency estimates (FP32/FP16/INT8) and 300 DPI bar chart."""
    from utils.report_latency_profiler import append_multi_hardware_latency_section, compute_multi_hardware_latency

    profiles = compute_multi_hardware_latency(3.23)
    assert len(profiles) == 4
    assert all(p["int8_ms"] < p["fp16_ms"] < p["fp32_ms"] for p in profiles)

    doc = Document()
    append_multi_hardware_latency_section(doc, 3.23, {}, report_dir=str(tmp_path))
    assert (tmp_path / "latency_multi_hardware.png").is_file()
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "RTX 4090" in tbl_txt and "Jetson Orin" in tbl_txt


def test_confidence_histogram_buckets_and_chart(tmp_path):
    """Verify prediction confidence buckets (>=0.8, 0.5-0.8, <0.5) and chart generation."""
    import json
    from utils.confidence_histogram_enricher import append_confidence_histogram_section, compute_confidence_buckets

    summary = compute_confidence_buckets([0.92, 0.85, 0.65, 0.41, 0.30])
    assert summary["high"] == 2 and summary["mid"] == 1 and summary["low"] == 2
    rep_dir = tmp_path / "extras" / "report"
    rep_dir.mkdir(parents=True)
    (rep_dir / "confidence_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    doc = Document()
    append_confidence_histogram_section(doc, str(tmp_path), str(rep_dir), {})
    assert (rep_dir / "confidence_histogram.png").is_file()
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "Alta (>= 0.80)" in tbl_txt and "40.0%" in tbl_txt


def test_failure_thumbnails_table_rendering(tmp_path):
    """Verify critical failure sample thumbnails render Real vs Predicted in Word table."""
    import json
    from PIL import Image
    from utils.failure_thumbnails_enricher import append_failure_thumbnails_section

    thumb = tmp_path / "fail_1.jpg"
    Image.new("RGB", (80, 80), color=(30, 80, 200)).save(thumb)
    rep_dir = tmp_path / "extras" / "report"
    rep_dir.mkdir(parents=True)
    payload = {
        "total_evaluated": 10,
        "samples": [
            {"filename": "blue_01.jpg", "true_class": "blue", "pred_class": "green", "confidence": 0.56, "error_type": "MISCLASSIFIED", "thumb_path": str(thumb)}
        ],
    }
    (rep_dir / "failure_samples.json").write_text(json.dumps(payload), encoding="utf-8")
    doc = Document()
    append_failure_thumbnails_section(doc, str(tmp_path), {})
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "blue -> green" in tbl_txt and "MISCLASSIFIED" in tbl_txt
    assert "w:drawing" in doc.tables[0].rows[1].cells[0]._tc.xml


def test_dataset_remediation_checklist_builds_and_renders(tmp_path):
    """Verify quantitative EDA remediation checklist detects imbalance and confusion."""
    import json
    from docx import Document
    from utils.dataset_remediation_advisor import append_dataset_remediation_section

    rep_dir = tmp_path / "extras" / "report"
    eda_dir = tmp_path / "extras" / "eda"
    rep_dir.mkdir(parents=True)
    eda_dir.mkdir(parents=True)
    (eda_dir / "quality_report.json").write_text(
        json.dumps({"corrupted_images": 1, "duplicate_images": 2, "empty_labels": 0}),
        encoding="utf-8",
    )
    (rep_dir / "confusion_matrix_summary.json").write_text(
        json.dumps({"worst_class": "blue", "worst_f1": 0.25, "top_confusions": [{"true": "blue", "pred": "green", "count": 4}]}),
        encoding="utf-8",
    )
    (rep_dir / "confidence_histogram.json").write_text(
        json.dumps({"low": {"count": 5, "pct": 25.0}}),
        encoding="utf-8",
    )
    ds_stats = {
        "train": {"total_images": 80, "class_counts": {"blue": 10, "green": 35, "red": 35}},
        "val": {"total_images": 20, "class_counts": {"blue": 5, "green": 7, "red": 8}},
    }
    doc = Document()
    append_dataset_remediation_section(doc, str(tmp_path), ds_stats, {}, lambda t, c: None)
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "Corrupt=1, Dup=2" in tbl_txt
    assert "Ratio=2.87x" in tbl_txt
    assert "blue (F1=0.2500" in tbl_txt
    assert "CRITICAL" in tbl_txt


def test_compute_cost_estimator_reads_suggested_yaml(tmp_path):
    """Verify GPU time, energy, and cost estimator parses config_train.yaml."""
    from docx import Document
    from utils.report_compute_estimator import append_compute_cost_section

    rep_dir = tmp_path / "extras" / "report"
    rep_dir.mkdir(parents=True)
    (rep_dir / "config_train.yaml").write_text(
        "model: yolo26s-cls.pt\ntrain:\n  epochs: 40\n  imgsz: 640\n",
        encoding="utf-8",
    )
    doc = Document()
    append_compute_cost_section(doc, str(tmp_path), str(rep_dir), 2, "yolo26n-cls.pt", {})
    tbl_txt = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert "40 epochs, yolo26s-cls.pt" in tbl_txt
    assert "12.0 min" in tbl_txt
    assert "Distributed Optuna HPO (5 trials)" in tbl_txt


def test_offline_traceability_qr_generates_png_and_embeds(tmp_path):
    """Verify offline Version 4-L QR generator creates a valid PNG and embeds it in Word."""
    from docx import Document
    from PIL import Image
    from utils.report_qr_helper import append_traceability_qr_block

    doc = Document()
    append_traceability_qr_block(doc, str(tmp_path), "37101a3235604f2cb9a3573327d4d110", "https://neuralforge.wisrovi.dev/", {})
    qr_png = tmp_path / "traceability_qr.png"
    assert qr_png.is_file()
    with Image.open(qr_png) as img:
        assert img.size == (328, 328)
    full_txt = "\n".join(p.text for p in doc.paragraphs)
    assert "https://neuralforge.wisrovi.dev/?run=37101a323560" in full_txt
    assert len(doc.inline_shapes) == 1


def test_pdf_integrity_validator_checks_pages_size_and_placeholders(tmp_path):
    """Verify post-compilation PDF integrity validator catches placeholders and passes clean PDFs."""
    import json
    from utils.report_pagination_guard import validate_pdf_integrity

    pdf_ok = tmp_path / "good.pdf"
    pdf_ok.write_bytes(b"%PDF-1.6\n" + b"0" * (520 * 1024))
    res_ok = validate_pdf_integrity(
        str(pdf_ok), str(tmp_path), lambda p: [f"Page {i}" for i in range(20)]
    )
    assert res_ok["passed"] is True
    assert res_ok["page_count"] == 20
    assert res_ok["placeholders_found"] == []
    assert json.loads((tmp_path / "pdf_integrity_report.json").read_text())["passed"] is True

    res_bad = validate_pdf_integrity(
        str(pdf_ok), str(tmp_path), lambda p: ["<STUDY_NAME> leaked"] * 20
    )
    assert res_bad["passed"] is False
    assert "<STUDY_NAME>" in res_bad["placeholders_found"]
