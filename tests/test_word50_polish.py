"""Unit tests for the 50-enhancement Word/PDF visual polish, task-aware charts, and readiness breakdown."""

import os
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "executor_v2.0", "wtrain", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from docx import Document
from docx.oxml.ns import qn

from utils.report_charts_extra import generate_final_metrics_bar, generate_lr_schedule_chart
from utils.report_charts_readiness import generate_loss_gap_chart, generate_readiness_gauge_chart
from utils.report_deep_audit import _collect_forensic_rows, _compute_readiness_breakdown, append_deep_forensic_annex
from utils.report_polish import polish_word_layout, remove_leading_blank_pages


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
    append_deep_forensic_annex(doc, results_root, report_dir, "smoke_cls", 0.72, {"metrics/accuracy_top1": 0.72}, {}, {}, task_style="classify", model_name="yolo26n-cls")
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Anexo D" in all_text
    assert "Checklist de Despliegue" in all_text
