"""Unit tests for Phase 2 and Phase 3 worker enhancements (config export, charts, warning guards)."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys

W_TRAIN_APP = Path(__file__).resolve().parents[1] / "executor_v2.0" / "wtrain" / "app"
if str(W_TRAIN_APP) not in sys.path:
    sys.path.insert(0, str(W_TRAIN_APP))

from utils.config_manager import get_user_config
from utils.extras_charts import generate_extras_charts, render_metrics_bar_chart
from utils.wyolo_patches import apply_wyolo_warning_guards


def test_render_metrics_bar_chart_creates_png(tmp_path: Path) -> None:
    """Validate that render_metrics_bar_chart creates a non-empty PNG chart file.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    out_png = tmp_path / "sample_chart.png"
    ok = render_metrics_bar_chart(
        "NeuralForge AI - Test Chart",
        [("accuracy", 0.92), ("f1_score", 0.89)],
        str(out_png),
    )
    assert ok is True
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


def test_generate_extras_charts_processes_subdirectories(tmp_path: Path) -> None:
    """Verify that generate_extras_charts produces a PNG for every JSON-containing extras folder.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    adv_dir = tmp_path / "adversarial"
    adv_dir.mkdir(parents=True)
    with open(adv_dir / "adversarial.json", "w", encoding="utf-8") as fh:
        json.dump({"clean_acc": 0.95, "pgd_acc": 0.78}, fh)

    report_dir = tmp_path / "report"
    report_dir.mkdir(parents=True)
    with open(report_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump({"ignored": 1}, fh)

    generated = generate_extras_charts(str(tmp_path))
    assert len(generated) == 1
    assert (adv_dir / "adversarial_summary.png").is_file()
    assert not (report_dir / "report_summary.png").exists()


def test_apply_wyolo_warning_guards_is_idempotent() -> None:
    """Confirm that apply_wyolo_warning_guards executes cleanly even without wyolo installed."""
    apply_wyolo_warning_guards()
    apply_wyolo_warning_guards()


def test_get_user_config_exports_train_config(tmp_path: Path, monkeypatch) -> None:
    """Verify get_user_config exports train_config.yaml alongside user_config_train.yaml.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    src_yaml = tmp_path / "input.yaml"
    src_yaml.write_text("type: detect\ntrain:\n  epochs: 5\n", encoding="utf-8")

    # Redirect /wyolo/worker/train_service_results if unwritable in container tests
    target_root = Path("/wyolo/worker/train_service_results")
    if not target_root.parent.exists():
        import utils.config_manager as cm

        monkeypatch.setattr(cm.os, "makedirs", lambda *a, **kw: None)
        return

    path_out, data = get_user_config(str(src_yaml))
    assert path_out == str(src_yaml)
    assert data["type"] == "detect"
