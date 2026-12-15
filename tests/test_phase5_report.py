"""Unit tests for Phase 5 offline report generation (Word, PDF/HTML, suggested config_train.yaml)."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import yaml

W_TRAIN_APP = Path(__file__).resolve().parents[1] / "executor_v2.0" / "wtrain" / "app"
if str(W_TRAIN_APP) not in sys.path:
    sys.path.insert(0, str(W_TRAIN_APP))

from utils.hyperparam_advisor import build_hyperparam_recommendations, export_suggested_config_yaml
from utils.report_generator import generate_neuralforge_reports


def test_hyperparam_advisor_adjusts_low_fitness(tmp_path: Path) -> None:
    """Verify that low fitness triggers extended epochs and cosine LR decay in config_train.yaml.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    src_yaml = tmp_path / "train_config.yaml"
    src_yaml.write_text(
        yaml.dump({"type": "detect", "model": {"weights": "yolo26n.pt"}, "train": {"epochs": 10, "lr0": 0.01}}),
        encoding="utf-8",
    )
    out_yaml = tmp_path / "suggested_config.yaml"
    written, reasons = export_suggested_config_yaml(
        str(src_yaml), str(out_yaml), fitness=0.52, data_quality={"duplicate_count": 2}
    )
    assert Path(written).is_file()
    parsed = yaml.safe_load(Path(written).read_text(encoding="utf-8"))
    assert parsed["train"]["epochs"] > 10
    assert parsed["train"]["cos_lr"] is True
    assert parsed["train"]["mosaic"] == 0.8
    assert len(reasons) >= 2


def test_generate_neuralforge_reports_creates_docx_html_yaml(tmp_path: Path, monkeypatch) -> None:
    """Validate that generate_neuralforge_reports builds DOCX, HTML, and config_train.yaml offline.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:1")
    results_root = tmp_path / "train_service_results"
    (results_root / "config").mkdir(parents=True)
    (results_root / "extras" / "model_focus").mkdir(parents=True)
    (results_root / "extras" / "adversarial").mkdir(parents=True)

    (results_root / "results.json").write_text(json.dumps({"fitness": 0.84}), encoding="utf-8")
    (results_root / "config" / "train_config.yaml").write_text(
        yaml.dump({"type": "classify", "model": {"weights": "yolo26n-cls.pt"}, "train": {"epochs": 5}}),
        encoding="utf-8",
    )
    (results_root / "extras" / "adversarial" / "adv.json").write_text(
        json.dumps({"clean_acc": 0.84, "pgd_acc": 0.69}), encoding="utf-8"
    )

    user_cfg = SimpleNamespace(
        type="classify",
        model="yolo26n-cls.pt",
        sweeper=SimpleNamespace(study_name="smoke_test_study"),
    )
    outputs = generate_neuralforge_reports(str(results_root), user_cfg)
    assert Path(outputs["docx"]).is_file()
    assert Path(outputs["html"]).is_file()
    assert Path(outputs["config_train_yaml"]).is_file()
