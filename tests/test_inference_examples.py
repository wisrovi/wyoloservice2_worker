"""Unit tests for tailored Python inference examples generation under extras/inference_examples."""

from types import SimpleNamespace
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1] / "executor_v2.0" / "wtrain" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.inference_examples_generator import generate_inference_examples


def test_generate_inference_examples_detect_yaml(tmp_path):
    """Validate that detection YAML classes and imgsz are injected into all 3 Python scripts."""
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names:\n  0: resistor\n  1: capacitor\n  2: diode\n", encoding="utf-8")

    cfg = SimpleNamespace(
        style="detect",
        train=SimpleNamespace(data=str(data_yaml), imgsz=640, task="detect"),
        sweeper=SimpleNamespace(study_name="pcb_components"),
    )

    written = generate_inference_examples(str(tmp_path), cfg)
    assert len(written) == 3

    wyolo_txt = (tmp_path / "extras" / "inference_examples" / "infer_wyolo.py").read_text(encoding="utf-8")
    wpipe_txt = (tmp_path / "extras" / "inference_examples" / "infer_wpipe_microservice.py").read_text(encoding="utf-8")
    ultra_txt = (tmp_path / "extras" / "inference_examples" / "infer_ultralytics.py").read_text(encoding="utf-8")

    assert 'model_path="best.pt"' in wyolo_txt
    assert "imgsz=640" in wyolo_txt
    assert "resistor, capacitor, diode" in wyolo_txt

    assert 'Pipeline("PcbComponentsInferencePipeline")' in wpipe_txt
    assert "classes_filter=['resistor', 'capacitor']" in wpipe_txt
    assert 'model_path="best.pt"' in wpipe_txt

    assert 'YOLO("best.pt")' in ultra_txt
    assert "result.boxes.cls" in ultra_txt


def test_generate_inference_examples_classify_dir(tmp_path):
    """Validate classification directory class discovery and top1 probs inference template."""
    cls_root = tmp_path / "cls_data"
    (cls_root / "train" / "blue").mkdir(parents=True)
    (cls_root / "train" / "red").mkdir(parents=True)

    cfg = SimpleNamespace(
        style="classify",
        train=SimpleNamespace(data=str(cls_root), imgsz=224, task="classify"),
        sweeper=SimpleNamespace(study_name="color_balls"),
    )

    written = generate_inference_examples(str(tmp_path), cfg)
    assert len(written) == 3

    ultra_txt = (tmp_path / "extras" / "inference_examples" / "infer_ultralytics.py").read_text(encoding="utf-8")
    assert "result.probs.top1" in ultra_txt
    assert "imgsz=224" in ultra_txt
    assert "blue, red" in ultra_txt
