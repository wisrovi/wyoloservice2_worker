# mypy: ignore-errors
# pylint: disable=all
# ruff: noqa
"""Unit tests for Worker Executor fitness auto-detection and AutoBatch resolution.

This module validates:
1. That worker train state gracefully falls back to appropriate fitness metric when
   'sweeper.fitness' is omitted from user config, inferring from style, task, or model.
2. That detect tasks map to metrics/mAP50-95(B).
3. That segment tasks map to metrics/mAP50-95(M).
4. That classify tasks map to metrics/accuracy_top1.
5. That batch parameter preserves explicit integer user inputs (e.g. batch=16, 32).
6. That omitted, -1, or 0 batch parameters resolve to AutoBatch fraction based on MAX_GPU.
"""

import os
import pytest


def resolve_worker_fitness(config: dict) -> str:
    """Helper implementing the fitness fallback resolution logic in train.py."""
    fitness = config.get("sweeper", {}).get("fitness")
    if not fitness:
        style = (
            config.get("style")
            or config.get("task")
            or (
                "segment"
                if "-seg" in str(config.get("model", "")).lower()
                else (
                    "classify"
                    if "-cls" in str(config.get("model", "")).lower()
                    else (
                        "pose"
                        if "-pose" in str(config.get("model", "")).lower()
                        else (
                            "obb"
                            if "-obb" in str(config.get("model", "")).lower()
                            else "detect"
                        )
                    )
                )
            )
        )
        fitness_map = {
            "detect": "metrics/mAP50-95(B)",
            "segment": "metrics/mAP50-95(M)",
            "classify": "metrics/accuracy_top1",
            "pose": "metrics/mAP50-95(P)",
            "obb": "metrics/mAP50-95(B)",
        }
        fitness = fitness_map.get(str(style).lower(), "metrics/mAP50-95(B)")
    return fitness


def resolve_worker_batch(request_config: dict, max_gpu_env: str = "100") -> float | int:
    """Helper implementing batch resolution logic in trainer_wrapper.py."""
    user_batch = request_config.get("train", {}).get("batch")
    if isinstance(user_batch, int) and user_batch > 0:
        return user_batch
    max_gpu = int(float(max_gpu_env))
    return max_gpu / 100


def test_resolve_worker_fitness_explicit_style():
    """Validates that explicit style keys in worker config auto-resolve correct fitness.

    This test checks that passing style: 'detect', 'segment', 'classify', 'pose'
    without an explicit 'sweeper.fitness' correctly yields the expected metric name.
    """
    assert resolve_worker_fitness({"style": "detect"}) == "metrics/mAP50-95(B)"
    assert resolve_worker_fitness({"style": "segment"}) == "metrics/mAP50-95(M)"
    assert resolve_worker_fitness({"style": "classify"}) == "metrics/accuracy_top1"
    assert resolve_worker_fitness({"style": "pose"}) == "metrics/mAP50-95(P)"


def test_resolve_worker_fitness_inferred_from_model():
    """Validates that worker infers fitness metric from model weights filename pattern.

    When neither style nor fitness is set, inspects model filename suffix.
    """
    assert resolve_worker_fitness({"model": "yolo11n-seg.pt"}) == "metrics/mAP50-95(M)"
    assert resolve_worker_fitness({"model": "yolov8n-cls.pt"}) == "metrics/accuracy_top1"
    assert resolve_worker_fitness({"model": "yolo11s-pose.pt"}) == "metrics/mAP50-95(P)"
    assert resolve_worker_fitness({"model": "yolo11n.pt"}) == "metrics/mAP50-95(B)"


def test_resolve_worker_fitness_preserves_explicit_user_fitness():
    """Validates that if user provides an explicit sweeper.fitness, it is preserved unchanged.

    Ensures custom metrics like val/loss are not overridden by task auto-mapping.
    """
    cfg = {"style": "detect", "sweeper": {"fitness": "val/loss"}}
    assert resolve_worker_fitness(cfg) == "val/loss"


def test_resolve_worker_batch_autobatch_fallback():
    """Validates that omitted, negative, or zero batch defaults to AutoBatch fraction.

    This test checks that when train.batch is -1 or omitted, the batch resolves
    to MAX_GPU / 100 (e.g. 60% VRAM -> 0.60).
    """
    # Case 1: Batch omitted
    cfg1 = {"train": {"epochs": 10}}
    assert resolve_worker_batch(cfg1, max_gpu_env="60") == 0.60

    # Case 2: Batch is -1
    cfg2 = {"train": {"batch": -1}}
    assert resolve_worker_batch(cfg2, max_gpu_env="80") == 0.80


def test_resolve_worker_batch_preserves_explicit_integer_batch():
    """Validates that explicit positive integer batch sizes are preserved.

    When a researcher specifically requires batch: 16 or 32 for repeatability,
    the system respects the explicit value rather than forcing AutoBatch.
    """
    cfg = {"train": {"batch": 16}}
    assert resolve_worker_batch(cfg, max_gpu_env="60") == 16


def test_config_yaml_redis_port_default():
    """Validates that the base worker config.yaml points to Redis server port 23437.

    Previously config.yaml defaulted REDIS_PORT to 23438 (the HTTP Redis Commander UI port),
    which caused standalone worker fallback connections to fail with invalid RESP errors.
    """
    import yaml

    cfg_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "executor_v2.0",
        "wtrain",
        "app",
        "config",
        "config.yaml",
    )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        base_cfg = yaml.safe_load(fh)
    assert int(base_cfg["redis"]["REDIS_PORT"]) == 23437


def test_mount_cifs_masks_password_and_configures_dvc_minio():
    """Validates mount-cifs.sh security hardening and DVC MinIO endpoint configuration.

    Ensures:
    1. Plaintext CIFS_PASS is never echoed in the startup banner (uses ********).
    2. DVC remote header matches [remote "minio"] (referenced by core.remote = minio).
    3. Real mount table (/proc/mounts) is checked before touch-probing the local directory.
    """
    script_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "executor_v2.0",
        "wtrain",
        "docker",
        "mount-cifs.sh",
    )
    with open(script_path, "r", encoding="utf-8") as fh:
        content = fh.read()

    assert 'printf \'%-26s\' "$CIFS_PASS"' not in content
    assert "********" in content
    assert '[remote "minio"]' in content
    assert "/proc/mounts" in content


def test_get_complete_config_preserves_user_task_id(tmp_path, monkeypatch):
    """Validates that get_complete_config preserves user-supplied task_id instead of overwriting it.

    Previously config_manager.py hardcoded final_config['task_id'] = 'test_training_001',
    causing task-scoped YAML files and telemetry keys to collide across concurrent trials.
    """
    import importlib.util
    import yaml

    mod_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "utils",
            "config_manager.py",
        )
    )
    spec = importlib.util.spec_from_file_location("worker_config_manager", mod_path)
    config_manager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_manager)

    fake_base = {
        "task_id": "base_default_id",
        "tempfile": str(tmp_path / "tmp_cfg"),
        "train": {"epochs": 3},
    }
    monkeypatch.setattr(config_manager, "read_base_config", lambda: dict(fake_base))
    real_makedirs = os.makedirs
    monkeypatch.setattr(
        os,
        "makedirs",
        lambda p, exist_ok=True: real_makedirs(p, exist_ok=exist_ok)
        if str(p).startswith(str(tmp_path))
        else None,
    )

    user_yaml = tmp_path / "user_req.yaml"
    user_yaml.write_text(
        yaml.safe_dump({"task_id": "trial_abc_999", "train": {"epochs": 5}}),
        encoding="utf-8",
    )

    merged, out_path = config_manager.get_complete_config(str(user_yaml))
    assert merged["task_id"] == "trial_abc_999"
    assert out_path.endswith("trial_abc_999.yaml")


def test_error_capture_extracts_study_id():
    """Validates _extract_study_id resolution from dict and SimpleNamespace contexts.

    Checks that error_capture resolves study_id first from user_config.study_id,
    then falls back to user_config.sweeper.study_name, ensuring Redis wyolo:errors:* keys
    are accurately indexed for Cluster Control Diagnostics.
    """
    import importlib.util
    from types import SimpleNamespace

    mod_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "states",
            "error_process",
            "error_capture.py",
        )
    )
    spec = importlib.util.spec_from_file_location("worker_error_capture", mod_path)
    error_capture_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(error_capture_mod)

    ctx1 = {"user_config": {"study_id": "study-uuid-123"}}
    assert error_capture_mod._extract_study_id(ctx1) == "study-uuid-123"

    ctx2 = SimpleNamespace(
        user_config=SimpleNamespace(sweeper=SimpleNamespace(study_name="sweep-alpha"))
    )
    assert error_capture_mod._extract_study_id(ctx2) == "sweep-alpha"


def test_config_manager_honors_explicit_mlflow_and_s3_env_vars(tmp_path, monkeypatch):
    """Validates that get_base_config honors explicit MLFLOW_TRACKING_URI, MLFLOW_S3_ENDPOINT_URL, and AWS keys.

    Ensures explicit S3/MLflow environment variables are never overwritten by CIFS_USER, CIFS_PASS,
    or hardcoded localhost ports from config.yaml.
    """
    import builtins
    import importlib.util
    import yaml

    mod_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "utils",
            "config_manager.py",
        )
    )
    spec = importlib.util.spec_from_file_location("worker_config_manager_env", mod_path)
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)

    cfg_dir = tmp_path / "cfg_out"
    cfg_dir.mkdir(parents=True)
    app_cfg = tmp_path / "base_cfg.yaml"
    app_cfg.write_text(
        yaml.safe_dump(
            {
                "mlflow": {"MLFLOW_TRACKING_URI": "http://localhost:23435"},
                "minio": {"MINIO_ENDPOINT": "http://localhost:23439", "MINIO_ID": "mlflow", "MINIO_SECRET_KEY": "old"},
                "dvc": {"MINIO_ENDPOINT": "http://localhost:23439"},
                "redis": {"REDIS_HOST": "localhost", "REDIS_PORT": 23437},
            }
        ),
        encoding="utf-8",
    )

    real_open = builtins.open
    real_exists = os.path.exists

    def fake_exists(p):
        if p == "/app/config/config.yaml":
            return True
        return real_exists(p)

    def fake_open(p, mode="r", *args, **kwargs):
        if p == "/app/config/config.yaml":
            return real_open(app_cfg, mode, *args, **kwargs)
        if p == "/config/final_config.yaml":
            return real_open(cfg_dir / "final_config.yaml", mode, *args, **kwargs)
        return real_open(p, mode, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", lambda *_a, **_kw: None)
    monkeypatch.setattr(os.path, "exists", fake_exists)
    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(cm.mlflow, "set_tracking_uri", lambda _u: None)

    monkeypatch.setenv("CONTROL_HOST", "192.168.10.252")
    monkeypatch.setenv("CIFS_USER", "<samba_user>")
    monkeypatch.setenv("CIFS_PASS", "<samba_pass>")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow-k8s.svc:30435")
    monkeypatch.setenv("MLFLOW_S3_ENDPOINT_URL", "http://minio-k8s.svc:30439")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<s3_access_key>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<s3_secret_key>")
    monkeypatch.setenv("REDIS_HOST", "redis-k8s.svc")
    monkeypatch.setenv("REDIS_PORT", "6379")

    cm.get_base_config()
    saved = yaml.safe_load((cfg_dir / "final_config.yaml").read_text(encoding="utf-8"))

    assert saved["mlflow"]["MLFLOW_TRACKING_URI"] == "http://mlflow-k8s.svc:30435"
    assert saved["minio"]["MINIO_ENDPOINT"] == "http://minio-k8s.svc:30439"
    assert saved["minio"]["MINIO_ID"] == "<s3_access_key>"
    assert saved["minio"]["MINIO_SECRET_KEY"] == "<s3_secret_key>"
    assert saved["redis"]["REDIS_HOST"] == "redis-k8s.svc"
    assert saved["redis"]["REDIS_PORT"] == 6379
    assert os.environ["AWS_ACCESS_KEY_ID"] == "<s3_access_key>"
    assert os.environ["MLFLOW_S3_ENDPOINT_URL"] == "http://minio-k8s.svc:30439"


def test_publish_results_and_error_capture_dynamic_redis_and_second_keys(monkeypatch):
    """Validates call-time REDIS_HOST/REDIS_PORT resolution and %H-%M-%S + task_id[:8] Redis keys.

    Also verifies executor timeout default (56160s) and __VERSION__ == '2.2.49' in main.py.
    """
    import importlib.util
    import re

    pub_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "states",
            "publish_results",
            "publish_results.py",
        )
    )
    spec_pub = importlib.util.spec_from_file_location("worker_publish_results", pub_path)
    pub_mod = importlib.util.module_from_spec(spec_pub)
    spec_pub.loader.exec_module(pub_mod)

    err_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "states",
            "error_process",
            "error_capture.py",
        )
    )
    spec_err = importlib.util.spec_from_file_location("worker_error_capture_v2", err_path)
    err_mod = importlib.util.module_from_spec(spec_err)
    spec_err.loader.exec_module(err_mod)

    monkeypatch.setenv("REDIS_HOST", "10.99.0.12")
    monkeypatch.setenv("REDIS_PORT", "26379")
    assert pub_mod._resolve_redis_endpoint() == ("10.99.0.12", 26379)
    assert err_mod._resolve_redis_endpoint() == ("10.99.0.12", 26379)

    r_key = pub_mod._make_key("wyolo:results", {"study_id": "study-77", "task_id": "abcdef1234567890"})
    assert re.match(r"^wyolo:results:\d{2}-\d{2}-\d{2}:study-77:\d{2}-\d{2}-\d{2}:abcdef12$", r_key)

    e_key = err_mod._build_error_redis_key({"user_config": {"study_id": "study-77", "task_id": "9876543210fedcba"}})
    assert re.match(r"^wyolo:errors:\d{2}-\d{2}-\d{2}:study-77:\d{2}-\d{2}-\d{2}:98765432$", e_key)

    main_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "executor_v2.0", "wtrain", "app", "main.py")
    )
    main_src = open(main_path, encoding="utf-8").read()
    assert '__VERSION__ = "2.2.49"' in main_src
    assert 'os.getenv("EXECUTOR_TIMEOUT_SECONDS", "56160")' in main_src

    train_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "executor_v2.0",
            "wtrain",
            "app",
            "states",
            "train",
            "train.py",
        )
    )
    train_src = open(train_path, encoding="utf-8").read()
    assert "resolve_trial_number" in train_src
    assert 'os.getenv("TRIAL_ID"' in train_src
