"""Environment endpoint resolution helpers for MLflow, MinIO/S3, and Redis."""

import os
from typing import Any, Dict


def apply_runtime_endpoints(cfg: Dict[str, Any], base_config: Dict[str, Any]) -> None:
    """Resolve and inject MLflow, MinIO, DVC, and Redis endpoints into configuration.

    Args:
        cfg (Dict[str, Any]): Active loaded base configuration dictionary.
        base_config (Dict[str, Any]): Target merged configuration dictionary to update.
    """
    control_host = os.getenv("CONTROL_HOST", "localhost")

    explicit_mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if explicit_mlflow_uri:
        cfg.setdefault("mlflow", {})["MLFLOW_TRACKING_URI"] = explicit_mlflow_uri
    elif os.getenv("MLFLOW_PORT"):
        cfg.setdefault("mlflow", {})["MLFLOW_TRACKING_URI"] = (
            f"http://{control_host}:{os.getenv('MLFLOW_PORT')}"
        )
    elif "mlflow" in cfg and "MLFLOW_TRACKING_URI" in cfg["mlflow"]:
        cfg["mlflow"]["MLFLOW_TRACKING_URI"] = (
            cfg["mlflow"]["MLFLOW_TRACKING_URI"].replace("localhost", control_host)
        )
    else:
        cfg.setdefault("mlflow", {})["MLFLOW_TRACKING_URI"] = f"http://{control_host}:23438"

    explicit_s3_url = (
        os.getenv("MLFLOW_S3_ENDPOINT_URL") or os.getenv("MINIO_ENDPOINT") or ""
    ).strip()
    explicit_minio_port = os.getenv("MINIO_PORT", "").strip()
    if explicit_s3_url:
        resolved_minio = explicit_s3_url
    elif explicit_minio_port:
        resolved_minio = f"http://{control_host}:{explicit_minio_port}"
    elif "minio" in cfg and "MINIO_ENDPOINT" in cfg["minio"]:
        resolved_minio = cfg["minio"]["MINIO_ENDPOINT"].replace("localhost", control_host)
    else:
        resolved_minio = f"http://{control_host}:23439"

    if "minio" in cfg or explicit_s3_url or explicit_minio_port:
        cfg.setdefault("minio", {})["MINIO_ENDPOINT"] = resolved_minio

    if "redis" in cfg:
        cfg["redis"]["REDIS_HOST"] = os.getenv("REDIS_HOST") or control_host
        if os.getenv("REDIS_PORT"):
            cfg["redis"]["REDIS_PORT"] = int(os.getenv("REDIS_PORT", "23437"))

    if "mlflow" in cfg and "MLFLOW_TRACKING_URI" in cfg["mlflow"]:
        os.environ["MLFLOW_TRACKING_URI"] = cfg["mlflow"]["MLFLOW_TRACKING_URI"]
        os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "true"

    base_config.update(cfg)
    _apply_storage_credentials(base_config, resolved_minio)


def _apply_storage_credentials(base_config: Dict[str, Any], resolved_minio: str) -> None:
    """Populate MinIO and DVC credentials in config and process environment.

    Args:
        base_config (Dict[str, Any]): Merged base configuration dictionary.
        resolved_minio (str): Resolved MinIO S3 endpoint URL.
    """
    minio_id = (
        os.getenv("AWS_ACCESS_KEY_ID")
        or os.getenv("MINIO_ID")
        or os.getenv("MINIO_ACCESS_KEY")
        or os.getenv("CIFS_USER")
        or "mlflow"
    )
    minio_key = (
        os.getenv("AWS_SECRET_ACCESS_KEY")
        or os.getenv("MINIO_SECRET_KEY")
        or os.getenv("CIFS_PASS")
        or "wyoloservice"
    )
    if "minio" in base_config:
        resolved_id = (
            os.getenv("AWS_ACCESS_KEY_ID")
            or os.getenv("MINIO_ID")
            or os.getenv("MINIO_ACCESS_KEY")
            or os.getenv("CIFS_USER")
            or base_config["minio"].get("MINIO_ID", "mlflow")
        )
        resolved_key = (
            os.getenv("AWS_SECRET_ACCESS_KEY")
            or os.getenv("MINIO_SECRET_KEY")
            or os.getenv("CIFS_PASS")
            or base_config["minio"].get("MINIO_SECRET_KEY", "wyoloservice")
        )
        base_config["minio"]["MINIO_ID"] = resolved_id
        base_config["minio"]["MINIO_SECRET_KEY"] = resolved_key
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = base_config["minio"]["MINIO_ENDPOINT"]
        os.environ["AWS_ACCESS_KEY_ID"] = resolved_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = resolved_key
        os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

    if "dvc" in base_config:
        base_config["dvc"]["MINIO_ENDPOINT"] = resolved_minio
        base_config["dvc"]["MINIO_ID"] = minio_id
        base_config["dvc"]["MINIO_SECRET_KEY"] = minio_key
