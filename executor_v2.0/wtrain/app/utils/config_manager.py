"""Configuration loading, validation, and hierarchical merging utilities for wtrain."""

from copy import deepcopy
import os
from typing import Any, Dict, Tuple
import mlflow
import yaml

from utils.env_resolver import apply_runtime_endpoints


def get_user_config(
    user_config_file: str = "/wyolo/control_server/datasets/clasification/colorball.v8i.multiclass/config_train.yaml",
) -> Tuple[str, Dict[str, Any]]:
    """Validate existence of user training configuration and export artifact copy.

    Args:
        user_config_file (str): Filesystem path to source user YAML config.

    Returns:
        Tuple[str, Dict[str, Any]]: Tuple containing file path and parsed config dict.

    Raises:
        FileNotFoundError: If configuration file does not exist.
    """
    if not os.path.exists(user_config_file):
        raise FileNotFoundError(f"Configuration file not found: {user_config_file}")

    with open(user_config_file, "r", encoding="utf-8") as f:
        user_config_train_data = yaml.safe_load(f)

    artifacts_dir = "/wyolo/worker/train_service_results/training_artifacts"
    os.makedirs(artifacts_dir, exist_ok=True)
    config_export_dir = "/wyolo/worker/train_service_results/config"
    os.makedirs(config_export_dir, exist_ok=True)

    for target_yaml in (
        os.path.join(artifacts_dir, "user_config_train.yaml"),
        os.path.join(config_export_dir, "train_config.yaml"),
    ):
        with open(target_yaml, "w", encoding="utf-8") as file:
            yaml.dump(
                user_config_train_data,
                file,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

    return user_config_file, user_config_train_data


def read_user_config(task_data: Dict[str, Any]) -> Dict[str, Any]:
    """Parse YAML file defined under 'config_path' in task data.

    Args:
        task_data (Dict[str, Any]): Dictionary containing 'config_path' string.

    Returns:
        Dict[str, Any]: Parsed configuration mapping.

    Raises:
        ValueError: If config path is missing or invalid.
    """
    if not isinstance(task_data, dict) or "config_path" not in task_data:
        raise ValueError("Invalid task_data dictionary or missing config_path key")

    config_path = task_data["config_path"]
    with open(config_path, "r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}

    user_config.pop("defaults", None)
    return user_config


def merge_configs(default_config: Dict[str, Any], user_config: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge base and user configs, giving precedence to user keys.

    Args:
        default_config (Dict[str, Any]): Base fallback configuration.
        user_config (Dict[str, Any]): User-defined overrides.

    Returns:
        Dict[str, Any]: Consolidated configuration dictionary.
    """
    final_config = deepcopy(default_config)
    for key, value in user_config.items():
        if (
            isinstance(value, dict)
            and key in final_config
            and isinstance(final_config[key], dict)
        ):
            final_config[key] = merge_configs(final_config[key], value)
        else:
            final_config[key] = deepcopy(value)
    return final_config


def get_base_config() -> None:
    """Load default base configuration honoring explicit MLflow, MinIO/S3, and Redis env vars."""
    base_config: Dict[str, Any] = {}
    os.makedirs("/config", exist_ok=True)
    config_yaml_path = "/app/config/config.yaml"
    if os.path.exists(config_yaml_path):
        with open(config_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    apply_runtime_endpoints(cfg, base_config)
    if "mlflow" in cfg and "MLFLOW_TRACKING_URI" in cfg["mlflow"]:
        mlflow.set_tracking_uri(cfg["mlflow"]["MLFLOW_TRACKING_URI"])

    with open("/config/final_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(base_config, f, default_flow_style=False)


def read_base_config() -> Dict[str, Any]:
    """Generate final base config and return loaded dictionary.

    Returns:
        Dict[str, Any]: Parsed base configuration dictionary.
    """
    get_base_config()
    return read_user_config({"config_path": "/config/final_config.yaml"})


def get_complete_config(user_config: str) -> Tuple[Dict[str, Any], str]:
    """Merge base configuration and user YAML configuration into active execution config.

    Args:
        user_config (str): Path to user configuration YAML.

    Returns:
        Tuple[Dict[str, Any], str]: Merged dictionary and resolved execution YAML path.
    """
    os.makedirs("/config", exist_ok=True)
    user_dict = read_user_config({"config_path": user_config})
    base_config = read_base_config()

    final_config = merge_configs(default_config=base_config, user_config=user_dict)
    final_config["config_path"] = user_config
    resolved_task_id = (
        user_dict.get("task_id")
        or os.getenv("TASK_ID")
        or base_config.get("task_id", "default_task")
    )
    final_config["task_id"] = str(resolved_task_id)

    tempfile_dir = final_config.get("tempfile", "/tmp")
    os.makedirs(tempfile_dir, exist_ok=True)
    config_path = f"{tempfile_dir}/{final_config['task_id']}.yaml"

    final_config["config_path"] = config_path
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(final_config, f, default_flow_style=False)

    return final_config, config_path
