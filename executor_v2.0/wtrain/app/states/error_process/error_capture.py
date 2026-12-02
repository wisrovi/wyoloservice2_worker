"""WPipe step for capturing, logging, and publishing runtime pipeline execution errors."""

from datetime import datetime
import os
from types import SimpleNamespace
from typing import Any, Dict
from loguru import logger
from wpipe import to_obj
from wpipe.decorators import step
from wredis.hash import RedisHashManager

ERROR_LOG_FOLDER = "/results/errors"
REDIS_PORT = int(os.getenv("REDIS_PORT", "23437"))
REDIS_HOST = os.getenv("CONTROL_HOST", "localhost")


def _extract_study_id(context: Any) -> str:
    """Resolve study identifier from pipeline context object or dictionary.

    Args:
        context (Any): Execution context state at time of exception.

    Returns:
        str: Extracted study ID or fallback study name.
    """
    ctx_dict: Dict[str, Any] = {}
    if isinstance(context, dict):
        ctx_dict = context
    elif isinstance(context, SimpleNamespace):
        ctx_dict = vars(context)

    user_cfg = ctx_dict.get("user_config")
    if isinstance(user_cfg, SimpleNamespace):
        user_cfg = vars(user_cfg)
    if isinstance(user_cfg, dict):
        if user_cfg.get("study_id"):
            return str(user_cfg["study_id"])
        sweeper = user_cfg.get("sweeper", {})
        if isinstance(sweeper, SimpleNamespace):
            sweeper = vars(sweeper)
        if isinstance(sweeper, dict) and sweeper.get("study_name"):
            return str(sweeper["study_name"])
    return str(os.getenv("STUDY_ID", "unknown"))


@step(name="error_capture", version="v1.1", tags=["error_capture"])
@to_obj
def error_capture(context: Any, error: Dict[str, Any]) -> Any:
    """Handle uncaught step exceptions, logging diagnostics and publishing to Redis.

    Args:
        context (Any): Execution context state at time of exception.
        error (Dict[str, Any]): Dictionary containing error details and traceback.

    Returns:
        Any: Unmodified context.
    """
    step_name = error.get("step_name", "unknown")
    err_msg = error.get("error_message", "Unknown execution error")
    logger.error("SYSTEM ALERT: EXECUTION ERROR DETECTED")
    logger.error(f"Failed Step: {step_name}")
    logger.error(f"File Path: {error.get('file_path')}")
    logger.error(f"Line Number: {error.get('line_number')}")
    logger.error(f"Error Message: {err_msg}")
    logger.error(f"Error Traceback: {error.get('error_traceback')}")

    try:
        study_id = _extract_study_id(context)
        now = datetime.now()
        error_key = f"wyolo:errors:{now.strftime('%y-%m-%d')}:{study_id}:{now.strftime('%H-%M')}"
        hm = RedisHashManager(host=REDIS_HOST, port=REDIS_PORT)
        hm.create_hash(
            error_key,
            "error",
            {
                "error": f"[{step_name}] {err_msg}",
                "step_name": str(step_name),
                "traceback": str(error.get("error_traceback", ""))[:4000],
            },
        )
    except Exception as redis_exc:
        logger.warning(f"Could not publish error diagnostic to Redis: {redis_exc}")

    return context
