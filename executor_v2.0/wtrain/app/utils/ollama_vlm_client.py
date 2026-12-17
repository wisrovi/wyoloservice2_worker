"""Local offline Ollama VLM client with deterministic metric-based fallback."""

import base64
import json
import os
from typing import Any, Dict, Optional
import urllib.error
import urllib.request


def _encode_image_b64(image_path: str) -> Optional[str]:
    """Read an image file and encode it as base64 string.

    Args:
        image_path (str): Path to local image file.

    Returns:
        Optional[str]: Base64 encoded string, or None on read failure.
    """
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        with open(image_path, "rb") as fh:
            return base64.b64encode(fh.read()).decode("ascii")
    except OSError:
        return None


def _is_valid_ollama_text(text: str, prompt: str) -> bool:
    """Validate Ollama output to reject prompt echoes or malformed coordinate lines.

    Args:
        text (str): Raw text returned by Ollama.
        prompt (str): Input prompt sent to Ollama.

    Returns:
        bool: True if text is a meaningful natural-language response.
    """
    cleaned = text.strip()
    if len(cleaned) < 25:
        return False
    bad_markers = ("1. Loss (train)", "# (", "arquitecto de IA")
    if any(marker in cleaned for marker in bad_markers):
        return False
    return cleaned[:35].lower() != prompt.strip()[:35].lower()


def describe_image_with_vlm(
    image_path: str,
    prompt: str,
    fallback_text: str,
    timeout_seconds: int = 25,
) -> str:
    """Query local Ollama VLM for image interpretation, falling back cleanly if unavailable.

    Args:
        image_path (str): Path to image file (PNG/JPG).
        prompt (str): Instruction prompt for the VLM.
        fallback_text (str): Deterministic fallback explanation when VLM is offline.
        timeout_seconds (int): HTTP request timeout in seconds.

    Returns:
        str: Natural-language explanation of the image.
    """
    ollama_url = os.getenv(
        "OLLAMA_URL", "http://ollama-svc.train-service.svc.cluster.local:11434"
    ).rstrip("/")
    model_name = os.getenv("OLLAMA_MODEL", "moondream").strip() or "moondream"
    encoded = _encode_image_b64(image_path)
    if not encoded:
        return fallback_text

    payload: Dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "images": [encoded],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 180},
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            text = str(parsed.get("response", "")).strip()
            return text if _is_valid_ollama_text(text, prompt) else fallback_text
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return fallback_text


def summarize_study_with_llm(
    prompt: str,
    fallback_text: str,
    timeout_seconds: int = 25,
) -> str:
    """Query local Ollama text generation for global conclusions, with deterministic fallback.

    Args:
        prompt (str): Analytical summary prompt containing study metrics.
        fallback_text (str): Deterministic conclusion when Ollama is unavailable.
        timeout_seconds (int): HTTP request timeout in seconds.

    Returns:
        str: Analytical conclusion text.
    """
    ollama_url = os.getenv(
        "OLLAMA_URL", "http://ollama-svc.train-service.svc.cluster.local:11434"
    ).rstrip("/")
    model_name = os.getenv("OLLAMA_MODEL", "moondream").strip() or "moondream"

    payload: Dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 260},
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            text = str(parsed.get("response", "")).strip()
            return text if _is_valid_ollama_text(text, prompt) else fallback_text
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return fallback_text
