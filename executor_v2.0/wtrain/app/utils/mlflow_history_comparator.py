"""Multi-run MLflow historical comparator and best-run delta table builder."""

from datetime import datetime
import json
import os
from typing import Any, Dict, List, Tuple
import urllib.error
import urllib.request

from utils.report_docx_helpers import add_styled_table


def fetch_mlflow_experiment_runs(study_name: str, max_results: int = 12) -> List[Dict[str, Any]]:
    """Query MLflow REST API for recent runs belonging to an experiment name.

    Args:
        study_name (str): Experiment/study name in MLflow.
        max_results (int): Maximum number of runs to retrieve.

    Returns:
        List[Dict[str, Any]]: Raw MLflow run dictionaries.
    """
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://192.168.10.252:23435").rstrip("/")
    try:
        exp_req = urllib.request.Request(f"{mlflow_uri}/api/2.0/mlflow/experiments/get-by-name?experiment_name={study_name}")
        with urllib.request.urlopen(exp_req, timeout=3) as resp:
            exp_id = json.loads(resp.read().decode("utf-8")).get("experiment", {}).get("experiment_id")
        if not exp_id:
            return []
        payload = json.dumps({"experiment_ids": [str(exp_id)], "max_results": max_results}).encode("utf-8")
        run_req = urllib.request.Request(
            f"{mlflow_uri}/api/2.0/mlflow/runs/search",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(run_req, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8")).get("runs", [])
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []


def _extract_run_summary(run: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized fitness, val_loss, and timestamp from an MLflow run object."""
    info = run.get("info", {})
    rid = str(info.get("run_id", ""))
    ts_ms = int(info.get("start_time", 0) or 0)
    date_str = datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d %H:%M") if ts_ms > 0 else "N/A"
    metrics = {m["key"]: float(m["value"]) for m in run.get("data", {}).get("metrics", []) if "value" in m}
    fit = metrics.get("metrics/accuracy_top1", metrics.get("metrics/mAP50(B)", metrics.get("metrics/mAP50B")))
    v_loss = metrics.get("val/loss", metrics.get("val/box_loss"))
    return {"run_id": rid, "date": date_str, "fitness": fit, "val_loss": v_loss}


def build_multi_run_rows(
    runs: List[Dict[str, Any]],
    current_run_id: str,
    current_fitness: float,
) -> Tuple[List[List[str]], Dict[str, Any]]:
    """Build comparison rows across MLflow runs and compute delta against best historical run.

    Args:
        runs (List[Dict[str, Any]]): Raw MLflow runs list.
        current_run_id (str): Active run UUID.
        current_fitness (float): Active run fitness metric.

    Returns:
        Tuple[List[List[str]], Dict[str, Any]]: (table_rows, best_historical_summary).
    """
    parsed = [_extract_run_summary(r) for r in runs]
    comparable = [r for r in parsed if r["run_id"] and r["fitness"] is not None]
    prior = [r for r in comparable if r["run_id"] != current_run_id]
    best_hist = max(prior, key=lambda r: float(r["fitness"])) if prior else {}

    selected = comparable[:5]
    if best_hist and all(r["run_id"] != best_hist["run_id"] for r in selected):
        selected.append(best_hist)

    rows: List[List[str]] = []
    for r in selected:
        fit_val = float(r["fitness"])
        delta_pp = (current_fitness - fit_val) * 100.0
        is_cur = r["run_id"] == current_run_id
        is_best = bool(best_hist and r["run_id"] == best_hist.get("run_id"))
        role = "ACTUAL" if is_cur else ("MEJOR HISTÓRICO" if is_best else "HISTÓRICO")
        v_str = f"{float(r['val_loss']):.4f}" if r["val_loss"] is not None else "N/A"
        d_str = "0.00 pp" if is_cur else f"{delta_pp:+.2f} pp"
        rows.append([r["run_id"][:8], r["date"], f"{fit_val:.4f}", v_str, d_str, role])

    if not rows:
        rows.append([current_run_id[:8] or "current", "N/A", f"{current_fitness:.4f}", "N/A", "0.00 pp", "ACTUAL"])
    return rows, best_hist


def append_multi_run_comparison(
    doc: Any,
    study_name: str,
    current_run_id: str,
    fitness: float,
    i18n: Dict[str, Any],
    shade_fn: Any,
) -> None:
    """Append a multi-run comparative table and best-run delta summary to the report.

    Args:
        doc (Any): Target Word document.
        study_name (str): Study name identifier.
        current_run_id (str): Current MLflow run UUID.
        fitness (float): Current fitness score.
        i18n (Dict[str, Any]): Localized template strings.
        shade_fn (Any): Cell status shading helper.
    """
    runs = fetch_mlflow_experiment_runs(study_name)
    rows, best_hist = build_multi_run_rows(runs, current_run_id, fitness)
    headers = i18n.get("multi_run_headers", ["Run MLflow", "Date", "Fitness", "Val Loss", "Delta vs Current", "Role"])
    tbl = add_styled_table(doc, headers, rows)
    if tbl is not None:
        shade_fn(tbl, 5)
    if best_hist:
        best_fit = float(best_hist["fitness"])
        delta_best = (fitness - best_fit) * 100.0
        note = i18n.get(
            "multi_run_note",
            "Delta vs best historical run ({rid}): {best:.4f} -> {cur:.4f} ({delta:+.2f} pp).",
        ).format(rid=str(best_hist["run_id"])[:8], best=best_fit, cur=fitness, delta=delta_best)
    else:
        note = i18n.get("multi_run_baseline", "Baseline established in current run (no prior historical run found).")
    doc.add_paragraph(note)
