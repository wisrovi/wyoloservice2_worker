"""Standalone NeuralForge AI HTML report builder."""

import html
import os
from typing import Dict, List, Tuple


def build_html_report(
    output_path: str,
    study_name: str,
    task_style: str,
    model_name: str,
    fitness: float,
    conclusion: str,
    metrics_rows: List[Tuple[str, str]],
    xai_entries: List[Dict[str, str]],
    extras_entries: List[Dict[str, str]],
    hyperparam_rows: List[Dict[str, str]],
) -> str:
    """Render a self-contained NeuralForge AI HTML training report.

    Args:
        output_path (str): Destination HTML file path.
        study_name (str): Study or experiment name.
        task_style (str): Task type (detect, classify, segment).
        model_name (str): Model weights identifier.
        fitness (float): Final model fitness score.
        conclusion (str): Global study conclusion text.
        metrics_rows (List[Tuple[str, str]]): Key-value metric pairs.
        xai_entries (List[Dict[str, str]]): XAI heatmap descriptions.
        extras_entries (List[Dict[str, str]]): Extras appendix summaries.
        hyperparam_rows (List[Dict[str, str]]): Hyperparameter suggestions.

    Returns:
        str: Written HTML file path.
    """
    metrics_html = "".join(
        f"<tr><td>{html.escape(k)}</td><td><strong>{html.escape(v)}</strong></td></tr>"
        for k, v in metrics_rows
    )
    xai_html = "".join(
        f"<div class='card'><h3>{html.escape(item.get('title', 'XAI'))}</h3>"
        f"<p>{html.escape(item.get('explanation', ''))}</p></div>"
        for item in xai_entries
    )
    extras_html = "".join(
        f"<div class='card'><h3>Appendix: {html.escape(item.get('folder', ''))}</h3>"
        f"<p>{html.escape(item.get('summary', ''))}</p></div>"
        for item in extras_entries
    )
    hp_html = "".join(
        f"<tr><td>{html.escape(r['parameter'])}</td>"
        f"<td>{html.escape(r['current'])}</td>"
        f"<td>{html.escape(r['suggested'])}</td>"
        f"<td>{html.escape(r['rationale'])}</td></tr>"
        for r in hyperparam_rows
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>NeuralForge AI - {html.escape(study_name)}</title>
<style>
  body {{ font-family: Inter, Segoe UI, sans-serif; background: #F8FAFC; color: #334155; margin: 0; padding: 32px; }}
  .header {{ background: #0F172A; color: #F8FAFC; padding: 24px 32px; border-radius: 12px; border-bottom: 4px solid #00F2FE; }}
  .header h1 {{ margin: 0 0 8px 0; color: #FFFFFF; }}
  .badge {{ display: inline-block; background: #3B82F6; color: #FFFFFF; padding: 4px 10px; border-radius: 6px; font-size: 12px; margin-right: 8px; }}
  h2 {{ color: #0F172A; border-left: 4px solid #3B82F6; padding-left: 10px; margin-top: 28px; }}
  table {{ width: 100%; border-collapse: collapse; background: #FFFFFF; margin-top: 12px; }}
  th {{ background: #0F172A; color: #FFFFFF; text-align: left; padding: 10px; font-size: 13px; }}
  td {{ padding: 9px 10px; border-bottom: 1px solid #E2E8F0; font-size: 13px; }}
  .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px 18px; margin: 10px 0; }}
</style>
</head>
<body>
  <div class="header">
    <h1>NeuralForge AI — Technical Training Report</h1>
    <span class="badge">Study: {html.escape(study_name)}</span>
    <span class="badge">Task: {html.escape(task_style)}</span>
    <span class="badge">Model: {html.escape(model_name)}</span>
    <span class="badge">Fitness: {fitness:.4f}</span>
  </div>
  <h2>Executive Summary &amp; Conclusions</h2>
  <div class="card"><p>{html.escape(conclusion)}</p></div>
  <h2>Primary Metrics</h2>
  <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metrics_html}</tbody></table>
  <h2>Explained XAI Heatmaps</h2>
  {xai_html or '<p>No XAI heatmaps available.</p>'}
  <h2>Hyperparameter Recommendations (config_train.yaml)</h2>
  <table><thead><tr><th>Parameter</th><th>Current</th><th>Suggested</th><th>Rationale</th></tr></thead><tbody>{hp_html}</tbody></table>
  <h2>Appendices: Extras Analysis</h2>
  {extras_html or '<p>No extras directories available.</p>'}
</body>
</html>"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(doc_html)
    return output_path
