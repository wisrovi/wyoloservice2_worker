"""Actionable final engineering conclusion and future-training decision matrix for Word/PDF reports."""

from typing import Any, Dict, List
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Pt, RGBColor

from utils.report_docx_helpers import add_section_heading, add_styled_table
from utils.report_polish import shade_annex_status


def add_cover_certification_badge(
    doc: Document,
    verdict: str,
    fitness: float,
    i18n: Dict[str, Any],
) -> None:
    """Insert a compact certification seal on the cover page before the first page break.

    Args:
        doc (Document): Target Word document.
        verdict (str): Production readiness verdict string.
        fitness (float): Final fitness metric.
        i18n (Dict[str, Any]): Localized string templates.
    """
    if not doc.paragraphs:
        return
    anchor = doc.paragraphs[0]
    seal_tpl = i18n.get(
        "cover_seal_tpl",
        "NEURALFORGE AI CERTIFIED • {verdict} • FITNESS {pct:.2f}% • AIR-GAPPED",
    )
    badge = anchor.insert_paragraph_before("")
    badge.alignment = WD_ALIGN_PARAGRAPH.CENTER
    badge.paragraph_format.space_before = Pt(0)
    badge.paragraph_format.space_after = Pt(6)
    p_pr = badge._p.get_or_add_pPr()
    p_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="0F172A"/>'))
    p_pr.append(parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="4" w:color="06B6D4"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="4" w:color="06B6D4"/>'
        f'</w:pBdr>'
    ))
    run = badge.add_run(seal_tpl.format(verdict=verdict, pct=fitness * 100.0))
    run.font.name, run.font.size, run.font.bold = "Calibri", Pt(9.5), True
    run.font.color.rgb = RGBColor(0xF8, 0xFA, 0xFC)


def append_final_action_plan(
    doc: Document,
    study_name: str,
    model_name: str,
    task_style: str,
    fitness: float,
    train_loss: float,
    val_loss: float,
    del_auc: float,
    epochs: int,
    i18n: Dict[str, Any],
) -> None:
    """Append an executive final conclusion and concrete decision roadmap for future trainings.

    Args:
        doc (Document): Target Word document.
        study_name (str): Study name identifier.
        model_name (str): Model weights name.
        task_style (str): Vision task type.
        fitness (float): Final fitness metric.
        train_loss (float): Final training loss.
        val_loss (float): Final validation loss.
        del_auc (float): Quantitative XAI deletion AUC score.
        epochs (int): Total epochs executed.
        i18n (Dict[str, Any]): Localized string templates.
    """
    gap = val_loss - train_loss
    add_section_heading(doc, i18n.get("final_plan_title", "Conclusión Final y Plan de Acción para Futuros Entrenamientos"), level=1)

    summary_tpl = i18n.get(
        "final_plan_intro",
        "Study '{study}' ({model}, {task}) reached fitness={fit:.2%} with gap={gap:+.4f}.",
    )
    doc.add_paragraph(
        summary_tpl.format(study=study_name, model=model_name, task=task_style, fit=fitness, gap=gap, epochs=epochs, del_auc=del_auc)
    )

    fit_prio = "ALTA" if fitness < 0.75 else "MEDIA"
    gap_prio = "ALTA" if gap > 0.50 else "MEDIA"
    xai_prio = "ALTA" if del_auc > 0.40 else "MEDIA"

    rows: List[List[str]] = [
        [
            i18n.get("fp_r1_area", "Pre-training preprocessing"),
            i18n.get("fp_r1_act", "Normalize contrast/exposure (CLAHE), remove blur, and crop ROI before training."),
            i18n.get("fp_r1_imp", "Reduces input noise and stabilizes initial gradients."),
            fit_prio,
        ],
        [
            i18n.get("fp_r2_area", "Contextos e iluminación"),
            i18n.get("fp_r2_act", "Integrar imágenes capturadas en otros entornos, ángulos y condiciones lumínicas reales."),
            i18n.get("fp_r2_imp", "Evita dependencia del entorno de laboratorio y mejora generalización."),
            gap_prio,
        ],
        [
            i18n.get("fp_r3_area", "Muestras de background"),
            i18n.get("fp_r3_act", "Incluir imágenes negativas puras (fondos sin objeto objetivo) en train y val."),
            i18n.get("fp_r3_imp", "Reduce falsos positivos en línea de producción."),
            xai_prio,
        ],
        [
            i18n.get("fp_r4_area", "Aumentado de datos"),
            i18n.get("fp_r4_act", "Aplicar mosaic, mixup, fliplr, rotación leve y variación HSV (tono/saturación/brillo)."),
            i18n.get("fp_r4_imp", "Afina la frontera entre clases difíciles y frena el sobreajuste."),
            gap_prio,
        ],
        [
            i18n.get("fp_r5_area", "Hiperparámetros clave"),
            i18n.get("fp_r5_act", "Variar lr0 (ej. 0.005), activar cos_lr=True, ajustar weight_decay y ampliar epochs."),
            i18n.get("fp_r5_imp", "Supera el estancamiento de aprendizaje (ver config_train.yaml)."),
            fit_prio,
        ],
        [
            i18n.get("fp_r6_area", "Capacidad del modelo"),
            i18n.get("fp_r6_act", "Comparar {model} frente a una variante mayor (yolo26s/m) o menor (yolo26n + INT8).").format(model=model_name),
            i18n.get("fp_r6_imp", "Equilibra precisión máxima vs latencia objetivo en GPU/Edge."),
            "MEDIA",
        ],
    ]
    tbl = add_styled_table(
        doc,
        i18n.get("final_plan_headers", ["Palanca de Mejora", "Acción Concreta Recomendada", "Impacto Esperado", "Prioridad"]),
        rows,
    )
    shade_annex_status(tbl, 3)
    doc.add_paragraph(i18n.get("final_plan_closing", "Decision roadmap generated automatically from MLflow telemetry."))
