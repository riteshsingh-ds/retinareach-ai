"""Professional PDF report generation for RetinaReach using ReportLab."""
import io
import tempfile
from datetime import datetime
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    MEDICAL_DISCLAIMER,
    PROJECT_FULL_TITLE,
    PROJECT_NAME,
)


def _save_temp_image(img_source) -> str | None:
    if img_source is None:
        return None
    try:
        if isinstance(img_source, (str, Path)) and Path(img_source).exists():
            return str(img_source)
        if isinstance(img_source, (bytes, bytearray)):
            im = Image.open(io.BytesIO(img_source)).convert("RGB")
        else:
            im = Image.fromarray(img_source).convert("RGB")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        im.save(tmp.name, format="PNG")
        return tmp.name
    except Exception:
        return None


def generate_screening_pdf(
    patient_ref_id: str,
    camp_name: str,
    screening_date: str,
    eye_results: list[dict],
) -> bytes:
    """Generate a single-eye or bilateral (OD + OS) screening report PDF as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RRTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "RRSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#0D9488"),
        spaceAfter=8,
    )
    sec_style = ParagraphStyle(
        "RRSec",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0369A1"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "RRBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    disc_style = ParagraphStyle(
        "RRDisc",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#991B1B"),
    )

    elements = []
    elements.append(Paragraph(f"{PROJECT_NAME} — {PROJECT_FULL_TITLE}", title_style))
    elements.append(
        Paragraph(
            f"{INSTITUTION_NAME} | {INSTITUTION_LOCATION} | Developer: {DEVELOPER_NAME} ({DEVELOPER_COURSE}, {DEVELOPER_GRADUATION})",
            sub_style,
        )
    )

    meta_table = Table(
        [
            ["Patient Reference ID", patient_ref_id, "Screening Date", screening_date],
            ["Camp / Session", camp_name, "Report Generated", datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")],
        ],
        colWidths=[38 * mm, 52 * mm, 35 * mm, 48 * mm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 8))

    for eye in eye_results:
        side_label = "Right Eye (OD)" if eye.get("eye_side") == "OD" else "Left Eye (OS)"
        elements.append(Paragraph(f"Eye Assessment: {side_label}", sec_style))

        q_state = eye.get("quality_state", "Unknown")
        pred = eye.get("prediction")
        rows = [
            ["Screening ID", eye.get("screening_id", "N/A")],
            ["Image Quality Status", q_state],
        ]
        if pred:
            rows.extend(
                [
                    ["Predicted DR Category", f"Class {pred['predicted_class']}: {pred['predicted_label']}"],
                    ["Model Confidence", f"{pred['confidence_pct']:.2f}% (Not diagnostic certainty)"],
                    ["Model Version / Time", f"{pred.get('model_type', 'efficientnet')} v{pred.get('model_version', '1.0.0')} ({pred.get('inference_time_ms', 0)} ms)"],
                    ["Priority / Referral", pred["severity_badge"]],
                    ["Referral Guidance", Paragraph(pred["referral_guidance"], body_style)],
                ]
            )
        else:
            rows.append(["Screening Outcome", "No automated prediction — manual professional assessment required."])

        tbl = Table(rows, colWidths=[45 * mm, 128 * mm])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(tbl)

        if pred and pred.get("probabilities_pct"):
            elements.append(Spacer(1, 5))
            prob_rows = [["DR Category", "Probability (%)"]] + [
                [k, f"{v:.2f}%"] for k, v in pred["probabilities_pct"].items()
            ]
            ptbl = Table(prob_rows, colWidths=[110 * mm, 63 * mm])
            ptbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            elements.append(ptbl)

        tmp_img = _save_temp_image(eye.get("image"))
        if tmp_img:
            elements.append(Spacer(1, 5))
            elements.append(RLImage(tmp_img, width=48 * mm, height=48 * mm))

        elements.append(Spacer(1, 8))

    elements.append(Spacer(1, 6))
    elements.append(Paragraph(MEDICAL_DISCLAIMER, disc_style))
    doc.build(elements)
    return buf.getvalue()
