"""Diagnosis PDF report and severity overlay image."""

from datetime import datetime
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_diagnosis_pdf(
    condition: str,
    confidence: float,
    severity: str,
    treatment: str,
    generated_at: datetime
) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="AgriSmart AI Diagnosis Report",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="AgriReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#2E7D32"),
        fontSize=20,
        leading=24,
        alignment=0,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="AgriReportSection",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#2E7D32"),
        fontSize=13,
        leading=17,
        spaceBefore=14,
        spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="AgriReportBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
    ))

    severity_label = {
        "✅ Healthy": "Healthy",
        "🔴 High Risk": "High Risk",
        "🟠 Moderate Risk": "Moderate Risk",
    }.get(severity, severity)
    details = [
        [Paragraph("<b>Detected condition</b>", styles["AgriReportBody"]), Paragraph(condition, styles["AgriReportBody"])],
        [Paragraph("<b>Confidence</b>", styles["AgriReportBody"]), Paragraph(f"{confidence:.2f}%", styles["AgriReportBody"])],
        [Paragraph("<b>Severity</b>", styles["AgriReportBody"]), Paragraph(severity_label, styles["AgriReportBody"])],
        [Paragraph("<b>Generated</b>", styles["AgriReportBody"]), Paragraph(generated_at.strftime("%Y-%m-%d %H:%M:%S"), styles["AgriReportBody"])],
    ]
    details_table = Table(details, colWidths=[1.55 * inch, 5.65 * inch], hAlign="LEFT")
    details_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF6EF")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#26352A")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D6E5D8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    story = [
        Paragraph("AgriSmart AI", styles["AgriReportTitle"]),
        Paragraph("Plant Disease Diagnosis Report", styles["Heading2"]),
        Spacer(1, 12),
        details_table,
        Paragraph("Recommended Action Plan", styles["AgriReportSection"]),
        Paragraph(treatment, styles["AgriReportBody"]),
        Spacer(1, 12),
        Paragraph("For agricultural guidance, follow local extension recommendations and product labels.", styles["Italic"]),
    ]
    document.build(story)
    return buffer.getvalue()

def create_disease_severity_overlay(image: Image.Image) -> tuple[Image.Image, bool]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    green_leaf = (green > red * 1.04) & (green > blue * 1.02) & (green > 45)
    leaf_context = np.asarray(
        Image.fromarray(green_leaf.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(31))
    ) > 0

    brown_spots = (red > green * 1.12) & (red > blue * 1.15)
    yellow_spots = (red > green * 1.02) & (green > blue * 1.12) & (red - blue > 25)
    spot_mask = (brown_spots | yellow_spots) & leaf_context
    if not np.any(spot_mask):
        return image.convert("RGB"), False

    mask = Image.fromarray(spot_mask.astype(np.uint8) * 255)
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))

    overlay = Image.new("RGBA", image.size, (230, 35, 15, 0))
    overlay.putalpha(mask.point(lambda value: int(value * 0.55)))
    result = Image.alpha_composite(image.convert("RGBA"), overlay)

    contour = mask.point(lambda value: 255 if value > 80 else 0).filter(ImageFilter.FIND_EDGES)
    contour = contour.point(lambda value: 220 if value > 24 else 0)
    outline = Image.new("RGBA", image.size, (255, 220, 0, 0))
    outline.putalpha(contour)
    result = Image.alpha_composite(result, outline)
    return result.convert("RGB"), True
