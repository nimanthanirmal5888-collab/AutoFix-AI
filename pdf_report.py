from io import BytesIO
from html import escape, unescape
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle
)


def generate_pdf_report(data):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#E87524"),
        fontSize=22,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#E87524"),
        spaceBefore=15,
        spaceAfter=8
    )

    body_style = styles["BodyText"]

    story = []

    story.append(Paragraph("AutoFix AI", title_style))
    story.append(Paragraph("Vehicle Diagnosis Report", styles["Heading2"]))
    story.append(Spacer(1, 12))

    def add_section(title, content):
        story.append(Paragraph(title, heading_style))
        story.append(Paragraph(content, body_style))
        story.append(Spacer(1, 8))

    def clean_html(value):
        value = re.sub(r"<br\s*/?>", "\n", str(value), flags=re.I)
        value = re.sub(r"</(p|h[1-6]|li)>", "\n", value, flags=re.I)
        value = re.sub(r"<[^>]+>", "", value)
        return escape(unescape(value)).replace("\n", "<br/>")

    profile = data.get("user_profile") or {}
    if any(str(profile.get(key, "")).strip() for key in ("full_name", "email", "phone", "address")):
        profile_lines = []
        for label, key in (("Name", "full_name"), ("Email", "email"), ("Phone", "phone"), ("Address", "address")):
            value = str(profile.get(key, "")).strip()
            if value:
                profile_lines.append(f"{label}: {escape(value)}")
        add_section("Report Prepared For", "<br/>".join(profile_lines))

    add_section(
        "Vehicle Information",
        f"Make: {escape(str(data['make']))}<br/>"
        f"Model: {escape(str(data['vehicle_model']))}<br/>"
        f"Year: {escape(str(data['year']))}<br/>"
        f"Transmission: {escape(str(data.get('transmission_type', 'Not specified')))}"
    )

    add_section(
        "Reported Symptoms",
        escape(str(data["symptom"]))
    )

    add_section(
        "Initial ML Prediction",
        f"Predicted Problem: {escape(str(data['prediction']))}<br/>"
        f"Confidence: {escape(str(data['confidence']))}%<br/>"
        f"Severity: {escape(str(data['severity']))}"
    )

    add_section(
        "Possible Cause",
        escape(str(data["possible_cause"]))
    )

    add_section(
        "Recommended Action",
        escape(str(data["recommended_action"]))
    )

    add_section(
        "Estimated Repair Cost",
        escape(str(data["cost_estimate"]))
    )

    story.append(Paragraph("Follow-up Questions and Answers", heading_style))

    for index, (question, answer) in enumerate(
        zip(data["questions"], data["answers"]), start=1
    ):
        story.append(
            Paragraph(f"{index}. {escape(str(question))}", body_style)
        )
        story.append(
            Paragraph(f"Answer: {escape(str(answer))}", body_style)
        )
        story.append(Spacer(1, 8))

    add_section(
        "Refined AI Analysis",
        clean_html(data["ai_explanation"])
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Disclaimer: This report contains AI-generated suggestions "
            "and machine learning predictions. It is not a confirmed "
            "mechanical diagnosis. Consult a qualified mechanic.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer