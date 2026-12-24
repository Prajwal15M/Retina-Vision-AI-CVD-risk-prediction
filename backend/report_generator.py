"""PDF report generator for the Integrated Diagnosis & Risk Assessment output.

This file is provided by the user. It uses ReportLab to create a clinic-style
PDF combining:
- patient info
- Layer 1 rule-based guidance
- Layer 2 SHAP chart image
- Layer 3 BioGPT summary paragraph
- footer/disclaimer or clinician sign-off (only if provided)
"""

from datetime import date
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, HRFlowable, PageBreak
)

# --- Palette matching the reference design ---
HEADER_BLUE = colors.HexColor("#BFDCEE")
SECTION_BLUE = colors.HexColor("#7FB3D5")
RISK_HIGH = colors.HexColor("#D64550")
RISK_MEDIUM = colors.HexColor("#E0A93E")
RISK_LOW = colors.HexColor("#3E9E5B")
LIGHT_BORDER = colors.HexColor("#CCCCCC")

RISK_COLORS = {"HIGH": RISK_HIGH, "MEDIUM": RISK_MEDIUM, "LOW": RISK_LOW}


def _section_header(text: str, styles) -> Table:
    """A full-width colored banner used for each section heading."""
    p = Paragraph(f"<b>{text}</b>", styles["SectionHeader"])
    t = Table([[p]], colWidths=[7.0 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SECTION_BLUE),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    return t


def generate_report(
    patient: dict,
    layer1: dict,
    layer3_summary: str,
    output_path: str,
    heatmap_path: str = None,
    retina_path: str = None,
    clinic_name: str = "RetinaVision AI",
    reviewing_clinician: str = None,
    clinical_summary: str = None,
) -> str:
    """
    patient: {"name": str, "id": str, "risk_level": "HIGH"/"MEDIUM"/"LOW"}
    layer1: {"at_risk_regions": [...], "recommended_tests": [...],
             "lifestyle_advice": [...], "disclaimer": str}
    layer3_summary: personalized paragraph string (from BioGPT) or HTML from DiagnosisEngine
    heatmap_path: path to a pre-saved Grad-CAM heatmap PNG (optional)
    reviewing_clinician: optional string, e.g. "Dr. Jane Smith, MD"
    clinical_summary: AI / BioGPT clinical summary text block (optional)
    """
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ClinicTitle", fontSize=13, alignment=1, textColor=colors.HexColor("#1B4965"),
    ))
    styles.add(ParagraphStyle(
        name="ReportTitle", fontSize=18, alignment=1, spaceAfter=6, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SectionHeader", fontSize=12, textColor=colors.white, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="ColHeader", fontSize=10, fontName="Helvetica-Bold", alignment=1,
    ))
    styles.add(ParagraphStyle(
        name="BodyText9", fontSize=9.5, leading=13,
    ))
    styles.add(ParagraphStyle(
        name="Disclaimer", fontSize=8, textColor=colors.grey, leading=11, spaceBefore=6,
    ))

    doc = SimpleDocTemplate(
        output_path, pagesize=letter,
        topMargin=0.5 * inch, bottomMargin=0.5 * inch,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
    )
    story = []

    # --- Header ---
    story.append(Paragraph(clinic_name, styles["ClinicTitle"]))
    story.append(Paragraph("Integrated Diagnosis &amp; Risk Assessment", styles["ReportTitle"]))
    story.append(Spacer(1, 6))

    # --- Patient info + risk badge ---
    risk_level = patient.get("risk_level", "N/A").upper()
    risk_color = RISK_COLORS.get(risk_level, colors.grey)
    risk_percentage = patient.get("risk_percentage", "")
    risk_text = f"OVERALL RISK: {risk_level}"
    if risk_percentage:
        risk_text += f" ({risk_percentage}%)"

    info_table = Table([[
        Paragraph(f"<b>Patient:</b> {patient.get('name', '')}", styles["BodyText9"]),
        Paragraph(f"<b>ID:</b> {patient.get('id', '')}", styles["BodyText9"]),
        Paragraph(f"<b>Date:</b> {date.today().strftime('%b %d, %Y')}", styles["BodyText9"]),
    ]], colWidths=[2.6 * inch, 2.2 * inch, 2.2 * inch])
    info_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, LIGHT_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 10))

    # --- Layer 1: Retinal Attention Heatmap ---
    story.append(_section_header("Layer 1: Retinal Analysis & Attention Heatmap", styles))
    story.append(Spacer(1, 6))
    if heatmap_path and retina_path:
        img_table = Table([
            [Paragraph("<b>Original Retinal Image</b>", styles["ColHeader"]), Paragraph("<b>Model Attention Heatmap</b>", styles["ColHeader"])],
            [Image(retina_path, width=3.0 * inch, height=3.0 * inch), Image(heatmap_path, width=3.0 * inch, height=3.0 * inch)]
        ], colWidths=[3.2 * inch, 3.2 * inch])
        img_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ]))
        story.append(img_table)
    elif heatmap_path:
        story.append(Image(heatmap_path, width=4.0 * inch, height=4.0 * inch))
    else:
        story.append(Paragraph("Heatmap unavailable for this report.", styles["BodyText9"]))
    story.append(Spacer(1, 12))

    # --- Layer 2: Rule-Based Clinical Guidelines ---
    badge = Table([[
        Paragraph("<b>Layer 2: Rule-Based Clinical Guidelines</b>", styles["SectionHeader"]),
        Paragraph(f"<b>{risk_text}</b>", ParagraphStyle(
            "badge", fontSize=10, textColor=colors.white, alignment=2, fontName="Helvetica-Bold")),
    ]], colWidths=[4.7 * inch, 2.3 * inch])
    badge.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), SECTION_BLUE),
        ("BACKGROUND", (1, 0), (1, 0), risk_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(badge)

    def bullet_list(items):
        return Paragraph(
            "<br/>".join(f"&bull; {i}" for i in items) if items else "&mdash;",
            styles["BodyText9"],
        )

    layer1_table = Table([
        [Paragraph("<b>At-Risk Regions</b>", styles["ColHeader"]),
         Paragraph("<b>Recommended Tests</b>", styles["ColHeader"]),
         Paragraph("<b>Lifestyle Advice</b>", styles["ColHeader"])],
        [bullet_list(layer1.get("at_risk_regions", [])),
         bullet_list(layer1.get("recommended_tests", [])),
         bullet_list(layer1.get("lifestyle_advice", []))],
    ], colWidths=[2.33 * inch, 2.33 * inch, 2.34 * inch])
    layer1_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, LIGHT_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, LIGHT_BORDER),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F6FA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(layer1_table)

    if layer1.get("disclaimer"):
        story.append(Paragraph(layer1["disclaimer"], styles["Disclaimer"]))
    story.append(Spacer(1, 12))

    # --- Layer 3: AI-Assisted Diagnosis ---
    story.append(PageBreak())
    story.append(_section_header("Layer 3: AI-Assisted Diagnosis", styles))
    story.append(Spacer(1, 6))
    
    # Clean HTML for ReportLab (map h3 to bold, p to line breaks)
    import re
    cleaned_html = layer3_summary
    cleaned_html = re.sub(r'<br\s*/?>', '<br/>', cleaned_html, flags=re.IGNORECASE)
    cleaned_html = re.sub(r'<h3[^>]*>', '<br/><b>', cleaned_html)
    cleaned_html = cleaned_html.replace('</h3>', '</b><br/>')
    cleaned_html = re.sub(r'<p[^>]*>', '', cleaned_html)
    cleaned_html = cleaned_html.replace('</p>', '<br/>')
    cleaned_html = re.sub(r'<div[^>]*>', '', cleaned_html)
    cleaned_html = cleaned_html.replace('</div>', '')
    cleaned_html = re.sub(r'style="[^"]*"', '', cleaned_html)
    
    summary_box = Table([[Paragraph(cleaned_html, styles["BodyText9"])]], colWidths=[7.0 * inch])
    summary_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6FAFD")),
        ("BOX", (0, 0), (-1, -1), 0.75, LIGHT_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(summary_box)
    story.append(Spacer(1, 14))

    # --- Clinical Executive Summary (placed below Layer 3 at end of report) ---
    if clinical_summary and str(clinical_summary).strip():
        import re
        story.append(_section_header("Clinical Executive Summary", styles))
        story.append(Spacer(1, 6))
        clean_summ = str(clinical_summary)
        clean_summ = re.sub(r'<br\s*/?>', '<br/>', clean_summ, flags=re.IGNORECASE)
        clean_summ = re.sub(r'<p[^>]*>', '', clean_summ).replace('</p>', '<br/>')
        clean_summ = re.sub(r'<div[^>]*>', '', clean_summ).replace('</div>', '')
        
        summ_table = Table([[Paragraph(clean_summ, styles["BodyText9"])]], colWidths=[7.0 * inch])
        summ_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F7FC")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#7FB3D5")),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(summ_table)
        story.append(Spacer(1, 16))

    # --- Sign-off (only if an actual reviewer is provided) ---
    if reviewing_clinician:
        story.append(HRFlowable(width="40%", thickness=0.75, color=LIGHT_BORDER))
        story.append(Paragraph(f"<b>{reviewing_clinician}</b>", styles["BodyText9"]))
    else:
        story.append(Paragraph(
            "This report was generated by an automated decision-support system "
            "and has not been reviewed or signed by a clinician.",
            styles["Disclaimer"],
        ))

    doc.build(story)
    return output_path

