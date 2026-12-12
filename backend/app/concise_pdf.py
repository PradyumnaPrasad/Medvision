"""One-page handover layout using the detailed reference report's type and palette."""

import io
from datetime import UTC, datetime

from fastapi import HTTPException
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    KeepTogether,
    LayoutError,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.db import ReviewDocument, StudyDetails, User
from backend.app.report_pdf import ACCENT, INK, MUTED, RULE, _safe


def render_concise(doc: ReviewDocument, user: User, study: StudyDetails | None = None) -> bytes:
    """Reflow bounded text onto one A4 page, or reject it without dropping content."""
    width, height = A4
    usable = width - 96
    status = "REVIEWED DRAFT" if doc.reviewed_at else "UNREVIEWED DRAFT"
    reference = (study.patient_reference if study else doc.study_reference) or doc.analysis_id[:8]
    for size in (10, 9.5, 9):
        buf = io.BytesIO()
        body = ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=size,
            leading=size * 1.35,
            textColor=INK,
            spaceAfter=3,
        )
        label = ParagraphStyle("label", parent=body, fontSize=8, leading=11, textColor=MUTED)
        heading = ParagraphStyle(
            "heading",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=ACCENT,
            spaceBefore=9,
            spaceAfter=4,
        )

        def paragraph(value, style=body):
            return Paragraph(_safe(str(value)).replace("\n", "<br/>"), style)

        def cell(name, value):
            return [paragraph(name.upper(), label), paragraph(value or "Not supplied.")]

        meta = [
            [
                cell("Patient", study.patient_name if study else ""),
                cell("Study reference", reference),
            ],
            [
                cell(
                    "Age / Sex",
                    f"{study.age if study and study.age is not None else 'Not supplied'} / "
                    f"{study.sex if study else 'Not specified'}",
                ),
                cell("Study date", study.study_date if study else ""),
            ],
            [
                cell("Referring clinician", study.referring_clinician if study else ""),
                cell("Examination", "Chest radiograph"),
            ],
        ]
        table = Table(meta, colWidths=[usable / 2] * 2, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story = [
            Paragraph(
                "Chest X-ray review summary",
                ParagraphStyle("title", parent=body, fontSize=19, leading=23, spaceAfter=12),
            ),
            table,
        ]

        def section(name, text, fallback):
            story.append(
                KeepTogether([paragraph(name, heading), paragraph(text.strip() or fallback)])
            )

        section("Clinical information", doc.clinical_context, "Clinical information not supplied.")
        context = Table(
            [
                [
                    [
                        paragraph("Technique", heading),
                        paragraph(doc.technique.strip() or "Acquisition details not supplied."),
                    ],
                    [
                        paragraph("Comparison", heading),
                        paragraph(doc.comparison.strip() or "Comparison information not supplied."),
                    ],
                ],
            ],
            colWidths=[usable / 2] * 2,
            hAlign="LEFT",
        )
        context.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (0, -1), 12),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        story.append(context)
        section("Findings", doc.findings, "No findings supplied for this draft.")
        impression = Table(
            [
                [
                    [
                        paragraph("Impression", heading),
                        paragraph(doc.impression.strip() or "No impression supplied."),
                    ]
                ]
            ],
            colWidths=[usable],
            hAlign="LEFT",
        )
        impression.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef2ff")),
                    ("LINEBEFORE", (0, 0), (0, -1), 2, ACCENT),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story += [Spacer(1, 8), impression, Spacer(1, 12)]
        when = datetime.fromtimestamp(doc.reviewed_at or doc.updated_at, UTC).strftime(
            "%d %b %Y, %H:%M UTC"
        )
        story += [
            paragraph("REVIEW RECORD", label),
            paragraph(f"{doc.reviewer_name or 'Review pending'} | {when}"),
            paragraph("Review recorded in MedVision; not a verified digital signature.", label),
        ]
        pages = []

        def draw(canvas, pdf):
            pages.append(pdf.page)
            canvas.saveState()
            canvas.setFillColor(INK)
            canvas.setFont("Helvetica-Bold", 13)
            canvas.drawString(48, height - 43, "MEDVISION")
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(MUTED)
            canvas.drawRightString(width - 48, height - 42, status)
            canvas.setStrokeColor(RULE)
            canvas.line(48, height - 58, width - 48, height - 58)
            footer = paragraph(
                "Research prototype - not for clinical use. AI-assisted draft; human review "
                "required. Reviewer identity and credentials are self-declared.",
                label,
            )
            footer.wrap(usable, 50)
            footer.drawOn(canvas, 48, 36)
            canvas.setFont("Helvetica", 7)
            canvas.drawString(48, 23, "Analysis " + _safe(doc.analysis_id))
            canvas.drawRightString(width - 48, 23, f"Page {pdf.page}")
            canvas.restoreState()

        pdf = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=48,
            rightMargin=48,
            topMargin=78,
            bottomMargin=82,
            title="MedVision concise reviewed report",
        )
        try:
            pdf.build(story, onFirstPage=draw, onLaterPages=draw)
        except LayoutError:
            continue
        if len(pages) == 1:
            return buf.getvalue()
    raise HTTPException(422, "Report exceeds one page. Shorten the text before exporting.")
