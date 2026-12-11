"""Editable concise report, distinct from the model's detailed evidence report."""

from __future__ import annotations

import io
import re
import time
from datetime import UTC, datetime
from html import escape

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from sqlmodel import Session

from backend.app.auth import current_user
from backend.app.db import AnalysisRecord, ReviewDocument, StudyDetails, User, get_session
from backend.app.ownership import owned_analysis
from medvision.pipeline import AnalysisResult

router = APIRouter(tags=["reviewed reports"])


class ReviewIn(BaseModel):
    study_reference: str = Field(default="", max_length=100)
    clinical_context: str = Field(default="", max_length=300)
    technique: str = Field(default="", max_length=200)
    comparison: str = Field(default="", max_length=200)
    findings: str = Field(default="", max_length=1200)
    impression: str = Field(default="", max_length=700)
    reviewed: bool = False


def document(record: AnalysisRecord, session: Session) -> ReviewDocument:
    saved = session.get(ReviewDocument, record.id)
    if saved:
        return saved
    result = AnalysisResult.model_validate_json(record.result_json)
    study = session.get(StudyDetails, record.id)

    def draft_text(items):
        # Keep the clinical wording; remove technical scalar annotations from
        # the editable handover draft. The detailed report retains all evidence.
        return "\n".join(re.sub(r"\s*\((?:p|score)=[0-9.]+\)", "", x.text) for x in items)

    return ReviewDocument(
        analysis_id=record.id,
        study_reference=study.patient_reference if study else "",
        clinical_context=study.clinical_context if study else "",
        findings=draft_text(result.report.findings),
        impression=draft_text(result.report.impression),
        updated_at=time.time(),
    )


@router.get("/analyses/{analysis_id}/review", response_model=ReviewDocument)
def get_review(
    record: AnalysisRecord = Depends(owned_analysis), session: Session = Depends(get_session)
):
    return document(record, session)


@router.put("/analyses/{analysis_id}/review", response_model=ReviewDocument)
def save_review(
    body: ReviewIn,
    record: AnalysisRecord = Depends(owned_analysis),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    if body.reviewed and (not body.findings.strip() or not body.impression.strip()):
        raise HTTPException(422, "Findings and impression are required before review.")
    saved = document(record, session)
    for key, value in body.model_dump(exclude={"reviewed"}).items():
        setattr(saved, key, value.strip())
    saved.updated_at = time.time()
    saved.reviewed_at = saved.updated_at if body.reviewed else None
    saved.reviewer_name = user.display_name if body.reviewed else ""
    if body.reviewed:
        # Catch an overlong layout in the editor instead of after download.
        render_concise(saved, user, session.get(StudyDetails, record.id))
    session.add(saved)
    session.commit()
    session.refresh(saved)
    return saved


def render_concise(doc: ReviewDocument, user: User, study: StudyDetails | None = None) -> bytes:
    """Fit on one A4 sheet; never silently truncate clinically relevant text."""
    status = "REVIEWED DRAFT" if doc.reviewed_at else "UNREVIEWED DRAFT"
    sections = [
        ("Clinical context", doc.clinical_context),
        ("Technique", doc.technique),
        ("Comparison", doc.comparison),
        ("Findings", doc.findings),
        ("Impression", doc.impression),
    ]
    for size in (10, 9, 8):
        style = ParagraphStyle("report", fontName="Helvetica", fontSize=size, leading=size * 1.4)
        blocks = []
        for title, value in sections:
            text = escape(value or "Not supplied.").replace("\n", "<br/>")
            para = Paragraph(text, style)
            _, height = para.wrap(499, 650)
            blocks.append((title, para, height))
        if sum(height + 32 for _, _, height in blocks) <= 400:
            break
    else:
        raise HTTPException(422, "Report exceeds one page. Shorten the text before exporting.")
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(595, 842))
    pdf.setTitle("MEDVISION concise reviewed report")
    pdf.setFillColor(HexColor("#122f40"))
    pdf.rect(0, 739, 595, 103, fill=1, stroke=0)
    pdf.setFillColor(HexColor("#ffffff"))
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(48, 798, "MEDVISION")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(48, 776, "Chest X-ray review summary")
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawRightString(547, 778, status)
    pdf.setFillColor(HexColor("#263b49"))
    pdf.setFont("Helvetica", 9)
    meta_style = ParagraphStyle("meta", fontSize=9, leading=12)
    metadata_bottom = 724
    for x, text in (
        (
            48,
            "Patient: "
            + ((study.patient_name or "Not supplied") if study else "Not supplied")
            + "\nReference: "
            + ((study.patient_reference if study else doc.study_reference) or doc.analysis_id[:8]),
        ),
        (
            310,
            "Age: "
            + (str(study.age) if study and study.age is not None else "Not supplied")
            + " / Sex: "
            + (study.sex if study else "Not specified")
            + "\nStudy date: "
            + (study.study_date if study and study.study_date else "Not supplied"),
        ),
    ):
        para = Paragraph(escape(text).replace("\n", "<br/>"), meta_style)
        _, height = para.wrap(237, 60)
        para.drawOn(pdf, x, 724 - height)
        metadata_bottom = min(metadata_bottom, 724 - height)
    when = datetime.fromtimestamp(doc.reviewed_at or doc.updated_at, UTC).strftime(
        "%d %b %Y, %H:%M UTC"
    )
    reviewer = Paragraph(escape("Reviewer: " + (doc.reviewer_name or "Review pending")), meta_style)
    _, reviewer_height = reviewer.wrap(250, 50)
    reviewer_top = min(662, metadata_bottom - 14)
    reviewer.drawOn(pdf, 48, reviewer_top - reviewer_height)
    pdf.drawRightString(547, reviewer_top - 12, when)
    y = min(618, reviewer_top - reviewer_height - 20)
    for title, para, height in blocks:
        pdf.setFont("Helvetica-Bold", 10)
        pdf.setFillColor(HexColor("#147d88"))
        pdf.drawString(48, y, title.upper())
        y -= height + 8
        para.drawOn(pdf, 48, y)
        y -= 24
    foot = Paragraph(
        "Research prototype - not for clinical use. AI-assisted draft reviewed within MEDVISION; "
        "reviewer identity and credentials are self-declared. This is not a certified "
        "diagnostic report or a verified digital signature.",
        ParagraphStyle("foot", fontSize=8, leading=11, textColor=HexColor("#596979")),
    )
    _, height = foot.wrap(499, 70)
    foot.drawOn(pdf, 48, 44)
    pdf.showPage()
    pdf.save()
    return buf.getvalue()


@router.get("/analyses/{analysis_id}/concise.pdf")
def concise_pdf(
    record: AnalysisRecord = Depends(owned_analysis),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    doc = session.get(ReviewDocument, record.id)
    if doc is None or doc.reviewed_at is None:
        raise HTTPException(409, "Save and review the report before exporting the concise PDF.")
    return Response(
        render_concise(doc, user, session.get(StudyDetails, record.id)),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="medvision-summary-{record.id[:8]}.pdf"'
        },
    )
