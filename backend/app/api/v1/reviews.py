"""Editable concise report, distinct from the model's detailed evidence report."""

from __future__ import annotations

import re
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlmodel import Session

from backend.app.auth import current_user
from backend.app.concise_pdf import render_concise
from backend.app.db import AnalysisRecord, ReviewDocument, StudyDetails, User, get_session
from backend.app.ownership import owned_analysis
from medvision.pipeline import AnalysisResult

router = APIRouter(tags=["reviewed reports"])

DEFAULT_CONTEXT = "Clinical information not supplied."
DEFAULT_TECHNIQUE = (
    "Single uploaded chest radiograph. Projection and acquisition details not supplied."
)
DEFAULT_COMPARISON = "No prior imaging supplied within this workspace."


class ReviewIn(BaseModel):
    study_reference: str = Field(default="", max_length=100)
    clinical_context: str = Field(default="", max_length=300)
    technique: str = Field(default="", max_length=200)
    comparison: str = Field(default="", max_length=200)
    findings: str = Field(default="", max_length=1200)
    impression: str = Field(default="", max_length=700)
    reviewed: bool = False


def document(record: AnalysisRecord, session: Session) -> ReviewDocument:
    study = session.get(StudyDetails, record.id)
    saved = session.get(ReviewDocument, record.id)
    if saved:
        # Preserve acknowledged reports. Unreviewed legacy drafts can pick up missing
        # context without manufacturing clinical history or acquisition details.
        if not saved.reviewed_at:
            saved.study_reference = saved.study_reference or (
                study.patient_reference if study else record.id[:8]
            )
            saved.clinical_context = saved.clinical_context.strip() or (
                study.clinical_context
                if study and study.clinical_context.strip()
                else DEFAULT_CONTEXT
            )
            saved.technique = saved.technique.strip() or DEFAULT_TECHNIQUE
            saved.comparison = saved.comparison.strip() or DEFAULT_COMPARISON
        return saved
    result = AnalysisResult.model_validate_json(record.result_json)

    def draft_text(items):
        # Keep the clinical wording; remove technical scalar annotations from
        # the editable handover draft. The detailed report retains all evidence.
        return "\n".join(
            re.sub(r"\s*\((?:p|score|relative support)=[0-9.]+\)", "", x.text) for x in items
        )

    return ReviewDocument(
        analysis_id=record.id,
        study_reference=study.patient_reference if study else record.id[:8],
        clinical_context=study.clinical_context
        if study and study.clinical_context.strip()
        else DEFAULT_CONTEXT,
        technique=DEFAULT_TECHNIQUE,
        comparison=DEFAULT_COMPARISON,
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
    study = session.get(StudyDetails, record.id)
    if study and body.study_reference.strip() != study.patient_reference:
        raise HTTPException(422, "Change the patient reference in Patient & study details first.")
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
