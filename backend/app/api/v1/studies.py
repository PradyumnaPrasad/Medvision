"""Account-scoped patient/study context. Never sent to the vision model or LLM."""

from datetime import UTC, date, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator
from sqlmodel import Session

from backend.app.db import AnalysisRecord, ReviewDocument, StudyDetails, get_session
from backend.app.ownership import owned_analysis

router = APIRouter(tags=["study context"])


def latest_study_date(now: datetime | None = None) -> date:
    # A date-only field has no timezone. Accept the current calendar date in
    # every client timezone (up to UTC+14), including clients already past midnight.
    # The browser additionally checks against its own local date.
    return ((now or datetime.now(UTC)) + timedelta(hours=14)).date()


class StudyIn(BaseModel):
    patient_reference: str = Field(min_length=1, max_length=80)
    patient_name: str = Field(default="", max_length=100)
    age: int | None = Field(default=None, ge=0, le=130)
    sex: Literal["Not specified", "Female", "Male", "Other"] = "Not specified"
    study_date: date | None = None
    referring_clinician: str = Field(default="", max_length=100)
    clinical_context: str = Field(default="", max_length=300)

    @field_validator("patient_reference", "patient_name", "referring_clinician", "clinical_context")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()
        if any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("Unsupported control character")
        return value

    @field_validator("patient_reference")
    @classmethod
    def required_reference(cls, value: str) -> str:
        if not value:
            raise ValueError("Patient/study reference is required")
        return value

    @field_validator("study_date")
    @classmethod
    def valid_date(cls, value: date | None) -> date | None:
        if value and value > latest_study_date():
            raise ValueError("Study date cannot be in the future")
        return value

    def to_record(self, analysis_id: str) -> StudyDetails:
        values = self.model_dump(exclude={"study_date"})
        return StudyDetails(
            analysis_id=analysis_id,
            study_date=self.study_date.isoformat() if self.study_date else "",
            **values,
        )


@router.get("/analyses/{analysis_id}/study", response_model=StudyDetails)
def get_study(
    record: AnalysisRecord = Depends(owned_analysis), session: Session = Depends(get_session)
):
    return session.get(StudyDetails, record.id) or StudyDetails(analysis_id=record.id)


@router.put("/analyses/{analysis_id}/study", response_model=StudyDetails)
def update_study(
    body: StudyIn,
    record: AnalysisRecord = Depends(owned_analysis),
    session: Session = Depends(get_session),
):
    incoming = body.to_record(record.id)
    stored = session.get(StudyDetails, record.id)
    if stored:
        for key, value in incoming.model_dump(exclude={"analysis_id"}).items():
            setattr(stored, key, value)
    else:
        stored = incoming
    # Demographic/context changes require a new acknowledgment before handover.
    review = session.get(ReviewDocument, record.id)
    if review:
        review.clinical_context = incoming.clinical_context
        review.study_reference = incoming.patient_reference
        review.reviewed_at = None
        review.reviewer_name = ""
        session.add(review)
    session.add(stored)
    session.commit()
    session.refresh(stored)
    return stored
