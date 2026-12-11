"""A single ownership check shared by JSON, images, feedback and report routes."""

from fastapi import Depends, HTTPException
from sqlmodel import Session

from backend.app.auth import current_user
from backend.app.db import AnalysisRecord, User, get_session


def owned_analysis(
    analysis_id: str, user: User = Depends(current_user), session: Session = Depends(get_session)
) -> AnalysisRecord:
    record = session.get(AnalysisRecord, analysis_id)
    if record is None or record.owner_id != user.id:
        raise HTTPException(404, "Analysis not found")
    return record
