"""SQLite persistence for analysis history (PLAN.md FR8: log inference metadata).

One row per /analyze call: the full AnalysisResult is stored as JSON (simplest schema
that satisfies "log for experimental evaluation and error analysis" without over-
normalizing data whose shape is still evolving through the ticket backlog).
"""

from __future__ import annotations

from collections.abc import Generator

from sqlmodel import Field, Session, SQLModel, create_engine

from medvision.config import get_settings


class AnalysisRecord(SQLModel, table=True):
    id: str = Field(primary_key=True)
    created_at: float
    result_json: str
    upload_dir: str
    owner_id: str | None = Field(default=None, index=True)


class User(SQLModel, table=True):
    id: str = Field(primary_key=True)
    username: str = Field(unique=True, index=True)
    display_name: str
    password_hash: str
    institution: str = ""
    professional_title: str = ""
    created_at: float


class AuthSession(SQLModel, table=True):
    token_hash: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    expires_at: float = Field(index=True)


class LoginAttempt(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    key: str = Field(index=True)
    created_at: float = Field(index=True)


class ReviewDocument(SQLModel, table=True):
    analysis_id: str = Field(primary_key=True)
    study_reference: str = ""
    clinical_context: str = ""
    technique: str = ""
    comparison: str = ""
    findings: str = ""
    impression: str = ""
    reviewed_at: float | None = None
    reviewer_name: str = ""
    updated_at: float


class StudyDetails(SQLModel, table=True):
    """Manually entered study context, separate from de-identified image inference."""

    analysis_id: str = Field(primary_key=True)
    patient_reference: str = ""
    patient_name: str = ""
    age: int | None = None
    sex: str = "Not specified"
    study_date: str = ""
    referring_clinician: str = ""
    clinical_context: str = ""


class FeedbackRecord(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    analysis_id: str = Field(index=True)
    node_id: str
    verdict: str  # "agree" | "disagree"
    comment: str | None = None
    created_at: float


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        db_path = settings.paths.resolve("data_dir") / "medvision.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(
            f"sqlite:///{db_path}", connect_args={"check_same_thread": False, "timeout": 30}
        )
        # Additive migration preserves existing demo analyses. No account claims them
        # automatically: the explicit bootstrap command can assign them once.
        from sqlalchemy import inspect, text

        with _engine.begin() as connection:
            connection.execute(text("PRAGMA journal_mode=WAL"))
            if "analysisrecord" in inspect(connection).get_table_names():
                columns = {c["name"] for c in inspect(connection).get_columns("analysisrecord")}
                if "owner_id" not in columns:
                    connection.execute(
                        text("ALTER TABLE analysisrecord ADD COLUMN owner_id VARCHAR")
                    )
                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_analysisrecord_owner_id "
                        "ON analysisrecord (owner_id)"
                    )
                )
        SQLModel.metadata.create_all(_engine)
    return _engine


def get_session() -> Generator[Session, None, None]:
    with Session(get_engine()) as session:
        yield session
