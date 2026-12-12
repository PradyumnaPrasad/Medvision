import io
import json

from pypdf import PdfReader
from sqlmodel import Session

from backend.app.api.v1.reviews import document
from backend.app.db import AnalysisRecord, ReviewDocument, get_engine
from tests.test_accounts import accounts as accounts
from tests.test_studies import DETAILS


def test_context_defaults_and_custom_sections_reach_concise_pdf(accounts):
    a, _, _, aid = accounts
    base = f"/api/v1/analyses/{aid}"
    a.put(base + "/study", json=DETAILS).raise_for_status()
    doc = a.get(base + "/review").json()
    assert doc["study_reference"] == DETAILS["patient_reference"]
    assert doc["clinical_context"] == DETAILS["clinical_context"]
    assert "Projection and acquisition details not supplied" in doc["technique"]
    assert "No prior imaging supplied" in doc["comparison"]
    payload = {
        k: doc[k]
        for k in (
            "study_reference",
            "clinical_context",
            "technique",
            "comparison",
            "findings",
            "impression",
        )
    }
    payload.update(
        technique="AP projection, supplied by reviewer.",
        comparison="Reviewer comparison: radiograph dated 01 Dec 2026.",
        reviewed=True,
    )
    assert a.put(base + "/review", json=payload).status_code == 200
    pdf = PdfReader(io.BytesIO(a.get(base + "/concise.pdf").content))
    assert len(pdf.pages) == 1
    text = pdf.pages[0].extract_text()
    for value in (
        DETAILS["clinical_context"],
        payload["technique"],
        payload["comparison"],
        DETAILS["referring_clinician"],
        "Findings",
        "Impression",
        "REVIEW RECORD",
    ):
        assert value in text
    assert a.put(base + "/review", json={**payload, "study_reference": "WRONG"}).status_code == 422


def test_legacy_blank_drafts_get_context_without_changing_reviewed_reports(accounts):
    _, _, _, aid = accounts
    with Session(get_engine()) as session:
        record = session.get(AnalysisRecord, aid)
        review = ReviewDocument(analysis_id=aid, updated_at=1)
        session.add(review)
        session.commit()
        filled = document(record, session)
        assert filled.clinical_context == "Clinical information not supplied."
        assert filled.technique and filled.comparison
        review.clinical_context = ""
        review.technique = ""
        review.reviewed_at = 123
        assert document(record, session).technique == ""


def test_legacy_analysis_checks_are_measured_without_rewriting_stored_ranking(accounts):
    a, _, _, aid = accounts
    with Session(get_engine()) as session:
        before = session.get(AnalysisRecord, aid).result_json
    result = a.get(f"/api/v1/analyses/{aid}").json()
    assert result["ranking_method"] == "legacy_max_relative"
    assert result["grounding"]["checked_statements"] > 0
    assert result["differentials"][0]["score"] == json.loads(before)["differentials"][0]["score"]
    with Session(get_engine()) as session:
        assert session.get(AnalysisRecord, aid).result_json == before


def test_concise_layout_rejects_extreme_line_breaks_instead_of_overlapping(accounts):
    a, _, _, aid = accounts
    doc = a.get(f"/api/v1/analyses/{aid}/review").json()
    payload = {
        k: doc[k]
        for k in (
            "study_reference",
            "clinical_context",
            "technique",
            "comparison",
            "findings",
            "impression",
        )
    }
    response = a.put(
        f"/api/v1/analyses/{aid}/review",
        json={
            **payload,
            "findings": "line\n" * 200,
            "reviewed": True,
        },
    )
    assert response.status_code == 422
    assert "one page" in response.json()["detail"]
