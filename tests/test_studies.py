"""Patient context is owned, validated, exported and kept out of model inference."""

import io
import json
from datetime import UTC, date, datetime, timedelta

import pytest
from PIL import Image
from pypdf import PdfReader

from backend.app.api.v1.studies import StudyIn, latest_study_date
from tests.test_accounts import accounts as accounts
from tests.test_report_pdf import make_result

DETAILS = {
    "patient_reference": "DEMO-2026-001",
    "patient_name": "Synthetic Patient",
    "age": 32,
    "sex": "Female",
    "study_date": "2026-01-01",
    "referring_clinician": "Demo Referrer",
    "clinical_context": "Synthetic test context.",
}


def test_study_isolation_and_review_invalidation(accounts):
    a, b, _, aid = accounts
    url = f"/api/v1/analyses/{aid}"
    assert a.put(url + "/study", json=DETAILS).status_code == 200
    assert a.get(url + "/study").json()["patient_reference"] == DETAILS["patient_reference"]
    assert b.get(url + "/study").status_code == 404
    assert b.put(url + "/study", json=DETAILS).status_code == 404
    history = next(x for x in a.get("/api/v1/analyses").json() if x["id"] == aid)
    assert history["patient_name"] == "Synthetic Patient"
    review = a.get(url + "/review").json()
    assert review["clinical_context"] == DETAILS["clinical_context"]
    payload = {
        k: review[k]
        for k in (
            "study_reference",
            "clinical_context",
            "technique",
            "comparison",
            "findings",
            "impression",
        )
    }
    payload["reviewed"] = True
    assert a.put(url + "/review", json=payload).status_code == 200
    exported = a.get(url + "/concise.pdf")
    assert exported.status_code == 200
    pdf = PdfReader(io.BytesIO(exported.content))
    assert len(pdf.pages) == 1
    text = pdf.pages[0].extract_text()
    for expected in ("Synthetic Patient", "DEMO-2026-001", "Female", "32"):
        assert expected in text
    detailed = a.get(url + "/report.pdf")
    assert "Synthetic Patient" in "\n".join(
        p.extract_text() for p in PdfReader(io.BytesIO(detailed.content)).pages
    )
    assert (
        a.put(url + "/study", json={**DETAILS, "patient_reference": "DEMO-002"}).status_code == 200
    )
    assert a.get(url + "/concise.pdf").status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"age": -1},
        {"age": 131},
        {"patient_reference": " "},
        {"sex": "invalid"},
        {"study_date": (latest_study_date() + timedelta(days=1)).isoformat()},
    ],
)
def test_study_validation(accounts, change):
    a, _, _, aid = accounts
    assert a.put(f"/api/v1/analyses/{aid}/study", json={**DETAILS, **change}).status_code == 422


def test_calendar_date_can_be_ahead_of_server_utc(monkeypatch):
    from backend.app.api.v1 import studies

    utc_evening = datetime(2026, 12, 11, 18, 45, tzinfo=UTC)
    assert latest_study_date(utc_evening) == date(2026, 12, 12)
    monkeypatch.setattr(studies, "latest_study_date", lambda: latest_study_date(utc_evening))
    assert StudyIn(patient_reference="DEMO", study_date="2026-12-12").study_date == date(
        2026, 12, 12
    )


def test_upload_study_context_not_passed_to_inference(accounts, monkeypatch, tmp_path):
    from backend.app.api.v1 import analyze as api

    a, _, _, _ = accounts
    monkeypatch.setattr(api, "_uploads_dir_for", lambda aid: tmp_path / aid)
    calls = []

    def inference(image, save_dir, result_id, warnings):
        calls.append((type(image), result_id))
        return make_result(id=result_id)

    monkeypatch.setattr(api, "_run_analysis", inference)
    buf = io.BytesIO()
    Image.new("L", (224, 224), 100).save(buf, format="PNG")
    response = a.post(
        "/api/v1/analyze",
        files={"file": ("demo.png", buf.getvalue(), "image/png")},
        data={"study_json": json.dumps(DETAILS)},
    )
    assert response.status_code == 200 and len(calls) == 1
    aid = response.json()["id"]
    assert a.get(f"/api/v1/analyses/{aid}/study").json()["patient_name"] == "Synthetic Patient"
    invalid = a.post(
        "/api/v1/analyze",
        files={"file": ("demo.png", buf.getvalue(), "image/png")},
        data={"study_json": "{}"},
    )
    assert invalid.status_code == 422 and len(calls) == 1
