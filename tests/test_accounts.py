"""Account boundaries and reviewed exports without model inference or real user data."""

import io
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader
from sqlmodel import Session, select

from backend.app.db import AnalysisRecord, AuthSession, User, get_engine
from backend.app.main import app
from tests.test_report_pdf import make_result

HEADERS = {"X-Medvision-Request": "1"}


@pytest.fixture
def accounts():
    # No lifespan: these tests do not need to load the classifier or contact Ollama.
    # Each fixture has its own source address, as independent clients would.
    # Keep production signup throttling intact instead of exhausting one test IP.
    client_address = (f"2001:db8::{uuid.uuid4().hex[:4]}:{uuid.uuid4().hex[:4]}", 50000)
    a = TestClient(app, headers=HEADERS, client=client_address)
    b = TestClient(app, headers=HEADERS, client=client_address)
    name = "a" + uuid.uuid4().hex[:15]
    body = {"username": name, "password": "test-password-123", "display_name": "Review Owner"}
    first = a.post("/api/v1/auth/signup", json=body)
    assert first.status_code == 201
    second = b.post("/api/v1/auth/signup", json={**body, "username": "b" + name})
    assert second.status_code == 201
    result = make_result(id=str(uuid.uuid4()))
    with Session(get_engine()) as session:
        session.add(
            AnalysisRecord(
                id=result.id,
                owner_id=first.json()["id"],
                created_at=time.time(),
                result_json=result.model_dump_json(),
                upload_dir="",
            )
        )
        session.commit()
    yield a, b, body, result.id
    a.close()
    b.close()


def test_credentials_sessions_and_logout(accounts):
    a, _, body, _ = accounts
    public = a.get("/api/v1/auth/me").json()
    assert "password_hash" not in public
    with Session(get_engine()) as session:
        user = session.get(User, public["id"])
        assert (
            user.password_hash.startswith("scrypt$") and body["password"] not in user.password_hash
        )
        assert all(
            s.token_hash != a.cookies["medvision_session"]
            for s in session.exec(select(AuthSession)).all()
        )
    assert a.post("/api/v1/auth/logout").status_code == 204
    assert a.get("/api/v1/auth/me").status_code == 401
    assert (
        a.post(
            "/api/v1/auth/login",
            json={"username": body["username"].upper(), "password": body["password"]},
        ).status_code
        == 200
    )
    cookie = a.cookies["medvision_session"]
    assert (
        a.post(
            "/api/v1/auth/login", json={"username": body["username"], "password": "wrong-password"}
        ).status_code
        == 401
    )
    assert a.cookies["medvision_session"] == cookie


def test_private_analysis_routes(accounts):
    a, b, _, aid = accounts
    assert aid in [r["id"] for r in a.get("/api/v1/analyses").json()]
    assert aid not in [r["id"] for r in b.get("/api/v1/analyses").json()]
    for suffix in (
        "",
        "/original.png",
        "/heatmap/F_EFFUSION.png",
        "/feedback",
        "/report.pdf",
        "/review",
        "/concise.pdf",
    ):
        assert b.get(f"/api/v1/analyses/{aid}{suffix}").status_code == 404
        assert TestClient(app).get(f"/api/v1/analyses/{aid}{suffix}").status_code == 401
    assert (
        b.post(
            f"/api/v1/analyses/{aid}/feedback", json={"node_id": "F_EFFUSION", "verdict": "agree"}
        ).status_code
        == 404
    )
    assert b.put(f"/api/v1/analyses/{aid}/review", json={"findings": "Changed"}).status_code == 404


def test_review_and_single_page_pdf(accounts):
    a, _, _, aid = accounts
    url = f"/api/v1/analyses/{aid}"
    assert a.get(url + "/concise.pdf").status_code == 409
    draft = a.get(url + "/review").json()
    payload = {
        k: draft[k]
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
        findings="Pleural effusion <reviewed> & checked.",
        impression="Correlate with the clinical context.",
        reviewed=True,
    )
    assert a.put(url + "/review", json=payload).status_code == 200
    response = a.get(url + "/concise.pdf")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    pdf = PdfReader(io.BytesIO(response.content))
    assert len(pdf.pages) == 1
    text = pdf.pages[0].extract_text()
    assert "REVIEWED DRAFT" in text and "Review Owner" in text and "not for clinical use" in text
    assert "<reviewed> & checked" in text
    assert a.put(url + "/review", json={**payload, "reviewed": False}).status_code == 200
    assert a.get(url + "/concise.pdf").status_code == 409
    assert a.put(url + "/review", json={**payload, "findings": " "}).status_code == 422


def test_profile_and_password_revoke_sessions(accounts):
    a, _, body, _ = accounts
    login = TestClient(app, headers=HEADERS)
    assert (
        login.post(
            "/api/v1/auth/login", json={"username": body["username"], "password": body["password"]}
        ).status_code
        == 200
    )
    response = a.patch(
        "/api/v1/auth/profile",
        json={
            "display_name": "Updated Name",
            "institution": "Demo Lab",
            "professional_title": "Researcher",
        },
    )
    assert response.status_code == 200 and response.json()["institution"] == "Demo Lab"
    assert a.patch("/api/v1/auth/profile", json={"display_name": " "}).status_code == 422
    assert (
        a.post(
            "/api/v1/auth/password",
            json={"current_password": body["password"], "new_password": "replacement-password"},
        ).status_code
        == 204
    )
    assert a.get("/api/v1/auth/me").status_code == 401
    assert login.get("/api/v1/auth/me").status_code == 401
    login.close()


def test_csrf_duplicates_and_throttle(accounts):
    a, _, body, _ = accounts
    assert TestClient(app).post("/api/v1/auth/logout").status_code == 403
    assert (
        a.post("/api/v1/auth/logout", headers={"Origin": "https://untrusted.example"}).status_code
        == 403
    )
    assert a.post("/api/v1/auth/signup", json=body).status_code == 409
    missing = "missing" + uuid.uuid4().hex
    statuses = [
        a.post(
            "/api/v1/auth/login", json={"username": missing[:40], "password": "incorrect-password"}
        ).status_code
        for _ in range(11)
    ]
    assert statuses[-1] == 429


def test_expired_session_and_secure_cookie(accounts, monkeypatch):
    a, _, body, _ = accounts
    from backend.app.auth import token_hash

    token = a.cookies["medvision_session"]
    with Session(get_engine()) as session:
        record = session.get(AuthSession, token_hash(token))
        record.expires_at = time.time() - 1
        session.add(record)
        session.commit()
    assert a.get("/api/v1/auth/me").status_code == 401
    monkeypatch.setenv("MEDVISION_SECURE_COOKIES", "true")
    response = a.post("/api/v1/auth/login", json=body)
    cookie = response.headers["set-cookie"].lower()
    assert "secure" in cookie and "httponly" in cookie and "samesite=strict" in cookie


def test_legacy_database_migration(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace

    from backend.app import db

    path = tmp_path / "medvision.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE analysisrecord "
            "(id VARCHAR PRIMARY KEY, created_at FLOAT, result_json VARCHAR, upload_dir VARCHAR)"
        )
        connection.execute("INSERT INTO analysisrecord VALUES ('legacy', 1, '{}', '')")
    monkeypatch.setattr(db, "_engine", None)
    monkeypatch.setattr(
        db,
        "get_settings",
        lambda: SimpleNamespace(paths=SimpleNamespace(resolve=lambda key: tmp_path)),
    )
    engine = db.get_engine()
    with Session(engine) as session:
        legacy = session.get(AnalysisRecord, "legacy")
        assert legacy is not None and legacy.owner_id is None
    engine.dispose()
