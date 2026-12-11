import logging

import httpx
import pytest
from pydantic import SecretStr

from medvision.config import LlmConfig
from medvision.reasoning.llm import LlmUnavailableError
from medvision.reasoning.providers import HostedReportClient

REPORT = {
    "findings": [{"text": "Example finding.", "evidence_ids": ["F1"]}],
    "impression": [{"text": "Example impression.", "evidence_ids": ["D1"]}],
    "differentials": [],
    "limitations": ["Software test."],
    "recommendation": "Human review required.",
}


def config():
    return LlmConfig(
        groq_api_key=SecretStr("test-groq-secret"),
        gemini_api_key=SecretStr("test-gemini-secret"),
    )


def test_groq_primary_validates_report_and_tracks_provider(monkeypatch):
    import json

    calls = []

    def post(url, **kwargs):
        calls.append(url)
        assert kwargs["headers"]["Authorization"] == "Bearer test-groq-secret"
        assert kwargs["json"]["response_format"] == {"type": "json_object"}
        assert kwargs["timeout"] == 40
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(REPORT)}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    client = HostedReportClient(config())
    assert client.generate_report("Structured evidence only.").findings[0].evidence_ids == ["F1"]
    assert client.last_provider == "Groq" and len(calls) == 1


@pytest.mark.parametrize("failure", ["rate_limit", "timeout", "invalid_report", "null_choices"])
def test_groq_failures_use_gemini_without_logging_secrets(monkeypatch, caplog, failure):
    import json

    def post(url, **kwargs):
        if "groq.com" in url:
            if failure == "timeout":
                raise httpx.ReadTimeout("test-groq-secret")
            return httpx.Response(
                429 if failure == "rate_limit" else 200,
                json={"choices": None}
                if failure == "null_choices"
                else {"error": "test-groq-secret"},
                request=httpx.Request("POST", url),
            )
        assert "test-gemini-secret" not in url
        assert kwargs["headers"]["x-goog-api-key"] == "test-gemini-secret"
        schema = kwargs["json"]["generationConfig"]["responseSchema"]
        assert "$defs" not in schema and schema["type"] == "object"
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(REPORT)}]}}]},
            request=httpx.Request("POST", url),
        )

    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(httpx, "post", post)
    client = HostedReportClient(config())
    assert client.generate_report("Structured evidence only.").findings
    assert client.last_provider == "Gemini"
    assert "test-groq-secret" not in caplog.text
    assert "test-gemini-secret" not in caplog.text


def test_both_hosted_providers_fail_closed(monkeypatch):
    def post(url, **kwargs):
        raise httpx.ConnectError("Unavailable")

    monkeypatch.setattr(httpx, "post", post)
    client = HostedReportClient(config())
    with pytest.raises(LlmUnavailableError, match="Configured narration"):
        client.generate_report("Evidence")
    assert client.last_provider is None


def test_absent_credentials_do_not_claim_availability():
    client = HostedReportClient(LlmConfig())
    assert not client.is_available()
    assert "test-groq-secret" not in repr(config())
