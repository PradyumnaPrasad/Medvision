"""Server-side narration: Groq first, Gemini second, optional private Ollama last.

Only the structured evidence prompt is transmitted, never the image or patient intake.
Provider failures are logged without response bodies, prompts or credentials.
"""

import json
import logging
from typing import Protocol

import httpx
from pydantic import ValidationError

from medvision.config import LlmConfig, get_settings
from medvision.reasoning.llm import LlmInvalidResponseError, LlmUnavailableError, OllamaClient
from medvision.reasoning.schema import LLMReport

logger = logging.getLogger(__name__)


class ReportClient(Protocol):
    def is_available(self) -> bool: ...
    def generate_report(self, prompt: str) -> LLMReport: ...


def _inline_schema() -> dict:
    schema = LLMReport.model_json_schema()
    definitions = schema.get("$defs", {})

    def expand(value):
        if isinstance(value, list):
            return [expand(v) for v in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            return expand(definitions[value["$ref"].split("/")[-1]])
        return {k: expand(v) for k, v in value.items() if k not in {"$defs", "title"}}

    return expand(schema)


class HostedReportClient:
    def __init__(self, settings: LlmConfig | None = None):
        self.settings = settings or get_settings().llm
        self.last_provider: str | None = None

    def is_available(self) -> bool:
        cfg = self.settings
        return bool(
            cfg.groq_api_key.get_secret_value() or cfg.gemini_api_key.get_secret_value()
        ) or (cfg.ollama_fallback and OllamaClient().is_available())

    def _groq(self, prompt: str) -> LLMReport:
        cfg = self.settings
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + cfg.groq_api_key.get_secret_value()},
            json={
                "model": cfg.groq_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return only JSON matching this schema: "
                        + json.dumps(LLMReport.model_json_schema()),
                    },
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": cfg.temperature,
                "max_completion_tokens": cfg.hosted_max_tokens,
                **(
                    {"reasoning_effort": "low"}
                    if cfg.groq_model.startswith("openai/gpt-oss")
                    else {}
                ),
            },
            timeout=cfg.hosted_timeout_s,
        )
        response.raise_for_status()
        return LLMReport.model_validate_json(response.json()["choices"][0]["message"]["content"])

    def _gemini(self, prompt: str) -> LLMReport:
        cfg = self.settings
        response = httpx.post(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + cfg.gemini_model
            + ":generateContent",
            headers={"x-goog-api-key": cfg.gemini_api_key.get_secret_value()},
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": cfg.temperature,
                    "maxOutputTokens": cfg.hosted_max_tokens,
                    "responseMimeType": "application/json",
                    "responseSchema": _inline_schema(),
                },
            },
            timeout=cfg.hosted_timeout_s,
        )
        response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        return LLMReport.model_validate_json("".join(p.get("text", "") for p in parts))

    def generate_report(self, prompt: str) -> LLMReport:
        self.last_provider = None
        cfg = self.settings
        providers = []
        if cfg.groq_api_key.get_secret_value():
            providers.append(("Groq", self._groq))
        if cfg.gemini_api_key.get_secret_value():
            providers.append(("Gemini", self._gemini))
        if cfg.ollama_fallback:
            providers.append(("Ollama", OllamaClient().generate_report))
        for name, generate in providers:
            try:
                report = generate(prompt)
                self.last_provider = name
                return report
            except httpx.HTTPStatusError as exc:
                logger.warning("%s narration failed (HTTP %d).", name, exc.response.status_code)
            except (
                httpx.HTTPError,
                ValidationError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                LlmUnavailableError,
                LlmInvalidResponseError,
            ):
                logger.warning("%s narration unavailable or returned an invalid report.", name)
        raise LlmUnavailableError("Configured narration providers are unavailable.")


def create_report_client() -> ReportClient:
    return HostedReportClient() if get_settings().llm.provider == "hosted" else OllamaClient()
