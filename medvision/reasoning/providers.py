"""Local-only report narration. No hosted provider or external fallback."""

from typing import Protocol

from medvision.reasoning.llm import OllamaClient
from medvision.reasoning.schema import LLMReport


class ReportClient(Protocol):
    def is_available(self) -> bool: ...
    def generate_report(self, prompt: str) -> LLMReport: ...


def create_report_client() -> ReportClient:
    return OllamaClient()
