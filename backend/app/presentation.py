"""Read legacy analyses without rewriting their original report or diagnosis ranking."""

from backend.app.db import AnalysisRecord
from medvision.config import get_labels_map, get_settings
from medvision.kg.build import build_graph
from medvision.pipeline import AnalysisResult
from medvision.reasoning.verifier import verify


def stored_analysis(record: AnalysisRecord) -> AnalysisResult:
    result = AnalysisResult.model_validate_json(record.result_json)
    if result.grounding.checked_statements is None:
        graph = build_graph(get_settings().paths.resolve("kg_ontology_dir"), get_labels_map())
        result.grounding = verify(result.report, result.evidence, graph)
    return result
