"""Central configuration loader for MEDVISION.

All tunables (paths, thresholds, model names, k-values) live in configs/default.yaml so that
no module hardcodes a magic number. Environment variables prefixed MEDVISION__ override nested
keys using double-underscore separators, e.g. MEDVISION__VISION__WEIGHTS=... overrides
vision.weights. This keeps local dev, CI and Docker consistent without editing YAML.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class PathsConfig(BaseModel):
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    kg_dir: str = "data/kg"
    chroma_dir: str = "data/chroma"
    models_dir: str = "data/models"
    uploads_dir: str = "data/uploads"
    kg_ontology_dir: str = "kg/ontology"
    labels_config: str = "configs/labels.yaml"

    def resolve(self, key: str) -> Path:
        return REPO_ROOT / getattr(self, key)


class DeviceConfig(BaseModel):
    prefer: list[str] = ["mps", "cuda", "cpu"]


class VisionConfig(BaseModel):
    classifier: str = "torchxrayvision"
    weights: str = "densenet121-res224-all"
    input_resolution: int = 224
    default_pos_threshold: float = 0.5
    default_uncertain_threshold: float = 0.3


class GradCamConfig(BaseModel):
    target_layer: str = "features.denseblock4"


class QcConfig(BaseModel):
    min_resolution: int = 128
    max_color_variance: float = 8.0
    min_contrast_std: float = 15.0
    aspect_ratio_min: float = 0.4
    aspect_ratio_max: float = 2.5
    ood_similarity_threshold: float = 0.22  # reserved for a future BiomedCLIP-based check (T16)


class KgReasoningConfig(BaseModel):
    top_k_differentials: int = 3
    contradiction_penalty_weight: float = 1.0
    activation_threshold: float = 0.3


class KgConfig(BaseModel):
    reasoning: KgReasoningConfig = KgReasoningConfig()


class RetrievalConfig(BaseModel):
    top_k_nodes: int = 5
    top_k_snippets: int = 5
    top_k_cases: int = 5
    cases_in_prompt: int = 3


class LlmConfig(BaseModel):
    provider: Literal["ollama", "hosted"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "gemma3:4b"
    temperature: float = 0.1
    timeout_s: int = 60
    max_retries: int = 2
    grounding_regenerate_threshold: float = 0.8
    num_ctx: int = 8192
    num_predict: int = 2048
    num_thread: int = 2
    keep_alive: str = "10m"
    groq_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    gemini_model: str = "gemini-3.5-flash-lite"
    hosted_timeout_s: int = 40
    hosted_max_tokens: int = 4096
    ollama_fallback: bool = False


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_mb: int = 20
    allowed_extensions: list[str] = [".png", ".jpg", ".jpeg", ".dcm"]
    pdf_max_heatmaps: int = 3
    feedback_max_comment_chars: int = 2000


class DicomConfig(BaseModel):
    allowed_modalities: list[str] = ["CR", "DX"]
    rejected_view_positions: list[str] = ["LL", "RL", "LAT", "LATERAL"]
    fallback_percentiles: tuple[float, float] = (0.5, 99.5)
    chest_body_parts: list[str] = ["CHEST", "THORAX", "LUNG", "RIB", "HEART"]


class IoConfig(BaseModel):
    dicom: DicomConfig = DicomConfig()


class AlignConfig(BaseModel):
    feature_dim: int = 1024  # pooled DenseNet-121 feature size
    embed_dim: int = 128
    hidden_dim: int = 256
    gnn_layers: int = 2
    gnn_heads: int = 4
    dropout: float = 0.2
    init_temperature: float = 0.07
    node_loss_weight: float = 0.5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 80
    patience: int = 12
    batch_size: int = 256
    seed: int = 0
    features_file: str = "nih_features.npz"
    checkpoint_file: str = "alignment.pt"
    nih_dir: str = "data/raw/nih"
    chroma_collection_nodes: str = "kg_nodes"
    chroma_collection_cases: str = "cases"
    min_positives_for_auroc: int = 20


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEDVISION__",
        env_nested_delimiter="__",
        env_file=REPO_ROOT / ".env",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        # YAML values enter through __init__; deployment environment must win.
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    paths: PathsConfig = PathsConfig()
    device: DeviceConfig = DeviceConfig()
    vision: VisionConfig = VisionConfig()
    gradcam: GradCamConfig = GradCamConfig()
    qc: QcConfig = QcConfig()
    kg: KgConfig = KgConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    llm: LlmConfig = LlmConfig()
    api: ApiConfig = ApiConfig()
    io: IoConfig = IoConfig()
    align: AlignConfig = AlignConfig()
    disclaimer: str = "Research prototype. Not for clinical use."


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings(config_path: str | Path = REPO_ROOT / "configs" / "default.yaml") -> Settings:
    """Load settings from YAML, then let environment variables override individual fields."""
    raw = _load_yaml(Path(config_path))
    return Settings(**raw)


@lru_cache(maxsize=1)
def get_labels_map() -> dict[str, str]:
    """Load the torchxrayvision-label -> KG-node-id mapping from configs/labels.yaml."""
    settings = get_settings()
    path = settings.paths.resolve("labels_config")
    raw = _load_yaml(path)
    return raw.get("label_to_node", {})


def get_device(prefer: list[str] | None = None) -> Literal["mps", "cuda", "cpu"]:
    """Pick the best available torch device, trying `prefer` order (default: mps, cuda, cpu)."""
    import torch

    order = prefer or get_settings().device.prefer
    for name in order:
        mps_backend = getattr(torch.backends, "mps", None)
        if name == "mps" and mps_backend is not None and mps_backend.is_available():
            return "mps"
        if name == "cuda" and torch.cuda.is_available():
            return "cuda"
        if name == "cpu":
            return "cpu"
    return "cpu"
