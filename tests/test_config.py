from medvision.config import get_device, get_labels_map, get_settings


def test_settings_load_defaults():
    settings = get_settings()
    assert settings.vision.weights == "densenet121-res224-all"
    assert settings.kg.reasoning.top_k_differentials == 3
    assert settings.disclaimer  # never empty


def test_labels_map_has_entries():
    labels = get_labels_map()
    assert "Effusion" in labels
    assert labels["Effusion"] == "F_EFFUSION"
    assert len(labels) == 18


def test_get_device_returns_valid_choice():
    device = get_device()
    assert device in {"mps", "cuda", "cpu"}


def test_nested_environment_overrides_yaml(monkeypatch):
    monkeypatch.setenv("MEDVISION__LLM__BASE_URL", "http://private-llm:11434")
    monkeypatch.setenv("MEDVISION__LLM__TIMEOUT_S", "120")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.llm.base_url == "http://private-llm:11434"
        assert settings.llm.timeout_s == 120
        assert settings.llm.model == "gemma3:4b"
        assert settings.vision.weights == "densenet121-res224-all"
    finally:
        get_settings.cache_clear()
