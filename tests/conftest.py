import pytest

from config import settings


@pytest.fixture(autouse=True)
def allow_mocked_provider_requests(monkeypatch):
    """Keep the offline suite on explicit, synthetic free-tier allowlists only."""
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", True)
    monkeypatch.setattr(settings, "MEDHA_GROQ_FREE_TIER_CONFIRMED", True)
    monkeypatch.setattr(settings, "MEDHA_GEMINI_FREE_TIER_CONFIRMED", True)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "offline-test-key")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "offline-test-key")
    monkeypatch.setattr(settings, "GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(
        settings,
        "MEDHA_GROQ_FREE_MODELS",
        ("openai/gpt-oss-20b", "m", "mock-groq-model", "groq-mock", "groq-model"),
    )
    monkeypatch.setattr(
        settings,
        "MEDHA_GEMINI_FREE_MODELS",
        (
            "gemini-3.8-flash",
            "mock-model",
            "mock-model-7",
            "mock-gemini-model",
            "gemini-mock",
            "gemini-model",
            "target-model",
        ),
    )
