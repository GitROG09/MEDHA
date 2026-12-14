from dataclasses import dataclass
from typing import Any, Optional

from config.settings import LLM_PROVIDER, validate_settings
from core.providers.base import BaseLLMClient
from core.providers.gemini_client import GeminiClient
from core.providers.groq_client import GroqClient
from utils.token_tracker import TokenTracker


@dataclass(frozen=True)
class StageLLMClients:
    planner_client: BaseLLMClient
    specialist_client: BaseLLMClient
    synthesizer_client: BaseLLMClient


_STAGE_PROVIDER_ROUTES = {
    "groq": ("groq", "groq", "groq"),
    "gemini": ("gemini", "gemini", "gemini"),
    "groq_gemini": ("groq", "gemini", "groq"),
}


def create_llm_client(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    default_model: Optional[str] = None,
    token_tracker: Optional[TokenTracker] = None,
    client: Optional[Any] = None,
) -> BaseLLMClient:
    """Factory creating the appropriate LLM client based on the requested or configured provider."""
    target_provider = (provider or LLM_PROVIDER or "groq").lower().strip()

    if target_provider == "groq":
        return GroqClient(
            api_key=api_key,
            default_model=default_model,
            token_tracker=token_tracker,
            client=client,
        )
    elif target_provider == "gemini":
        return GeminiClient(
            api_key=api_key,
            default_model=default_model,
            token_tracker=token_tracker,
            client=client,
        )
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{target_provider}'. Supported providers are 'groq' and 'gemini'."
        )


def create_stage_clients(
    provider: str,
    token_tracker: Optional[TokenTracker] = None,
) -> StageLLMClients:
    """Create and reuse clients for the provider's configured orchestration stages."""
    route = _STAGE_PROVIDER_ROUTES.get(provider.lower().strip())
    if route is None:
        raise ValueError(f"Unsupported stage provider route: '{provider}'.")

    tracker = token_tracker or TokenTracker(name=f"medha_{provider}_stages")
    clients_by_provider: dict[str, BaseLLMClient] = {}
    stage_clients = []
    for stage_provider in route:
        if stage_provider not in clients_by_provider:
            clients_by_provider[stage_provider] = create_llm_client(
                provider=stage_provider,
                token_tracker=tracker,
            )
        stage_clients.append(clients_by_provider[stage_provider])
    return StageLLMClients(*stage_clients)


class LLMClient:
    """Global manager and singleton provider router for MEDHA."""

    _instance: Optional[BaseLLMClient] = None

    @classmethod
    def get_instance(cls, provider: Optional[str] = None) -> BaseLLMClient:
        """Get or initialize the singleton LLM client for the active provider."""
        if cls._instance is None:
            validate_settings()
            cls._instance = create_llm_client(provider=provider)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance."""
        cls._instance = None
        GroqClient.reset_instance()
        GeminiClient.reset_instance()


def get_llm_client(provider: Optional[str] = None) -> BaseLLMClient:
    """Convenience accessor for the global LLM client."""
    return LLMClient.get_instance(provider=provider)


__all__ = [
    "BaseLLMClient",
    "GroqClient",
    "GeminiClient",
    "LLMClient",
    "create_llm_client",
    "create_stage_clients",
    "StageLLMClients",
    "get_llm_client",
]
