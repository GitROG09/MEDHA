import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import settings
from core.llm_client import GeminiClient
from core.orchestrator import MedhaOrchestrator
from utils.retry import LLMQuotaExhaustedError
from utils.token_tracker import TokenTracker


def _response(text="A concise answer.", usage=(12, 7, 19)):
    usage_metadata = None
    if usage is not None:
        usage_metadata = SimpleNamespace(
            prompt_token_count=usage[0],
            candidates_token_count=usage[1],
            total_token_count=usage[2],
        )
    return SimpleNamespace(
        text=text,
        parsed=None,
        usage_metadata=usage_metadata,
        model="mock-gemini-model",
    )


def _orchestrator(mock_sdk, *, timeout=10.0, tracker=None):
    client = GeminiClient(
        api_key="mock-key",
        default_model="mock-gemini-model",
        token_tracker=tracker or TokenTracker(name="single-pass-test"),
        client=mock_sdk,
    )
    return MedhaOrchestrator(
        llm_client=client,
        timeout_seconds=timeout,
        storage_mode="ephemeral",
        execution_mode="full",
    )


@pytest.mark.asyncio
async def test_successful_task_uses_exactly_one_generation_call_and_reports_provider_usage():
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock(return_value=_response())
    events = []
    orchestrator = _orchestrator(sdk)

    result = await orchestrator._run_single_pass_task("Explain a simple cache strategy", event_callback=events.append)

    assert result.status == "SUCCESS"
    assert result.final_answer == "A concise answer."
    assert result.request_count == 1
    assert result.retry_count == 0
    assert result.provider == "gemini"
    assert result.model == "mock-gemini-model"
    assert result.input_tokens == 12
    assert result.output_tokens == 7
    assert result.token_usage == 19
    assert result.token_usage_source == "provider_reported"
    assert result.task_plan is None
    assert result.claims == []
    assert result.verification_report["status"] == "NOT_PERFORMED"
    assert {event["event_type"] for event in events} >= {
        "execution_started",
        "generation_started",
        "generation_completed",
        "execution_completed",
    }
    sdk.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_success_without_provider_usage_is_clearly_estimated():
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock(return_value=_response(usage=None))
    result = await _orchestrator(sdk)._run_single_pass_task("Explain a cache")

    assert result.status == "SUCCESS"
    assert result.token_usage_source == "estimated"
    assert result.input_tokens is not None
    assert result.output_tokens is not None
    assert result.token_usage == result.input_tokens + result.output_tokens


@pytest.mark.asyncio
async def test_empty_input_is_rejected_without_provider_call():
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock()
    result = await _orchestrator(sdk)._run_single_pass_task("   ")

    assert result.status == "FAILED"
    assert result.request_count == 0
    assert "cannot be empty" in result.error
    sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_estimated_input_budget_is_enforced_before_provider_call(monkeypatch):
    monkeypatch.setattr(settings, "MAX_INPUT_TOKENS_PER_TASK", 2)
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock()
    result = await _orchestrator(sdk)._run_single_pass_task("A task that is larger than two estimated tokens")

    assert result.status == "FAILED"
    assert result.request_count == 0
    assert "MAX_INPUT_TOKENS_PER_TASK" in result.error
    sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_generation_timeout_returns_failed_result():
    sdk = MagicMock()

    async def hang(**kwargs):
        await asyncio.Event().wait()

    sdk.aio.models.generate_content = AsyncMock(side_effect=hang)
    result = await _orchestrator(sdk, timeout=0.02)._run_single_pass_task("Answer before the deadline")

    assert result.status == "FAILED"
    assert result.request_count == 1
    assert result.error


@pytest.mark.asyncio
async def test_quota_exhaustion_stops_without_provider_fallback():
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock(
        side_effect=LLMQuotaExhaustedError("daily quota exhausted")
    )
    result = await _orchestrator(sdk)._run_single_pass_task("Do not switch providers")

    assert result.status == "FAILED"
    assert result.request_count == 1
    assert result.error == "The selected provider quota is exhausted."
    sdk.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_transient_503_retries_are_bounded_and_counted(monkeypatch):
    class MockServerError(Exception):
        code = 503

    monkeypatch.setattr(settings, "MAX_RETRIES", 1)
    monkeypatch.setattr("core.providers.gemini_client.INITIAL_RETRY_DELAY", 0)
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock(side_effect=[
        MockServerError("503 temporary unavailable"),
        _response("Recovered answer", usage=(8, 4, 12)),
    ])

    result = await _orchestrator(sdk)._run_single_pass_task("Retry only the transient failure")

    assert result.status == "SUCCESS"
    assert result.request_count == 2
    assert result.retry_count == 1
    assert sdk.aio.models.generate_content.await_count == 2
