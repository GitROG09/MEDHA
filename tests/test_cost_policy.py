import asyncio
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from api.execution_manager import WebExecutionManager
from api.schemas import ExecutionSubmission
from api.app import create_app
from config import settings
from core.providers.gemini_client import GeminiClient
from core.providers.groq_client import GroqClient
from core.orchestrator import MedhaOrchestrator
from utils.cost_policy import ExecutionBudget, active_execution_budget, budgeted_execution, execution_budget_scope
from utils.retry import (
    LLMBudgetExceededError,
    LLMCostPolicyError,
    LLMQuotaExhaustedError,
    LLMQuotaStateUnknownError,
    LLMRateLimitError,
    classify_error,
)
from utils.token_tracker import TokenTracker


def _client(provider, tracker=None):
    sdk = MagicMock()
    if provider == "groq":
        sdk.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=None,
            )
        )
        client = GroqClient(
            api_key="offline-mock-key",
            default_model="openai/gpt-oss-20b",
            token_tracker=tracker or TokenTracker(name="cost-policy-test"),
            client=sdk,
        )
    else:
        sdk.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(text="ok", usage_metadata=None)
        )
        client = GeminiClient(
            api_key="offline-mock-key",
            default_model="gemini-3.8-flash",
            token_tracker=tracker or TokenTracker(name="cost-policy-test"),
            client=sdk,
        )
    return client, sdk


@pytest.mark.asyncio
async def test_deliberation_token_limit_shares_reservations_and_releases_cancellation():
    budget = ExecutionBudget(max_requests=5, max_input_tokens=100, max_output_tokens_per_call=50, max_total_tokens=100)
    async with budget.token_limit(20):
        first = await budget.reserve("groq", 5, 5)
        with pytest.raises(LLMBudgetExceededError):
            await budget.reserve("gemini", 6, 5)
        await first.release_if_uncommitted()
        reservations = await asyncio.gather(
            budget.reserve("groq", 6, 5),
            budget.reserve("gemini", 6, 5),
            return_exceptions=True,
        )
        assert sum(isinstance(item, LLMBudgetExceededError) for item in reservations) == 1
        assert await budget.remaining() == (4, 89)
        for item in reservations:
            if not isinstance(item, Exception):
                await item.release_if_uncommitted()
        assert await budget.remaining() == (5, 100)

        reserved = asyncio.Event()

        async def cancelled_request():
            reservation = await budget.reserve("groq", 5, 5)
            try:
                reserved.set()
                await asyncio.Event().wait()
            finally:
                await reservation.release_if_uncommitted()

        task = asyncio.create_task(cancelled_request())
        await reserved.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await budget.remaining() == (5, 100)
        again = await budget.reserve("groq", 10, 10)
        await again.release_if_uncommitted()


@pytest.mark.asyncio
async def test_nested_budgeted_execution_reuses_active_budget():
    @budgeted_execution
    async def independent():
        return active_execution_budget()

    @budgeted_execution
    async def outer():
        return await independent(), active_execution_budget()

    @partial(budgeted_execution, reuse_existing=True)
    async def inner():
        return active_execution_budget()

    async with execution_budget_scope() as budget:
        assert await inner() is budget
        nested, outer_budget = await outer()
        assert nested is not outer_budget


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["groq", "gemini"])
async def test_contract_token_limit_blocks_provider_at_shared_request_guard(provider):
    client, sdk = _client(provider)
    async with execution_budget_scope() as budget:
        async with budget.token_limit(1):
            with pytest.raises(LLMBudgetExceededError, match="deliberation token limit"):
                await client.generate_text("Synthetic prompt", max_tokens=10, max_retries=0)
    if provider == "groq":
        sdk.chat.completions.create.assert_not_awaited()
    else:
        sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["groq", "gemini"])
async def test_disabled_zero_cost_policy_blocks_direct_provider_request(monkeypatch, provider):
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", False)
    client, sdk = _client(provider)

    with pytest.raises(LLMCostPolicyError, match="zero-cost policy is disabled"):
        await client.generate_text("Never send this", max_retries=0)

    if provider == "groq":
        sdk.chat.completions.create.assert_not_awaited()
    else:
        sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("confirmed_name", "models_name", "reason"),
    [
        ("MEDHA_GROQ_FREE_TIER_CONFIRMED", "MEDHA_GROQ_FREE_MODELS", "not explicitly allowlisted"),
        ("MEDHA_GEMINI_FREE_TIER_CONFIRMED", "MEDHA_GEMINI_FREE_MODELS", "not explicitly allowlisted"),
    ],
)
async def test_unknown_model_pricing_is_rejected(monkeypatch, confirmed_name, models_name, reason):
    provider = "groq" if "GROQ" in confirmed_name else "gemini"
    monkeypatch.setattr(settings, confirmed_name, True)
    monkeypatch.setattr(settings, models_name, ())
    client, sdk = _client(provider)

    with pytest.raises(LLMCostPolicyError, match=reason):
        await client.generate_text("No unknown model may run", max_retries=0)

    if provider == "groq":
        sdk.chat.completions.create.assert_not_awaited()
    else:
        sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "permission"),
    [("groq", "MEDHA_GROQ_FREE_TIER_CONFIRMED"), ("gemini", "MEDHA_GEMINI_FREE_TIER_CONFIRMED")],
)
async def test_missing_free_tier_permission_is_rejected(monkeypatch, provider, permission):
    monkeypatch.setattr(settings, permission, False)
    client, sdk = _client(provider)

    with pytest.raises(LLMCostPolicyError, match="has not been explicitly confirmed"):
        await client.generate_text("No permission, no request", max_retries=0)

    if provider == "groq":
        sdk.chat.completions.create.assert_not_awaited()
    else:
        sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_each_groq_wire_attempt_passes_through_central_guard(monkeypatch):
    import core.providers.base as base_module

    sdk = MagicMock()
    sdk.chat.completions.create = AsyncMock(
        side_effect=[
            Exception("response_format json_object unsupported"),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":"ok"}'))],
                usage=None,
            ),
        ]
    )
    from pydantic import BaseModel

    class Output(BaseModel):
        value: str

    client = GroqClient(api_key="offline-mock-key", default_model="openai/gpt-oss-20b", client=sdk)
    original_guard = base_module.require_provider_readiness
    guarded = []

    def record_guard(provider, model, api_key):
        guarded.append((provider, model))
        original_guard(provider, model, api_key)

    monkeypatch.setattr(base_module, "require_provider_readiness", record_guard)
    answer = await client.generate_structured("structured task", Output, max_retries=0)

    assert answer.value == "ok"
    assert guarded == [
        ("groq", "openai/gpt-oss-20b"),
        ("groq", "openai/gpt-oss-20b"),
    ]
    assert sdk.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_gemini_request_passes_through_central_guard(monkeypatch):
    import core.providers.base as base_module

    client, sdk = _client("gemini")
    original_guard = base_module.require_provider_readiness
    guarded = []

    def record_guard(provider, model, api_key):
        guarded.append((provider, model))
        original_guard(provider, model, api_key)

    monkeypatch.setattr(base_module, "require_provider_readiness", record_guard)

    assert await client.generate_text("a Gemini prompt", max_retries=0) == "ok"
    assert guarded == [("gemini", "gemini-3.8-flash")]
    sdk.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_combined_submission_stops_when_either_provider_is_not_ready(monkeypatch):
    monkeypatch.setattr(settings, "MEDHA_GEMINI_FREE_TIER_CONFIRMED", False)
    manager = WebExecutionManager(orchestrator_factory=lambda _: pytest.fail("must not start"))

    with pytest.raises(ValueError, match="gemini free-tier access has not been explicitly confirmed"):
        await manager.submit(
            ExecutionSubmission(task="Combined route must be all-or-nothing", provider="groq_gemini")
        )


@pytest.mark.asyncio
async def test_cli_mcp_and_api_cannot_bypass_disabled_policy(monkeypatch):
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", False)
    import main
    from mcp_server.tools import run_medha_task_impl

    cli_client, cli_sdk = _client("gemini")
    cli_orchestrator = MedhaOrchestrator(llm_client=cli_client)
    monkeypatch.setattr(main, "validate_settings", lambda: True)
    monkeypatch.setattr(main, "MedhaOrchestrator", lambda **_: cli_orchestrator)
    await main.run_single_task("CLI guard test")

    mcp_client, mcp_sdk = _client("gemini")
    mcp_result = await run_medha_task_impl(
        "MCP guard test",
        orchestrator=MedhaOrchestrator(llm_client=mcp_client),
    )
    assert mcp_result["status"] == "FAILED"

    manager = WebExecutionManager(orchestrator_factory=lambda _: pytest.fail("API must reject before execution"))
    app = create_app(manager=manager)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        response = client.post(
            "/api/executions",
            json={"task": "API guard test", "provider": "gemini"},
        )

    assert response.status_code == 422
    assert "zero-cost policy is disabled" in response.text
    cli_sdk.aio.models.generate_content.assert_not_awaited()
    mcp_sdk.aio.models.generate_content.assert_not_awaited()


def test_streamlit_cannot_bypass_disabled_policy(monkeypatch):
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", False)
    import ui_app

    provider_client, sdk = _client("gemini")
    orchestrator = MedhaOrchestrator(llm_client=provider_client)
    monkeypatch.setattr(
        ui_app,
        "create_pipeline_clients",
        lambda _: SimpleNamespace(
            planner_client=provider_client,
            specialist_client=provider_client,
            synthesizer_client=provider_client,
        ),
    )
    monkeypatch.setattr(ui_app, "MedhaOrchestrator", lambda **_: orchestrator)

    result = ui_app.run_project_task("Streamlit guard test", "gemini", [], [])

    assert result["status"] == "FAILED"
    assert "zero-cost policy is disabled" in result["error"]
    sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_quota_exhaustion_stops_other_provider_without_switching():
    groq, groq_sdk = _client("groq")
    gemini, gemini_sdk = _client("gemini")
    groq_sdk.chat.completions.create = AsyncMock(
        side_effect=LLMQuotaExhaustedError("daily quota")
    )

    async with execution_budget_scope():
        with pytest.raises(LLMQuotaExhaustedError):
            await groq.generate_text("quota response", max_retries=3)
        with pytest.raises(LLMCostPolicyError, match="stopped safely"):
            await gemini.generate_text("do not switch", max_retries=0)

    groq_sdk.chat.completions.create.assert_awaited_once()
    gemini_sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_rate_limit_retries_stop_later_provider_requests(monkeypatch):
    monkeypatch.setattr("core.providers.groq_client.INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr("core.providers.groq_client.MAX_RETRY_DELAY", 0)
    groq, groq_sdk = _client("groq")
    gemini, gemini_sdk = _client("gemini")
    groq_sdk.chat.completions.create = AsyncMock(
        side_effect=RuntimeError("429 rate limit on requests per minute")
    )

    async with execution_budget_scope():
        with pytest.raises(LLMRateLimitError):
            await groq.generate_text("bounded rate limit", max_retries=1)
        with pytest.raises(LLMCostPolicyError, match="stopped safely"):
            await gemini.generate_text("no cross-provider continuation", max_retries=0)

    assert groq_sdk.chat.completions.create.await_count == 2
    gemini_sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_attempts_cannot_exceed_shared_request_budget(monkeypatch):
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 2)
    monkeypatch.setattr("core.providers.groq_client.INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr("core.providers.groq_client.MAX_RETRY_DELAY", 0)
    client, sdk = _client("groq")
    sdk.chat.completions.create = AsyncMock(side_effect=RuntimeError("503 temporary unavailable"))

    async with execution_budget_scope():
        with pytest.raises(LLMBudgetExceededError, match="request budget exhausted"):
            await client.generate_text("retry within shared cap", max_retries=10)

    assert sdk.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_parallel_requests_share_atomic_request_and_token_budget(monkeypatch):
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 2)
    monkeypatch.setattr(settings, "MAX_INPUT_TOKENS_PER_TASK", 1000)
    monkeypatch.setattr(settings, "MAX_TOTAL_TOKENS_PER_TASK", 10000)
    client, sdk = _client("gemini")

    async def slow_response(**_kwargs):
        await asyncio.sleep(0.02)
        return SimpleNamespace(text="ok", usage_metadata=None)

    sdk.aio.models.generate_content = AsyncMock(side_effect=slow_response)

    async with execution_budget_scope():
        results = await asyncio.gather(
            *(client.generate_text(f"parallel {index}", max_retries=0) for index in range(6)),
            return_exceptions=True,
        )

    assert sum(isinstance(result, str) for result in results) == 2
    assert sum(isinstance(result, LLMBudgetExceededError) for result in results) == 4
    assert sdk.aio.models.generate_content.await_count == 2


@pytest.mark.asyncio
async def test_parallel_token_reservations_cannot_exceed_execution_input_budget(monkeypatch):
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 10)
    monkeypatch.setattr(settings, "MAX_INPUT_TOKENS_PER_TASK", 15)
    monkeypatch.setattr(settings, "MAX_TOTAL_TOKENS_PER_TASK", 10000)
    client, sdk = _client("gemini")
    sdk.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="ok", usage_metadata=None)
    )

    async with execution_budget_scope():
        results = await asyncio.gather(
            *(client.generate_text("x" * 20, max_retries=0) for _ in range(5)),
            return_exceptions=True,
        )

    assert sum(isinstance(result, str) for result in results) == 1
    assert sum(isinstance(result, LLMBudgetExceededError) for result in results) == 4
    sdk.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_uncommitted_request_releases_budget_reservation():
    client, sdk = _client("gemini")
    entered_provider_call = asyncio.Event()

    @asynccontextmanager
    async def hold_provider_call(**_kwargs):
        entered_provider_call.set()
        await asyncio.Event().wait()
        yield None

    client.provider_call = hold_provider_call
    async with execution_budget_scope() as budget:
        cancelled = asyncio.create_task(client.generate_text("cancel before wire send", max_retries=0))
        await entered_provider_call.wait()
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)

        next_reservation = await budget.reserve("gemini", 5, 5)
        next_reservation.commit()
        await next_reservation.release_if_uncommitted()

    sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("429 daily quota exhausted"), LLMQuotaExhaustedError),
        (RuntimeError("429 rate limit on requests per minute"), LLMRateLimitError),
        (RuntimeError("429 request limit"), LLMQuotaStateUnknownError),
    ],
)
def test_provider_quota_state_is_classified_without_guessing(error, expected):
    retryable, classified = classify_error(error)

    assert isinstance(classified, expected)
    assert retryable is isinstance(classified, LLMRateLimitError)
