import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from benchmark.baseline import SingleAgentBaseline
from benchmark.medha_runner import MedhaBenchmarkRunner
from config import settings
from core.providers.groq_client import GroqClient
from utils.cost_policy import (
    ExecutionBudget,
    active_execution_budget,
    budgeted_execution,
    execution_budget_scope,
    evaluation_budget_scope,
)
from utils.retry import LLMBudgetExceededError, LLMCostPolicyError, LLMRateLimitError
from utils.token_tracker import TokenTracker


def _response(
    content="mock answer",
    *,
    input_tokens=3,
    output_tokens=2,
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


def _groq_client(*, tracker_name="evaluation-budget-test", side_effect=None):
    sdk = MagicMock()
    sdk.chat.completions.create = AsyncMock(
        side_effect=side_effect if side_effect is not None else [_response()]
    )
    client = GroqClient(
        api_key="offline-mock-key",
        default_model="openai/gpt-oss-20b",
        token_tracker=TokenTracker(name=tracker_name),
        client=sdk,
    )
    return client, sdk


def test_evaluation_budget_factory_cannot_exceed_phase_limits():
    budget = ExecutionBudget.for_evaluation(max_requests=100, max_total_tokens=100_000)

    assert budget.max_requests <= 16
    assert budget.max_total_tokens <= 12_000
    assert budget.require_reported_usage is True


@pytest.mark.asyncio
async def test_baseline_and_medha_runner_share_one_explicit_budget(monkeypatch):
    baseline_client, _ = _groq_client(tracker_name="evaluation-baseline")
    medha_client, _ = _groq_client(tracker_name="evaluation-medha")
    budget = ExecutionBudget.for_evaluation(max_requests=4, max_total_tokens=12_000)

    baseline = SingleAgentBaseline(llm_client=baseline_client)
    baseline_result = await baseline.run("same benchmark prompt", evaluation_budget=budget)
    after_baseline = await budget.usage_snapshot()

    class ProbeOrchestrator:
        def __init__(self, **_kwargs):
            self.options = _kwargs
            self.client = medha_client
            self.execution_mode_profile = SimpleNamespace(mode=SimpleNamespace(value="lite"))
            self.max_specialists = 2
            self.max_concurrency = 1
            self.max_repair_iterations = 0

        async def run_task(self, task):
            return await self.client.generate_text(task, max_retries=0, max_tokens=8)

    monkeypatch.setattr("benchmark.medha_runner.MedhaOrchestrator", ProbeOrchestrator)
    medha = MedhaBenchmarkRunner(
        llm_client=medha_client,
        execution_mode="lite",
        max_specialists=2,
        max_concurrency=1,
        max_repair_iterations=0,
    )
    answer = await medha.run("same benchmark prompt", evaluation_budget=budget)
    final_usage = await budget.usage_snapshot()

    assert baseline_result.success is True
    assert after_baseline["requests"] == 1
    assert answer == "mock answer"
    assert final_usage["requests"] == 2
    assert final_usage["total_tokens"] == 10
    assert final_usage["stopped_reason"] is None


@pytest.mark.asyncio
async def test_shared_budget_is_not_reset_between_baseline_and_medha(monkeypatch):
    baseline_client, baseline_sdk = _groq_client(tracker_name="evaluation-baseline-limit")
    medha_client, medha_sdk = _groq_client(tracker_name="evaluation-medha-limit")
    budget = ExecutionBudget.for_evaluation(max_requests=1, max_total_tokens=12_000)
    baseline = SingleAgentBaseline(llm_client=baseline_client)

    class PartialOrchestrator:
        def __init__(self, **_kwargs):
            self.options = _kwargs
            self.client = medha_client
            self.execution_mode_profile = SimpleNamespace(mode=SimpleNamespace(value="lite"))
            self.max_specialists = 2
            self.max_concurrency = 1
            self.max_repair_iterations = 0

        async def run_task(self, task):
            try:
                await self.client.generate_text(task, max_retries=0, max_tokens=8)
            except LLMBudgetExceededError:
                return SimpleNamespace(
                    status="PARTIAL_FAILURE",
                    task_results=[SimpleNamespace(output="retained specialist result")],
                )
            raise AssertionError("The evaluation budget should reject the second request.")

    monkeypatch.setattr("benchmark.medha_runner.MedhaOrchestrator", PartialOrchestrator)
    medha = MedhaBenchmarkRunner(llm_client=medha_client, execution_mode="lite")

    result = await baseline.run("baseline prompt", evaluation_budget=budget)
    partial_result = await medha.run("MEDHA prompt", evaluation_budget=budget)

    assert result.success is True
    assert partial_result.status == "PARTIAL_FAILURE"
    assert partial_result.task_results[0].output == "retained specialist result"
    baseline_sdk.chat.completions.create.assert_awaited_once()
    medha_sdk.chat.completions.create.assert_not_awaited()
    assert (await budget.usage_snapshot())["requests"] == 1


@pytest.mark.asyncio
async def test_request_reservations_are_atomic_under_concurrency():
    budget = ExecutionBudget.for_evaluation(max_requests=1, max_total_tokens=100)
    reservations = await asyncio.gather(
        budget.reserve("groq", 2, 2),
        budget.reserve("gemini", 2, 2),
        return_exceptions=True,
    )

    successful = [item for item in reservations if not isinstance(item, Exception)]
    failures = [item for item in reservations if isinstance(item, Exception)]
    assert len(successful) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], LLMBudgetExceededError)
    await successful[0].release_if_uncommitted()
    assert (await budget.usage_snapshot())["requests"] == 0


@pytest.mark.asyncio
async def test_concurrent_token_reservations_cannot_exceed_shared_limit():
    budget = ExecutionBudget.for_evaluation(max_requests=4, max_total_tokens=8)
    reservations = await asyncio.gather(
        budget.reserve("groq", 5, 0),
        budget.reserve("gemini", 5, 0),
        return_exceptions=True,
    )

    successful = [item for item in reservations if not isinstance(item, Exception)]
    failures = [item for item in reservations if isinstance(item, Exception)]
    assert len(successful) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], LLMBudgetExceededError)
    await successful[0].release_if_uncommitted()


@pytest.mark.asyncio
async def test_uncommitted_cancellation_releases_evaluation_reservation():
    budget = ExecutionBudget.for_evaluation(max_requests=1, max_total_tokens=100)
    reserved = asyncio.Event()

    async def cancel_before_dispatch():
        reservation = await budget.reserve("groq", 4, 4)
        try:
            reserved.set()
            await asyncio.Event().wait()
        finally:
            await reservation.release_if_uncommitted()

    task = asyncio.create_task(cancel_before_dispatch())
    await reserved.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (await budget.usage_snapshot())["requests"] == 0


@pytest.mark.asyncio
async def test_token_reservations_reconcile_to_provider_usage():
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)
    reservation = await budget.reserve("groq", 10, 20)
    reservation.commit()

    await reservation.reconcile(3, 4, 7)
    snapshot = await budget.usage_snapshot()

    assert snapshot["requests"] == 1
    assert snapshot["input_tokens"] == 3
    assert snapshot["total_tokens"] == 7
    assert snapshot["tokens_remaining"] == 93


@pytest.mark.asyncio
async def test_reported_token_overrun_stops_later_requests():
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=8)
    reservation = await budget.reserve("groq", 2, 4)
    reservation.commit()

    await reservation.reconcile(5, 5, 10)
    snapshot = await budget.usage_snapshot()

    assert snapshot["total_tokens"] == 10
    assert "exceeded" in snapshot["stopped_reason"]
    with pytest.raises(LLMCostPolicyError, match="stopped safely"):
        await budget.reserve("groq", 1, 1)


@pytest.mark.asyncio
async def test_missing_provider_usage_stops_later_evaluation_requests():
    response_without_usage = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer retained"))],
        usage=None,
    )
    client, sdk = _groq_client(side_effect=[response_without_usage, _response()])
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)

    async with evaluation_budget_scope(budget):
        assert await client.generate_text(
            "first request",
            max_retries=0,
            max_tokens=8,
        ) == "answer retained"
        with pytest.raises(LLMCostPolicyError, match="token usage was not reported"):
            await client.generate_text("second request", max_retries=0, max_tokens=8)

    sdk.chat.completions.create.assert_awaited_once()
    snapshot = await budget.usage_snapshot()
    assert snapshot["requests"] == 1
    assert snapshot["stopped_reason"] is not None


@pytest.mark.asyncio
async def test_failed_provider_attempt_remains_charged_to_shared_budget():
    client, sdk = _groq_client(
        side_effect=RuntimeError("synthetic transport failure"),
    )
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)

    async with evaluation_budget_scope(budget):
        with pytest.raises(Exception):
            await client.generate_text("failed attempt", max_retries=0, max_tokens=8)

    snapshot = await budget.usage_snapshot()
    assert sdk.chat.completions.create.await_count == 1
    assert snapshot["requests"] == 1
    assert snapshot["total_tokens"] > 0


@pytest.mark.asyncio
async def test_retries_are_counted_as_separate_provider_attempts(monkeypatch):
    import core.providers.groq_client as groq_module

    monkeypatch.setattr(groq_module, "INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr(groq_module, "MAX_RETRY_DELAY", 0)
    client, sdk = _groq_client(
        side_effect=[LLMRateLimitError("synthetic rate limit"), _response()]
    )
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)

    async with evaluation_budget_scope(budget):
        assert await client.generate_text(
            "retry once",
            max_retries=1,
            max_tokens=8,
        ) == "mock answer"

    snapshot = await budget.usage_snapshot()
    assert sdk.chat.completions.create.await_count == 2
    assert snapshot["requests"] == 2


@pytest.mark.asyncio
async def test_retry_cannot_exceed_shared_request_limit(monkeypatch):
    import core.providers.groq_client as groq_module

    monkeypatch.setattr(groq_module, "INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr(groq_module, "MAX_RETRY_DELAY", 0)
    client, sdk = _groq_client(
        side_effect=[LLMRateLimitError("synthetic rate limit"), _response()]
    )
    budget = ExecutionBudget.for_evaluation(max_requests=1, max_total_tokens=100)

    async with evaluation_budget_scope(budget):
        with pytest.raises(LLMBudgetExceededError):
            await client.generate_text("retry must be blocked", max_retries=1, max_tokens=8)

    assert sdk.chat.completions.create.await_count == 1
    assert (await budget.usage_snapshot())["requests"] == 1


@pytest.mark.asyncio
async def test_token_limit_exhaustion_blocks_dispatch():
    client, sdk = _groq_client()
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=4)

    async with evaluation_budget_scope(budget):
        with pytest.raises(LLMBudgetExceededError):
            await client.generate_text("too many reserved tokens", max_retries=0)

    sdk.chat.completions.create.assert_not_awaited()
    assert (await budget.usage_snapshot())["requests"] == 0


@pytest.mark.asyncio
async def test_evaluation_budget_keeps_provider_readiness_guard(monkeypatch):
    client, sdk = _groq_client()
    budget = ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", False)

    async with evaluation_budget_scope(budget):
        with pytest.raises(LLMCostPolicyError, match="zero-cost policy is disabled"):
            await client.generate_text("must not dispatch", max_retries=0)

    sdk.chat.completions.create.assert_not_awaited()
    assert (await budget.usage_snapshot())["requests"] == 0


@pytest.mark.asyncio
async def test_budget_decorator_reuses_explicit_evaluation_scope():
    @budgeted_execution
    async def inspect_budget():
        return active_execution_budget()

    async with evaluation_budget_scope(
        ExecutionBudget.for_evaluation(max_requests=2, max_total_tokens=100)
    ):
        active = active_execution_budget()
        assert await inspect_budget() is active


@pytest.mark.asyncio
async def test_normal_decorator_still_creates_its_own_budget_scope():
    @budgeted_execution
    async def inspect_budget():
        return active_execution_budget()

    async with execution_budget_scope() as normal_budget:
        assert await inspect_budget() is not normal_budget
