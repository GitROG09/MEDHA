import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from benchmark.baseline import SingleAgentBaseline
from benchmark.evaluator import BenchmarkEvaluator
from benchmark.medha_runner import MedhaBenchmarkRunner
from benchmark.paired_evaluation import PairedEvaluationRunner
from config import settings
from core.orchestrator import MedhaResult
from core.providers.base import BaseLLMClient
from core.providers.groq_client import GroqClient
from models.execution_policy import get_execution_mode_profile
from utils.cost_policy import (
    ExecutionBudget,
    ProviderReadiness,
    active_evaluation_budget,
)
from utils.retry import LLMBudgetExceededError
from utils.token_tracker import TokenTracker


def _response(
    content="mock answer",
    *,
    input_tokens=2,
    output_tokens=3,
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


def _client(name, responses=None):
    sdk = MagicMock()
    sdk.chat.completions.create = AsyncMock(
        side_effect=responses if responses is not None else [_response()]
    )
    return (
        GroqClient(
            api_key="offline-mock-key",
            default_model="openai/gpt-oss-20b",
            token_tracker=TokenTracker(name=name),
            client=sdk,
        ),
        sdk,
    )


def _budget_factory(monkeypatch, *, requests=4, tokens=12_000):
    original = ExecutionBudget.for_evaluation.__func__
    created = []

    def create(cls):
        budget = original(cls, max_requests=requests, max_total_tokens=tokens)
        created.append(budget)
        return budget

    monkeypatch.setattr(ExecutionBudget, "for_evaluation", classmethod(create))
    return created


def _set_ready_groq(monkeypatch):
    import benchmark.paired_evaluation as paired_module

    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "offline-mock-key")
    monkeypatch.setattr(settings, "MEDHA_ZERO_COST_POLICY_ENABLED", True)
    monkeypatch.setattr(settings, "MEDHA_GROQ_FREE_TIER_CONFIRMED", True)
    monkeypatch.setattr(settings, "MEDHA_GROQ_FREE_MODELS", ("openai/gpt-oss-20b",))
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 25)
    monkeypatch.setattr(settings, "MAX_TOTAL_TOKENS_PER_TASK", 64_000)
    monkeypatch.setattr(settings, "MAX_INPUT_TOKENS_PER_TASK", 12_000)
    monkeypatch.setattr(settings, "MAX_OUTPUT_TOKENS_PER_CALL", 2_048)
    monkeypatch.setattr(
        paired_module,
        "provider_readiness",
        lambda *args, **kwargs: ProviderReadiness(
            "groq",
            True,
            "ready",
            "Mock readiness only.",
        ),
    )


def _install_probe_orchestrator(monkeypatch, client, *, partial_on_exhaustion=False):
    class ProbeOrchestrator:
        def __init__(self, **kwargs):
            self.client = kwargs["llm_client"]
            self.planner_client = client
            self.specialist_client = client
            self.synthesizer_client = client
            self.execution_mode_profile = get_execution_mode_profile("lite")
            self.max_specialists = kwargs["max_specialists"]
            self.max_concurrency = kwargs["max_concurrency"]
            self.max_repair_iterations = kwargs["max_repair_iterations"]

        async def run_task(self, task):
            answer = await client.generate_text(task, max_retries=0, max_tokens=8)
            if partial_on_exhaustion:
                try:
                    await client.generate_text("one more stage", max_retries=0, max_tokens=8)
                except LLMBudgetExceededError:
                    return MedhaResult(
                        execution_id="partial-exec",
                        task=task,
                        final_answer="Partial MEDHA answer retained.",
                        status="PARTIAL_FAILURE",
                        provider="groq",
                        model=client.default_model,
                        execution_mode="lite",
                        generated_agents=[{"agent_id": "agent_T1"}],
                        task_results=[{
                            "subtask_id": "T1",
                            "status": "COMPLETED",
                            "output": "Completed specialist output retained.",
                        }],
                        claims=[{"claim_id": "claim_1", "status": "UNREVIEWED"}],
                    )
            return MedhaResult(
                execution_id="medha-exec",
                task=task,
                final_answer=answer,
                status="SUCCESS",
                provider="groq",
                model=client.default_model,
                execution_mode="lite",
                generated_agents=[{"agent_id": "agent_T1"}],
                task_results=[{"subtask_id": "T1", "status": "COMPLETED"}],
                verification_report={"verification_status": "COMPLETED"},
            )

    monkeypatch.setattr("benchmark.medha_runner.MedhaOrchestrator", ProbeOrchestrator)


def _runners(monkeypatch, baseline_client, medha_client):
    _install_probe_orchestrator(monkeypatch, medha_client)
    baseline = SingleAgentBaseline(llm_client=baseline_client, model=baseline_client.default_model)
    medha = MedhaBenchmarkRunner(
        llm_client=medha_client,
        execution_mode="lite",
        max_specialists=2,
        max_concurrency=1,
        max_repair_iterations=0,
    )
    return baseline, medha


@pytest.mark.asyncio
async def test_entrypoint_creates_one_budget_and_shares_it_across_independent_clients(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    baseline_client, baseline_sdk = _client("paired-baseline")
    medha_client, medha_sdk = _client("paired-medha")
    baseline, medha = _runners(monkeypatch, baseline_client, medha_client)
    created = _budget_factory(monkeypatch)
    received_budgets = []

    baseline_run = baseline.run

    async def record_baseline_budget(task, **kwargs):
        budget = kwargs["evaluation_budget"]
        received_budgets.append(budget)
        assert active_evaluation_budget() is budget
        return await baseline_run(task, **kwargs)

    medha_run = medha.run

    async def record_medha_budget(task, **kwargs):
        budget = kwargs["evaluation_budget"]
        received_budgets.append(budget)
        assert active_evaluation_budget() is budget
        return await medha_run(task, **kwargs)

    baseline.run = record_baseline_budget
    medha.run = record_medha_budget
    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="Same synthetic task")

    assert len(created) == 1
    assert received_budgets == [created[0], created[0]]
    assert baseline_sdk.chat.completions.create.await_count == 1
    assert medha_sdk.chat.completions.create.await_count == 1
    assert result["status"] == "COMPLETED"
    assert result["budget_usage"]["requests"] == 2
    assert result["tasks"][0]["baseline"]["answer"] == "mock answer"
    assert result["tasks"][0]["medha"]["answer"] == "mock answer"
    assert result["tasks"][0]["baseline"]["verification"] == "NOT_AVAILABLE"
    assert result["tasks"][0]["medha"]["verification"]["verification_status"] == "COMPLETED"
    assert all(Path(path).exists() for path in result["artifact_paths"].values())
    saved = json.loads(
        Path(result["artifact_paths"]["json"]).read_text(encoding="utf-8")
    )
    assert saved["statistically_significant"] is False
    assert saved["factual_correctness"] == "NOT_EVALUATED"


@pytest.mark.asyncio
async def test_aggregate_request_limit_skips_medha_after_baseline_exhausts_budget(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    baseline_client, baseline_sdk = _client("paired-request-baseline")
    medha_client, medha_sdk = _client("paired-request-medha")
    baseline, medha = _runners(monkeypatch, baseline_client, medha_client)
    created = _budget_factory(monkeypatch, requests=1)

    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="One request is permitted")

    assert len(created) == 1
    assert baseline_sdk.chat.completions.create.await_count == 1
    medha_sdk.chat.completions.create.assert_not_awaited()
    assert result["budget_usage"]["requests"] == 1
    assert result["tasks"][0]["medha"]["status"] == "NOT_RUN"
    assert result["status"] == "PARTIAL"


@pytest.mark.asyncio
async def test_aggregate_token_limit_is_shared_across_baseline_and_medha(
    monkeypatch,
    tmp_path,
):
    import core.providers.groq_client as groq_module

    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(groq_module, "MAX_OUTPUT_TOKENS_PER_CALL", 2)
    monkeypatch.setattr(groq_module, "conservative_token_estimate", lambda _: 1)
    baseline_client, baseline_sdk = _client(
        "paired-token-baseline",
        [_response(input_tokens=1, output_tokens=2)],
    )
    medha_client, medha_sdk = _client("paired-token-medha")
    baseline, medha = _runners(monkeypatch, baseline_client, medha_client)
    created = _budget_factory(monkeypatch, requests=4, tokens=3)

    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="Three aggregate tokens are permitted")

    assert len(created) == 1
    assert baseline_sdk.chat.completions.create.await_count == 1
    medha_sdk.chat.completions.create.assert_not_awaited()
    assert result["budget_usage"]["total_tokens"] == 3
    assert result["tasks"][0]["medha"]["status"] == "NOT_RUN"


@pytest.mark.asyncio
async def test_budget_exhaustion_preserves_medha_partial_results(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    baseline_client, baseline_sdk = _client("paired-partial-baseline")
    medha_client, medha_sdk = _client("paired-partial-medha")
    _install_probe_orchestrator(monkeypatch, medha_client, partial_on_exhaustion=True)
    baseline = SingleAgentBaseline(llm_client=baseline_client, model=baseline_client.default_model)
    medha = MedhaBenchmarkRunner(
        llm_client=medha_client,
        execution_mode="lite",
        max_specialists=2,
        max_concurrency=1,
        max_repair_iterations=0,
    )
    _budget_factory(monkeypatch, requests=2)

    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="Keep completed partial work")

    medha_outcome = result["tasks"][0]["medha"]
    assert baseline_sdk.chat.completions.create.await_count == 1
    assert medha_sdk.chat.completions.create.await_count == 1
    assert medha_outcome["status"] == "PARTIAL_FAILURE"
    assert medha_outcome["answer"] == "Partial MEDHA answer retained."
    assert medha_outcome["task_results"][0]["output"] == "Completed specialist output retained."
    assert medha_outcome["claims"][0]["claim_id"] == "claim_1"
    assert result["status"] == "PARTIAL"


@pytest.mark.asyncio
async def test_readiness_failure_writes_blocked_result_without_dispatch(
    monkeypatch,
    tmp_path,
):
    import benchmark.paired_evaluation as paired_module

    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    baseline = MagicMock()
    medha = MagicMock()
    monkeypatch.setattr(
        paired_module,
        "provider_readiness",
        lambda *args, **kwargs: ProviderReadiness(
            "groq",
            False,
            "free_tier_access_not_confirmed",
            "Groq free-tier access has not been explicitly confirmed.",
        ),
    )
    monkeypatch.setattr(
        paired_module,
        "create_llm_client",
        lambda **kwargs: pytest.fail("A client must not be created before readiness succeeds."),
    )
    created = _budget_factory(monkeypatch)

    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="Must be blocked before dispatch")

    assert len(created) == 1
    baseline.run.assert_not_called()
    medha.run.assert_not_called()
    assert result["status"] == "BLOCKED"
    assert result["readiness"]["readiness_status"] == "free_tier_access_not_confirmed"
    assert "not been explicitly confirmed" in result["readiness"]["readiness_message"]
    assert all(Path(path).exists() for path in result["artifact_paths"].values())


@pytest.mark.asyncio
async def test_preflight_rejects_mismatched_medha_stage_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    baseline_client, baseline_sdk = _client("paired-mismatch-baseline")
    medha_client, medha_sdk = _client("paired-mismatch-medha")
    baseline, medha = _runners(monkeypatch, baseline_client, medha_client)
    medha.orchestrator.planner_client = SimpleNamespace(
        provider_name="gemini",
        default_model=medha_client.default_model,
    )
    _budget_factory(monkeypatch)

    result = await PairedEvaluationRunner(
        output_root=tmp_path,
        baseline_runner=baseline,
        medha_runner=medha,
    ).run(task="Reject mismatched internal routing")

    assert result["status"] == "BLOCKED"
    assert "planner_client provider/model" in result["readiness"]["readiness_message"]
    baseline_sdk.chat.completions.create.assert_not_awaited()
    medha_sdk.chat.completions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_entrypoint_enforces_two_task_evaluation_cap(monkeypatch, tmp_path):
    created = _budget_factory(monkeypatch)
    runner = PairedEvaluationRunner(output_root=tmp_path)

    with pytest.raises(ValueError, match="at most two tasks"):
        await runner.run(task_ids=["task_1", "task_2", "task_3"])

    assert created == []
    assert not list(tmp_path.iterdir())


def test_preflight_passes_without_constructing_clients_or_dispatching(
    monkeypatch,
    tmp_path,
):
    import benchmark.paired_evaluation as paired_module
    import core.providers.gemini_client as gemini_module
    import core.providers.groq_client as groq_module
    from core.orchestrator import MedhaOrchestrator

    _set_ready_groq(monkeypatch)
    created_budgets = _budget_factory(monkeypatch, requests=16, tokens=12_000)
    output_root = tmp_path / "future-runs"

    def forbidden(*args, **kwargs):
        pytest.fail("Preflight must not construct clients, run agents, or dispatch requests.")

    monkeypatch.setattr(paired_module, "create_llm_client", forbidden)
    monkeypatch.setattr(BaseLLMClient, "execute_provider_request", forbidden)
    monkeypatch.setattr(groq_module, "AsyncGroq", forbidden)
    monkeypatch.setattr(gemini_module.genai, "Client", forbidden)
    monkeypatch.setattr(SingleAgentBaseline, "run", forbidden)
    monkeypatch.setattr(MedhaBenchmarkRunner, "run", forbidden)
    monkeypatch.setattr(MedhaOrchestrator, "run_task", forbidden)

    report = PairedEvaluationRunner(output_root=output_root).preflight(
        task="Offline preflight only"
    )

    assert len(created_budgets) == 1
    assert report["status"] == "PASS"
    assert report["provider_requests_dispatched"] == 0
    assert report["provider_dispatch_attempted"] is False
    assert report["artifacts_created"] is False
    assert report["checks"]["credential_present"] is True
    assert report["checks"]["model_allowlisted"] is True
    assert report["checks"]["shared_budget"]["max_requests"] == 16
    assert report["checks"]["shared_budget"]["max_total_tokens"] == 12_000
    assert report["checks"]["shared_budget"]["instances_created"] == 1
    assert report["checks"]["shared_budget"]["same_instance_passed_to_baseline_and_medha"] is True
    assert report["checks"]["medha_lite"]["max_specialists"] <= 2
    assert report["checks"]["medha_lite"]["max_concurrency"] == 1
    assert report["checks"]["medha_lite"]["max_repair_iterations"] == 0
    assert all(
        route["provider"] == "groq" and route["model"] == "openai/gpt-oss-20b"
        for route in report["checks"]["stage_routing"].values()
    )
    assert report["checks"]["four_arm_benchmark"] == {
        "separate": True,
        "invoked": False,
    }
    assert not output_root.exists()


def test_preflight_blocks_unready_provider_without_creating_artifacts(monkeypatch, tmp_path):
    import benchmark.paired_evaluation as paired_module

    _set_ready_groq(monkeypatch)
    monkeypatch.setattr(
        paired_module,
        "provider_readiness",
        lambda *args, **kwargs: ProviderReadiness(
            "groq",
            False,
            "model_pricing_unknown",
            "Groq model is not explicitly allowlisted as free-tier.",
        ),
    )
    output_root = tmp_path / "not-created"

    report = PairedEvaluationRunner(output_root=output_root).preflight(
        task="Readiness must block"
    )

    assert report["status"] == "FAIL"
    assert report["readiness"]["readiness_status"] == "model_pricing_unknown"
    assert report["provider_requests_dispatched"] == 0
    assert not output_root.exists()


def test_preflight_rejects_mismatched_stage_routing_without_dispatch(
    monkeypatch,
    tmp_path,
):
    _set_ready_groq(monkeypatch)
    baseline_client, baseline_sdk = _client("preflight-route-baseline")
    medha_client, medha_sdk = _client("preflight-route-medha")
    baseline, medha = _runners(monkeypatch, baseline_client, medha_client)
    medha.orchestrator.planner_client = SimpleNamespace(
        provider_name="gemini",
        default_model=medha_client.default_model,
    )

    report = PairedEvaluationRunner(
        output_root=tmp_path / "future-runs",
        baseline_runner=baseline,
        medha_runner=medha,
    ).preflight(task="Reject mismatched planner route")

    assert report["status"] == "FAIL"
    assert any("planner_client provider/model" in error for error in report["errors"])
    assert report["provider_requests_dispatched"] == 0
    baseline_sdk.chat.completions.create.assert_not_awaited()
    medha_sdk.chat.completions.create.assert_not_awaited()
    assert not (tmp_path / "future-runs").exists()


def test_preflight_rejects_invalid_output_directory_without_writing(monkeypatch, tmp_path):
    _set_ready_groq(monkeypatch)
    output_path = tmp_path / "not-a-directory"
    output_path.write_text("pre-existing", encoding="utf-8")

    report = PairedEvaluationRunner(output_root=output_path).preflight(
        task="Validate the output path"
    )

    assert report["status"] == "FAIL"
    assert report["checks"]["output_directory"]["valid"] is False
    assert output_path.read_text(encoding="utf-8") == "pre-existing"


def test_preflight_reports_invalid_budget_configuration(monkeypatch, tmp_path):
    _set_ready_groq(monkeypatch)

    def invalid_budget(cls):
        raise ValueError("execution limits must be positive")

    monkeypatch.setattr(ExecutionBudget, "for_evaluation", classmethod(invalid_budget))
    output_root = tmp_path / "future-runs"

    report = PairedEvaluationRunner(output_root=output_root).preflight(
        task="Invalid budget must fail preflight"
    )

    assert report["status"] == "FAIL"
    assert report["checks"]["shared_budget"]["instances_created"] == 0
    assert report["checks"]["shared_budget"]["same_instance_passed_to_baseline_and_medha"] is False
    assert any("execution limits must be positive" in error for error in report["errors"])
    assert report["provider_requests_dispatched"] == 0
    assert not output_root.exists()


def test_cli_dry_run_skips_cleanup_and_never_calls_evaluation(monkeypatch, capsys):
    import main as main_module
    from benchmark.paired_evaluation import PairedEvaluationRunner

    report = {
        "status": "PASS",
        "preflight_only": True,
        "provider_requests_dispatched": 0,
    }

    monkeypatch.setattr(
        PairedEvaluationRunner,
        "preflight",
        lambda self, **kwargs: report,
    )
    monkeypatch.setattr(
        PairedEvaluationRunner,
        "run",
        lambda *args, **kwargs: pytest.fail("Dry-run must not execute the evaluation."),
    )
    monkeypatch.setattr(
        main_module,
        "cleanup_stale_workspaces",
        lambda *args, **kwargs: pytest.fail("Dry-run must not perform startup cleanup."),
    )
    monkeypatch.setattr(
        main_module,
        "storage_mode_context",
        lambda *args, **kwargs: pytest.fail("Dry-run must not change storage mode."),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--paired-evaluation",
            "--dry-run",
            "--paired-task",
            "CLI preflight",
        ],
    )

    main_module.main()

    assert '"status": "PASS"' in capsys.readouterr().out


@pytest.mark.asyncio
async def test_existing_four_arm_evaluator_route_is_unchanged(monkeypatch, tmp_path):
    class FourArmProbe:
        def __init__(self, evaluator):
            self.evaluator = evaluator

        async def run(self, **kwargs):
            return ("four-arm", kwargs)

    monkeypatch.setattr("benchmark.four_arm.FourArmBenchmark", FourArmProbe)
    evaluator = BenchmarkEvaluator(dataset_path=tmp_path / "unused.json")

    result = await evaluator.run_experiment(
        max_cases=1,
        repetitions=1,
        experiment_id="existing-four-arm",
        output_directory=tmp_path / "four-arm-output",
    )

    assert result == (
        "four-arm",
        {
            "max_cases": 1,
            "repetitions": 1,
            "experiment_id": "existing-four-arm",
            "output_directory": tmp_path / "four-arm-output",
        },
    )
