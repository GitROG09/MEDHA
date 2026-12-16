import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from api.execution_manager import WebExecutionManager
from api.schemas import ExecutionSubmission
from config import settings


def _result_payload(status="SUCCESS"):
    return {
        "execution_id": "exec_mock",
        "task": "Mocked task",
        "status": status,
        "duration_seconds": 0.25,
        "final_answer": "Mocked answer",
        "task_plan": {"subtasks": []},
        "task_results": [],
        "message_history": [],
        "verification_report": {"support_rate": None},
    }


def test_execution_mode_and_specialist_count_are_valid_for_every_provider():
    for provider in ("groq", "gemini", "groq_gemini"):
        for mode in ("lite", "balanced", "full"):
            submission = ExecutionSubmission(
                task="Use multi-agent execution",
                provider=provider,
                max_specialists=2,
                execution_mode=mode,
            )
            assert submission.execution_mode == mode
            assert submission.max_specialists == 2


@pytest.mark.asyncio
async def test_manager_delegates_to_orchestrator_and_retains_bounded_events(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    observed = {}

    class Orchestrator:
        async def run_task(self, **kwargs):
            observed.update(kwargs)
            callback = kwargs["event_callback"]
            for index in range(3):
                callback({"event_type": "planning_started", "details": {"index": index}})
            return SimpleNamespace(model_dump=lambda mode: _result_payload())

    manager = WebExecutionManager(
        orchestrator_factory=lambda submission: Orchestrator(),
        event_limit=2,
    )
    accepted = await manager.submit(ExecutionSubmission(task="Use the real orchestrator wrapper"))
    job = manager._jobs[accepted["execution_id"]]
    await job.task_handle

    details = await manager.get(accepted["execution_id"])
    assert details["status"] == "SUCCESS"
    assert observed["execution_id"] == accepted["execution_id"]
    assert observed["storage_mode"] == settings.MEDHA_STORAGE_MODE
    assert [event["sequence"] for event in details["events"]] == [3, 4]
    assert details["event_stream"]["truncated"] is True


@pytest.mark.asyncio
async def test_lite_default_specialist_limit_uses_mode_cap_not_global_cap(monkeypatch):
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 3)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 1)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "configured-groq")
    monkeypatch.setattr(settings, "GROQ_MODEL", "groq-model")
    observed = {}
    client = object()

    class Orchestrator:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        async def run_task(self, **kwargs):
            return SimpleNamespace(model_dump=lambda mode: _result_payload())

    monkeypatch.setattr(
        "core.llm_client.create_stage_clients",
        lambda *args, **kwargs: SimpleNamespace(
            planner_client=client,
            specialist_client=client,
            synthesizer_client=client,
        ),
    )
    monkeypatch.setattr("core.orchestrator.MedhaOrchestrator", Orchestrator)
    manager = WebExecutionManager()

    accepted = await manager.submit(
        ExecutionSubmission(
            task="Use the Lite default",
            provider="groq",
            execution_mode="lite",
        )
    )
    await manager._jobs[accepted["execution_id"]].task_handle

    assert observed["max_specialists"] == 2
    assert observed["max_concurrency"] == 1


@pytest.mark.asyncio
async def test_manager_cancels_running_execution_without_losing_terminal_state(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    started = asyncio.Event()

    class Orchestrator:
        async def run_task(self, **kwargs):
            started.set()
            await asyncio.Event().wait()

    manager = WebExecutionManager(orchestrator_factory=lambda submission: Orchestrator())
    accepted = await manager.submit(ExecutionSubmission(task="Cancel this mocked job"))
    job = manager._jobs[accepted["execution_id"]]
    await started.wait()

    await manager.cancel(accepted["execution_id"])
    await asyncio.gather(job.task_handle, return_exceptions=True)

    details = await manager.get(accepted["execution_id"])
    assert details["status"] == "CANCELLED"
    assert any(event["event_type"] == "execution_cancelled" for event in details["events"])


@pytest.mark.asyncio
async def test_manager_retains_partial_result_attached_to_cancellation(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    started = asyncio.Event()

    class Orchestrator:
        async def run_task(self, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as cancellation:
                cancellation.partial_result = {
                    "execution_id": kwargs["execution_id"],
                    "status": "CANCELLED",
                    "final_answer": "Completed specialist output is retained.",
                    "task_results": [{
                        "subtask_id": "T1",
                        "status": "COMPLETED",
                        "output": "Completed before cancellation.",
                    }],
                }
                raise

    manager = WebExecutionManager(orchestrator_factory=lambda _: Orchestrator())
    accepted = await manager.submit(ExecutionSubmission(task="Retain partial output"))
    job = manager._jobs[accepted["execution_id"]]
    worker = job.task_handle
    await started.wait()
    await manager.cancel(job.execution_id)
    await asyncio.gather(worker, return_exceptions=True)

    details = await manager.get(job.execution_id)
    assert details["status"] == "CANCELLED"
    assert details["task_results"][0]["output"] == "Completed before cancellation."


def test_web_submission_does_not_accept_advanced_runtime_overrides():
    for field, value in (
        ("max_concurrency", 2),
        ("max_repair_iterations", 1),
        ("timeout_seconds", 60),
        ("document_paths", ["policy.pdf"]),
    ):
        with pytest.raises(ValidationError):
            ExecutionSubmission(task="Runtime policy is backend-owned", **{field: value})


@pytest.mark.asyncio
async def test_manager_cancels_queued_job_without_starting_orchestrator(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    manager = WebExecutionManager(orchestrator_factory=lambda submission: pytest.fail("orchestrator must not start"))

    async def hold_worker(job):
        await asyncio.Event().wait()

    manager._run = hold_worker
    accepted = await manager.submit(ExecutionSubmission(task="Cancel before worker start"))
    job = manager._jobs[accepted["execution_id"]]
    worker = job.task_handle
    assert job.status == "QUEUED"

    cancelled = await manager.cancel(job.execution_id)
    await asyncio.gather(worker, return_exceptions=True)

    assert cancelled["status"] == "CANCELLED"
    assert (await manager.get_status(job.execution_id))["status"] == "CANCELLED"


@pytest.mark.asyncio
async def test_manager_persists_failed_state_without_leaking_exception_text(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)

    class FailingOrchestrator:
        async def run_task(self, **kwargs):
            raise RuntimeError("provider secret should not escape")

    manager = WebExecutionManager(orchestrator_factory=lambda submission: FailingOrchestrator())
    accepted = await manager.submit(ExecutionSubmission(task="Exercise failure handling"))
    job = manager._jobs[accepted["execution_id"]]
    worker = job.task_handle
    await worker

    detail = await manager.get(accepted["execution_id"])
    assert detail["status"] == "FAILED"
    assert detail["error"] == "Execution failed (RuntimeError)."
    assert "provider secret" not in str(detail)
    assert detail["events"][-1]["event_type"] == "execution_failed"


@pytest.mark.asyncio
async def test_orchestrator_and_manager_cancellation_event_is_deduplicated(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    started = asyncio.Event()

    class CancelingOrchestrator:
        async def run_task(self, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                kwargs["event_callback"]({
                    "event_type": "execution_cancelled",
                    "execution_id": kwargs["execution_id"],
                    "details": {"status": "CANCELLED"},
                })
                raise

    manager = WebExecutionManager(orchestrator_factory=lambda submission: CancelingOrchestrator())
    accepted = await manager.submit(ExecutionSubmission(task="Deduplicate cancel event"))
    job = manager._jobs[accepted["execution_id"]]
    worker = job.task_handle
    await started.wait()
    await manager.cancel(job.execution_id)
    await asyncio.gather(worker, return_exceptions=True)

    detail = await manager.get(job.execution_id)
    terminal_events = [event for event in detail["events"] if event["event_type"] == "execution_cancelled"]
    assert len(terminal_events) == 1


@pytest.mark.parametrize("provider", ["groq", "gemini"])
@pytest.mark.asyncio
async def test_selected_provider_is_used_for_all_multi_agent_stages(monkeypatch, provider):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "configured-groq")
    monkeypatch.setattr(settings, "GROQ_MODEL", "groq-model")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "configured-gemini")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-model")
    clients = {}
    observed = {}

    class FakeClient:
        def __init__(self, provider, tracker):
            self.provider = provider
            self.token_tracker = tracker

    def fake_create_client(provider, token_tracker=None):
        client = FakeClient(provider, token_tracker)
        clients[provider] = client
        return client

    class FakeOrchestrator:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        async def run_task(self, **kwargs):
            return SimpleNamespace(model_dump=lambda mode: _result_payload())

    from core import llm_client, orchestrator

    monkeypatch.setattr(llm_client, "create_llm_client", fake_create_client)
    monkeypatch.setattr(orchestrator, "MedhaOrchestrator", FakeOrchestrator)
    manager = WebExecutionManager()
    accepted = await manager.submit(ExecutionSubmission(task="Use selected provider", provider=provider))
    job = manager._jobs[accepted["execution_id"]]
    await job.task_handle

    assert observed["llm_client"] is clients[provider]
    assert observed["planner_client"] is clients[provider]
    assert observed["specialist_client"] is clients[provider]
    assert observed["synthesizer_client"] is clients[provider]
    details = await manager.get(accepted["execution_id"])
    assert details["execution_kind"] == "multi_agent"


@pytest.mark.asyncio
async def test_combined_provider_uses_groq_planner_and_gemini_orchestration(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "configured-groq")
    monkeypatch.setattr(settings, "GROQ_MODEL", "groq-model")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "configured-gemini")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-model")
    clients = {}
    observed = {}

    class FakeClient:
        def __init__(self, provider, tracker):
            self.provider = provider
            self.token_tracker = tracker

    def fake_create_client(provider, token_tracker=None):
        client = FakeClient(provider, token_tracker)
        clients[provider] = client
        return client

    class FakeOrchestrator:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        async def run_task(self, **kwargs):
            observed["run_kwargs"] = kwargs
            payload = _result_payload()
            payload["execution_mode"] = "balanced"
            return SimpleNamespace(model_dump=lambda mode: payload)

    from core import llm_client, orchestrator

    monkeypatch.setattr(llm_client, "create_llm_client", fake_create_client)
    monkeypatch.setattr(orchestrator, "MedhaOrchestrator", FakeOrchestrator)
    manager = WebExecutionManager()
    accepted = await manager.submit(
        ExecutionSubmission(
            task="Use combined provider routing",
            provider="groq_gemini",
            max_specialists=3,
            execution_mode="balanced",
        )
    )
    job = manager._jobs[accepted["execution_id"]]
    await job.task_handle

    assert observed["planner_client"] is clients["groq"]
    assert observed["llm_client"] is clients["gemini"]
    assert observed["specialist_client"] is clients["gemini"]
    assert observed["synthesizer_client"] is clients["groq"]
    assert observed["max_concurrency"] == 4
    assert observed["max_specialists"] == 3
    assert observed["execution_mode"] == "balanced"
    assert clients["groq"].token_tracker is clients["gemini"].token_tracker
    assert observed["run_kwargs"]["execution_id"] == accepted["execution_id"]
    details = await manager.get(accepted["execution_id"])
    assert details["execution_kind"] == "multi_agent"
    assert details["provider"] == "groq_gemini"
    assert details["model"] == "groq-model + gemini-model"
    assert details["execution_mode"] == "balanced"


@pytest.mark.parametrize(
    ("provider", "missing_key", "missing_model", "other_key", "other_model"),
    [
        ("groq", "GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL"),
        ("gemini", "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL"),
    ],
)
@pytest.mark.asyncio
async def test_selected_provider_requires_its_configuration(
    monkeypatch, provider, missing_key, missing_model, other_key, other_model
):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, missing_key, None)
    monkeypatch.setattr(settings, missing_model, None)
    monkeypatch.setattr(settings, other_key, "configured-other")
    monkeypatch.setattr(settings, other_model, "other-model")
    manager = WebExecutionManager()

    with pytest.raises(ValueError, match=f"{provider}.*not configured"):
        await manager.submit(
            ExecutionSubmission(task="Require selected provider", provider=provider)
        )


@pytest.mark.asyncio
async def test_combined_provider_requires_both_configurations(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "configured-groq")
    monkeypatch.setattr(settings, "GROQ_MODEL", "groq-model")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    manager = WebExecutionManager()

    with pytest.raises(ValueError, match="groq_gemini.*not configured"):
        await manager.submit(
            ExecutionSubmission(task="Require both providers", provider="groq_gemini")
        )


@pytest.mark.asyncio
async def test_combined_provider_rejects_specialist_count_above_backend_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 2)

    with pytest.raises(ValidationError, match="exceeds the selected execution mode limit"):
        ExecutionSubmission(
            task="Bound specialist count",
            provider="groq_gemini",
            max_specialists=3,
        )


@pytest.mark.asyncio
async def test_combined_provider_rejects_specialist_count_above_mode_limit(monkeypatch):
    with pytest.raises(ValidationError, match="exceeds the selected execution mode limit"):
        ExecutionSubmission(
            task="Respect Lite's specialist ceiling",
            provider="groq_gemini",
            max_specialists=3,
            execution_mode="lite",
        )
