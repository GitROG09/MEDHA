import asyncio
import json
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from contextlib import redirect_stdout
from io import StringIO

import pytest

from config import settings
from core.orchestrator import MedhaOrchestrator, MedhaResult
from core.providers.gemini_client import GeminiClient
from models.provider_call import ProviderCallRecord, ProviderCallStatus
from storage.workspace import ExecutionWorkspace, ExecutionWorkspaceManager, _pid_alive
from utils.logger import ExecutionRecord
from models.deliberation_models import (
    DeliberationExchange,
    DeliberationProviderAttempt,
    DeliberationReport,
    DeliberationRound,
    DeliberationResponseType,
    DeliberationTerminationReason,
    DeliberationTriggerType,
)
from utils.privacy import storage_mode_context
from config.logging_config import CredentialRedactingFormatter
from utils.token_tracker import TokenTracker
from main import main as main_entry, run_single_task


def test_ephemeral_workspaces_are_isolated_and_removed(tmp_path):
    manager = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
        ttl_seconds=60,
    )
    first = manager.create("exec-one")
    second = manager.create("exec-two")

    assert first.path != second.path
    assert first.path.parent == second.path.parent
    assert first.subdirectory("uploads").is_dir()
    state = json.loads((first.path / first.STATE_FILENAME).read_text(encoding="utf-8"))
    assert state["execution_id"] == "exec-one"
    assert "task" not in state

    first_result = first.close()
    second_result = second.close()
    assert first_result.verified is True
    assert second_result.verified is True
    assert not first.path.exists()
    assert not second.path.exists()


def test_deliberation_cli_summary_contains_request_status_without_prompt_or_response_text():
    from main import _print_execution_diagnostics

    report = DeliberationReport(
        execution_id="exec-private-summary",
        triggered=True,
        termination_reason=DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED,
        claims_considered=4,
        trigger_count=3,
        suppressed_trigger_count=1,
        challenge_count=2,
        exchange_count=2,
        completed_exchange_count=1,
        completed_round_count=1,
        total_messages=3,
        rounds=[
            DeliberationRound(
                execution_id="exec-private-summary",
                round_number=1,
                exchange_ids=["exchange_1", "exchange_2"],
                message_count=3,
                completed=False,
                termination_reason=DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED,
            )
        ],
        exchanges=[
            DeliberationExchange(
                exchange_id="exchange_1",
                execution_id="exec-private-summary",
                correlation_id="corr_1",
                trigger_type=DeliberationTriggerType.CONFLICTING_CLAIMS,
                round_number=1,
                initiator_agent_id="agent_source",
                target_agent_id="agent_target",
                claim_reference="claim:exec-private:T1:0",
                related_claim_references=["claim:exec-private:T1:1"],
                source_references=[
                    "ev_source_1",
                    "local://guide.pdf",
                    "https://docs.example.org/guide",
                    "https://docs.example.org/private?token=secret",
                    "src_api_key_marker",
                    "https://docs.example.org/path/authorization-header-marker",
                    "PRIVATE_SOURCE_TEXT_MARKER",
                ],
                response_type=DeliberationResponseType.DISAGREEMENT,
                response_content="PRIVATE_RESPONSE_BODY_MARKER",
                diagnostic="PRIVATE_PROMPT_DIAGNOSTIC_MARKER",
                provider_attempts=[
                    DeliberationProviderAttempt(
                        call_id="call_1",
                        attempt_number=1,
                        retry_number=0,
                        max_retry_attempts=2,
                        status=ProviderCallStatus.FAILED,
                        error_category="LLMRateLimitError",
                        http_status_code=429,
                        provider_error_code="rate_limit_exceeded",
                        retry_classification="RETRYABLE",
                    )
                ],
            )
        ],
    )
    summary = MedhaOrchestrator._deliberation_diagnostic_summary(report)
    output = StringIO()
    with redirect_stdout(output):
        _print_execution_diagnostics({
            "status": "PARTIAL_FAILURE",
            "status_reasons": ["deliberation_incomplete_call_budget_exhausted"],
            "provider_call_records": [],
            "provider_call_records_dropped": 0,
            "deliberation": summary,
        })

    rendered = output.getvalue()
    assert "claims_considered=4" in rendered
    assert "messages=3" in rendered
    assert "status=FAILED" in rendered
    assert "tokens" not in rendered.lower()
    assert "claim_ref=claim:exec-private:T1:0" in rendered
    assert "related_claim_refs=claim:exec-private:T1:1" in rendered
    assert "source_refs=ev_source_1,local://guide.pdf,https://docs.example.org/guide" in rendered
    assert "token=secret" not in rendered
    assert "src_api_key_marker" not in rendered
    assert "authorization-header-marker" not in rendered
    assert "PRIVATE_SOURCE_TEXT_MARKER" not in rendered
    assert "http_status=429" in rendered
    assert "provider_code=rate_limit_exceeded" in rendered
    assert "PRIVATE_RESPONSE_BODY_MARKER" not in rendered
    assert "PRIVATE_PROMPT_DIAGNOSTIC_MARKER" not in rendered


def test_ephemeral_cleanup_is_idempotent(tmp_path):
    workspace = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
    ).create("exec-one")

    first = workspace.close()
    second = workspace.close()

    assert first.verified is True
    assert second.verified is True
    assert not workspace.path.exists()


def test_cleanup_reports_resource_close_failure_even_when_directory_is_removed(tmp_path):
    workspace = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
    ).create("exec-close-failure")

    def fail_closer():
        raise RuntimeError("private close detail")

    workspace.register_closer(fail_closer)
    result = workspace.close()

    assert result.removed is True
    assert result.verified is False
    assert result.error == "RuntimeError"
    assert not workspace.path.exists()


def test_persistent_workspace_is_explicit_and_retained(tmp_path):
    manager = ExecutionWorkspaceManager(
        mode="persistent",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
        ttl_seconds=60,
    )
    workspace = manager.create("exec-persistent")
    result = workspace.close()

    state = json.loads((workspace.path / workspace.STATE_FILENAME).read_text(encoding="utf-8"))
    assert result.verified is True
    assert workspace.path.is_dir()
    assert state["state"] == "COMPLETED"


def test_startup_sweep_removes_abandoned_ephemeral_workspace(tmp_path):
    root = tmp_path / "ephemeral"
    manager = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=root,
        persistent_root=tmp_path / "persistent",
        ttl_seconds=60,
    )
    abandoned = manager.create("exec-abandoned")
    state_path = abandoned.path / abandoned.STATE_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["owner_pid"] = 2_000_000_000
    state_path.write_text(json.dumps(state), encoding="utf-8")

    report = manager.cleanup_abandoned()

    assert report["removed"] == 1
    assert not abandoned.path.exists()
    abandoned._closed = True


def test_startup_sweep_removes_expired_ephemeral_workspace_even_if_pid_alive(tmp_path):
    manager = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
        ttl_seconds=60,
    )
    expired = manager.create("exec-expired-live")
    state_path = expired.path / expired.STATE_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["expires_at"] = "2000-01-01T00:00:00+00:00"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    report = manager.cleanup_abandoned()

    assert report["removed"] == 1
    assert not expired.path.exists()
    expired._closed = True


def test_windows_safe_process_liveness_check():
    assert _pid_alive(os.getpid()) is True
    assert _pid_alive(2_000_000_000) is False


def test_workspace_rejects_path_traversal(tmp_path):
    workspace = ExecutionWorkspaceManager(
        mode="ephemeral",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
    ).create("exec-safe")
    try:
        workspace.subdirectory("..\\outside")
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe workspace path was accepted")
    finally:
        workspace.close()


def test_execution_record_is_not_written_in_ephemeral_context(tmp_path):
    record = ExecutionRecord("exec-private", "sensitive task text")
    with storage_mode_context("ephemeral"):
        assert record.save(tmp_path / "should-not-exist.json") is None
    assert not (tmp_path / "should-not-exist.json").exists()


def test_execution_record_cannot_force_persistence_inside_ephemeral_context(tmp_path):
    record = ExecutionRecord("exec-private-override", "sensitive task text")
    target = tmp_path / "must-not-exist.json"

    with storage_mode_context("ephemeral"):
        assert record.save(target, persistent=True) is None

    assert not target.exists()


def test_ephemeral_file_log_formatter_omits_task_content():
    formatter = CredentialRedactingFormatter("%(levelname)s %(message)s")
    record = logging.LogRecord("medha.test", logging.INFO, "", 0, "private task text", (), None)

    with storage_mode_context("ephemeral"):
        rendered = formatter.format(record)

    assert "private task text" not in rendered
    assert "omitted in Ephemeral Mode" in rendered


@pytest.mark.parametrize(
    ("outcome", "expected_status"),
    [("SUCCESS", "SUCCESS"), ("PARTIAL_FAILURE", "PARTIAL_FAILURE"), ("FAILED", "FAILED"), ("SYNTHESIS_EXCEPTION", "FAILED")],
)
@pytest.mark.asyncio
async def test_ephemeral_outcomes_do_not_write_execution_content(monkeypatch, tmp_path, outcome, expected_status):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    private_text = "synthetic private execution marker"
    report_path = tmp_path / "logs" / "execution_private.json"
    log_path = tmp_path / "logs" / "medha-private.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    audit_logger = logging.getLogger("medha.test_ephemeral_audit")
    audit_logger.setLevel(logging.ERROR)
    audit_logger.propagate = False
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(CredentialRedactingFormatter("%(levelname)s %(message)s"))
    audit_logger.addHandler(handler)

    async def execute(task, **kwargs):
        record = ExecutionRecord(kwargs["execution_id"], task)
        record.record_error("synthesis", private_text, details=private_text)
        record.log_message({"content": private_text})
        assert record.save(report_path) is None
        try:
            raise RuntimeError(private_text)
        except RuntimeError:
            audit_logger.exception("Synthesis failed for %s", private_text)
        if outcome == "SYNTHESIS_EXCEPTION":
            raise RuntimeError(private_text)
        return MedhaResult(
            execution_id=kwargs["execution_id"],
            task=task,
            final_answer="safe result",
            status=outcome,
        )

    orchestrator._run_task = AsyncMock(side_effect=execute)
    try:
        result = await orchestrator._run_legacy_orchestrated_task(private_text)
    finally:
        handler.flush()
        audit_logger.removeHandler(handler)
        handler.close()

    assert result.status == expected_status
    assert result.cleanup_verified is True
    assert not report_path.exists()
    assert private_text not in log_path.read_text(encoding="utf-8")
    assert "Execution detail omitted in Ephemeral Mode." in log_path.read_text(encoding="utf-8")
    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.parametrize(
    ("fail_generation", "expected_status"),
    [(False, "SUCCESS"), (True, "FAILED")],
)
@pytest.mark.asyncio
async def test_ephemeral_cli_success_and_failure_do_not_write_reports(
    monkeypatch, tmp_path, capsys, fail_generation, expected_status
):
    monkeypatch.setattr(settings, "MEDHA_STORAGE_MODE", "ephemeral")
    monkeypatch.setattr("main.validate_settings", lambda: None)
    monkeypatch.setattr("utils.logger.LOGS_DIR", tmp_path / "logs")
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    diagnostic_snapshots = []
    from main import _print_execution_diagnostics as print_execution_diagnostics

    def capture_diagnostics(snapshot):
        assert list((tmp_path / "ephemeral").glob("*"))
        diagnostic_snapshots.append(snapshot)
        print_execution_diagnostics(snapshot)

    monkeypatch.setattr("main._print_execution_diagnostics", capture_diagnostics)

    async def generate_content(model, contents, config=None):
        if fail_generation:
            raise RuntimeError("private generation failure")
        schema_name = getattr(getattr(config, "response_schema", None), "__name__", None)
        if schema_name == "TaskPlan":
            response_text = json.dumps({
                "task": "CLI task",
                "subtasks": [{
                    "id": "T1",
                    "role": "CLI Specialist",
                    "objective": "Complete the requested analysis",
                    "dependencies": [],
                }],
            })
        elif schema_name == "SpecialistOutputSchema":
            response_text = json.dumps({
                "deliverable": "CLI answer",
                "findings": ["A bounded finding."],
                "claims": ["A bounded claim."],
            })
        elif schema_name == "BatchReviewSchema":
            claim_match = re.search(r"\[ID:\s*([^\]]+)\]", str(contents))
            assert claim_match is not None
            response_text = json.dumps({
                "reviews": [{
                    "claim_id": claim_match.group(1).strip(),
                    "decision": "UNVERIFIABLE",
                    "reasoning": "No registered evidence was supplied.",
                }],
            })
        else:
            response_text = "CLI answer"
        return SimpleNamespace(
            text=response_text,
            parsed=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=4,
                candidates_token_count=3,
                total_token_count=7,
                cached_content_token_count=None,
            ),
        )

    orchestrator.client._client.aio.models.generate_content = AsyncMock(
        side_effect=generate_content,
    )
    monkeypatch.setattr("main.MedhaOrchestrator", lambda **kwargs: orchestrator)

    await run_single_task("private CLI task")

    output = capsys.readouterr().out
    assert "private synthesis failure" not in output
    assert "private CLI task" not in output
    assert not list((tmp_path / "logs").glob("execution_*.json"))
    assert list((tmp_path / "ephemeral").glob("*")) == []
    assert len(diagnostic_snapshots) == 1
    assert diagnostic_snapshots[0]["status"] == expected_status
    assert "Provider calls:" in output
    assert "Token usage:" in output
    if fail_generation:
        assert "private generation failure" not in output


@pytest.mark.asyncio
async def test_cli_passes_selected_execution_mode_to_orchestrator(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(settings, "MEDHA_STORAGE_MODE", "ephemeral")
    monkeypatch.setattr("main.validate_settings", lambda: None)
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    orchestrator.run_task = AsyncMock(return_value=MedhaResult(
        execution_id="exec_lite_cli",
        task="safe task",
        final_answer="safe answer",
        execution_mode="lite",
        cleanup_verified=True,
    ))
    constructor_args = {}

    def create_orchestrator(**kwargs):
        constructor_args.update(kwargs)
        return orchestrator

    monkeypatch.setattr("main.MedhaOrchestrator", create_orchestrator)

    await run_single_task("safe task", execution_mode="lite")

    assert constructor_args["execution_mode"] == "lite"
    assert orchestrator.run_task.await_args.kwargs["storage_mode"] == "ephemeral"
    capsys.readouterr()


@pytest.mark.asyncio
async def test_cli_reports_sanitized_partial_results_on_cancellation(monkeypatch, capsys):
    monkeypatch.setattr("main.validate_settings", lambda: None)
    cancellation = asyncio.CancelledError()
    cancellation.partial_result = {
        "final_answer": "Execution cancelled; results are unverified.",
        "task_results": [{
            "subtask_id": "T1",
            "status": "COMPLETED",
            "output": "Completed result with gsk_123456789012345678901234.",
        }],
    }
    orchestrator = SimpleNamespace(run_task=AsyncMock(side_effect=cancellation))
    monkeypatch.setattr("main.MedhaOrchestrator", lambda **kwargs: orchestrator)

    with pytest.raises(SystemExit) as error:
        await run_single_task("cancelled task")

    output = capsys.readouterr().out
    assert error.value.code == 130
    assert "synthesis/review may be incomplete" in output
    assert "Completed result with [REDACTED]." in output


def test_cli_rejects_execution_mode_for_benchmark(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["main.py", "--benchmark", "--mode", "lite"])

    with pytest.raises(SystemExit) as error:
        main_entry()

    assert error.value.code == 2


def test_persistent_retention_sweep_removes_expired_workspace(tmp_path):
    manager = ExecutionWorkspaceManager(
        mode="persistent",
        ephemeral_root=tmp_path / "ephemeral",
        persistent_root=tmp_path / "persistent",
        ttl_seconds=1,
    )
    workspace = manager.create("exec-expired")
    workspace.close()
    state_path = workspace.path / workspace.STATE_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["expires_at"] = "2000-01-01T00:00:00+00:00"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    report = manager.cleanup_abandoned()

    assert report["removed"] == 1
    assert not workspace.path.exists()


def _mock_orchestrator(monkeypatch, root, persistent=False, execution_mode="full"):
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", root / "ephemeral")
    monkeypatch.setattr(settings, "MEDHA_PERSISTENT_ROOT", root / "persistent")
    tracker = TokenTracker(name="workspace_orchestrator_test", essential_token_reserves={})
    client = GeminiClient(api_key="mock-key", client=MagicMock(), token_tracker=tracker)
    return MedhaOrchestrator(
        llm_client=client,
        storage_mode="persistent" if persistent else "ephemeral",
        execution_mode=execution_mode,
    )


@pytest.mark.asyncio
async def test_successful_retry_records_do_not_downgrade_execution_status(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    failed_attempt = ProviderCallRecord(
        attempt_number=1,
        retry_number=0,
        max_retry_attempts=2,
        provider="groq",
        status=ProviderCallStatus.FAILED,
        error_category="LLMServerError",
        http_status_code=503,
        retry_classification="RETRYABLE",
    )
    successful_retry = ProviderCallRecord(
        attempt_number=2,
        retry_number=1,
        max_retry_attempts=2,
        provider="groq",
        status=ProviderCallStatus.SUCCEEDED,
    )
    orchestrator._run_task = AsyncMock(side_effect=lambda task, **kwargs: MedhaResult(
        execution_id=kwargs["execution_id"],
        task=task,
        final_answer="answer",
        provider_call_records=[failed_attempt, successful_retry],
        token_usage=13,
    ))

    result = await orchestrator._run_legacy_orchestrated_task("retry succeeded")

    assert result.status == "SUCCESS"
    assert result.execution_status_reasons == []
    assert [record.status for record in result.provider_call_records] == [
        ProviderCallStatus.FAILED,
        ProviderCallStatus.SUCCEEDED,
    ]


@pytest.mark.asyncio
async def test_orchestrator_cleans_ephemeral_workspace_after_success(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    orchestrator._run_task = AsyncMock(side_effect=lambda task, **kwargs: MedhaResult(
        execution_id=kwargs["execution_id"], task=task, final_answer="answer"
    ))

    result = await orchestrator._run_legacy_orchestrated_task("private task")

    assert result.final_answer == "answer"
    assert result.storage_mode == "ephemeral"
    assert result.cleanup_verified is True
    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.asyncio
async def test_orchestrator_cleans_ephemeral_workspace_after_exception(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    orchestrator._run_task = AsyncMock(side_effect=RuntimeError("private failure detail"))

    result = await orchestrator._run_legacy_orchestrated_task("private task")

    assert result.status == "FAILED"
    assert result.cleanup_verified is True
    assert result.provider_call_records == []
    assert "private failure detail" not in result.final_answer
    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.asyncio
async def test_failed_lite_run_reports_selected_mode_before_cleanup(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path, execution_mode="lite")
    orchestrator._run_task = AsyncMock(side_effect=RuntimeError("synthetic setup failure"))
    snapshots = []

    def capture_diagnostics(snapshot):
        assert list((tmp_path / "ephemeral").glob("*"))
        snapshots.append(snapshot)

    result = await orchestrator._run_legacy_orchestrated_task(
        "mode metadata test",
        diagnostics_callback=capture_diagnostics,
    )

    assert result.execution_mode == "lite"
    assert snapshots[0]["execution_mode"] == "lite"
    assert result.cleanup_verified is True
    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.asyncio
async def test_orchestrator_cleans_ephemeral_workspace_after_cancellation(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    orchestrator._run_task = AsyncMock(side_effect=asyncio.CancelledError())
    snapshots = []

    def capture_diagnostics(snapshot):
        if snapshot["diagnostic_phase"] == "before_cleanup":
            assert list((tmp_path / "ephemeral").glob("*"))
        else:
            assert list((tmp_path / "ephemeral").glob("*")) == []
        snapshots.append(snapshot)

    with pytest.raises(asyncio.CancelledError):
        await orchestrator._run_legacy_orchestrated_task("private task", diagnostics_callback=capture_diagnostics)

    assert snapshots[0]["diagnostic_phase"] == "before_cleanup"
    assert snapshots[0]["status"] == "INTERRUPTED"
    assert snapshots[0]["status_reasons"] == ["execution_cancelled"]
    assert snapshots[1]["diagnostic_phase"] == "after_cleanup"
    assert snapshots[1]["cleanup_mode"] == "ephemeral"
    assert snapshots[1]["cleanup_verified"] is True
    assert snapshots[1]["cleanup_removed"] is True
    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.asyncio
async def test_orchestrator_cleans_ephemeral_workspace_after_timeout(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)

    async def wait_forever(task, **kwargs):
        await asyncio.Event().wait()

    orchestrator._run_task = AsyncMock(side_effect=wait_forever)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(orchestrator._run_legacy_orchestrated_task("private timeout task"), timeout=0.05)

    assert list((tmp_path / "ephemeral").glob("*")) == []


@pytest.mark.asyncio
async def test_orchestrator_retains_only_when_persistent_mode_selected(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path, persistent=True)
    snapshots = []
    orchestrator._run_task = AsyncMock(side_effect=lambda task, **kwargs: MedhaResult(
        execution_id=kwargs["execution_id"], task=task, final_answer="answer"
    ))

    def capture_diagnostics(snapshot):
        assert list((tmp_path / "persistent").glob("*"))
        snapshots.append(snapshot)

    result = await orchestrator._run_legacy_orchestrated_task("private task", diagnostics_callback=capture_diagnostics)

    assert result.storage_mode == "persistent"
    assert result.cleanup_verified is None
    assert snapshots[0]["status"] == "SUCCESS"
    retained = list((tmp_path / "persistent").glob("*"))
    assert len(retained) == 1
    state = json.loads((retained[0] / ExecutionWorkspace.STATE_FILENAME).read_text(encoding="utf-8"))
    assert state["state"] == "COMPLETED"


@pytest.mark.asyncio
async def test_ephemeral_context_overrides_persistent_orchestrator(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path, persistent=True)
    orchestrator._run_task = AsyncMock(side_effect=lambda task, **kwargs: MedhaResult(
        execution_id=kwargs["execution_id"], task=task, final_answer="answer"
    ))

    with storage_mode_context("ephemeral"):
        result = await orchestrator._run_legacy_orchestrated_task("private task")

    assert result.storage_mode == "ephemeral"
    assert result.cleanup_verified is True
    assert list((tmp_path / "ephemeral").glob("*")) == []
    assert list((tmp_path / "persistent").glob("*")) == []


@pytest.mark.asyncio
async def test_orchestrator_reports_ephemeral_workspace_cleanup_failure(monkeypatch, tmp_path):
    orchestrator = _mock_orchestrator(monkeypatch, tmp_path)
    orchestrator._run_task = AsyncMock(side_effect=lambda task, **kwargs: MedhaResult(
        execution_id=kwargs["execution_id"], task=task, final_answer="answer"
    ))

    def fail_removal(path):
        raise PermissionError("private filesystem detail")

    monkeypatch.setattr("storage.workspace.shutil.rmtree", fail_removal)

    result = await orchestrator._run_legacy_orchestrated_task("private task")

    assert result.status == "PARTIAL_FAILURE"
    assert result.cleanup_verified is False
    assert result.cleanup_error == "PermissionError"
    assert result.error == "Execution completed, but ephemeral workspace cleanup could not be verified."
    assert "ephemeral_workspace_cleanup_unverified" in result.execution_status_reasons
    assert list((tmp_path / "ephemeral").glob("*"))
