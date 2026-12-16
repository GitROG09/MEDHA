
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.orchestrator import MedhaResult
from mcp_server.registry import ExecutionRegistry
from mcp_server.tools import (
    get_execution_result_impl,
    get_execution_status_impl,
    get_verification_report_impl,
    start_medha_task_impl,
    run_medha_task_impl,
)


def create_result():
    return MedhaResult(
        execution_id="exec_background_test",
        task="Test background execution",
        final_answer="Background task completed",
        status="SUCCESS",
        storage_mode="persistent",
        verification_report={
            "total_claims": 1,
            "accepted_claims": [{"claim_id": "c1"}],
            "rejected_claims": [],
            "support_rate": 1.0,
        },
        claims=[{"claim_id": "c1", "status": "SUPPORTED"}],
        evidence=[{"evidence_id": "e1"}],
    )


async def wait_for_status(registry, job_id, expected):
    for _ in range(100):
        result = await registry.get_job(job_id, include_result=True)

        if result["status"] == expected:
            return result

        await asyncio.sleep(0.01)

    raise AssertionError(f"Job did not reach {expected}.")


@pytest.mark.asyncio
async def test_background_submission_and_result(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    mock_orchestrator = MagicMock()
    mock_orchestrator.run_task = AsyncMock(return_value=create_result())

    submitted = await start_medha_task_impl(
        "Test background task",
        registry=registry,
        orchestrator_factory=lambda: mock_orchestrator,
    )

    assert submitted["job_id"].startswith("mcp_")

    completed = await wait_for_status(
        registry,
        submitted["job_id"],
        "COMPLETED",
    )

    assert completed["medha_execution_id"] == "exec_background_test"

    result = await get_execution_result_impl(
        submitted["job_id"],
        registry=registry,
    )

    assert result["result"]["final_answer"] == "Background task completed"


@pytest.mark.asyncio
async def test_ephemeral_background_result_is_memory_only_and_consumed(tmp_path):
    registry = ExecutionRegistry(
        logs_dir=tmp_path,
        persist_records=False,
        result_ttl_seconds=60,
    )

    async def runner():
        result = create_result()
        result.storage_mode = "ephemeral"
        result.synthesis_audit = {
            "original_synthesis_unverified": "Unvalidated assertion.",
            "findings": [{"text": "Unvalidated assertion.", "classification": "unmapped"}],
        }
        return result

    submitted = await registry.submit("Sensitive task", runner)
    await wait_for_status(registry, submitted["job_id"], "AWAITING_DELIVERY")
    assert list(tmp_path.glob("mcp_execution_*.json")) == []
    retained = await registry.get_job(submitted["job_id"], include_result=True)
    assert retained["task"] == ""
    assert retained["result"]["final_answer"] == "Background task completed"

    delivered = await get_execution_result_impl(submitted["job_id"], registry=registry)

    assert delivered["result"]["final_answer"] == "Background task completed"
    assert "original_synthesis_unverified" not in delivered["result"]["synthesis_audit"]
    assert delivered["result"]["synthesis_audit"]["findings"] == [{"classification": "unmapped"}]
    after_delivery = await registry.get_job(submitted["job_id"], include_result=True)
    assert after_delivery["status"] == "COMPLETED"
    assert after_delivery["result"] is None
    assert list(tmp_path.glob("mcp_execution_*.json")) == []


@pytest.mark.asyncio
async def test_unclaimed_ephemeral_result_expires_from_memory(tmp_path):
    registry = ExecutionRegistry(
        logs_dir=tmp_path,
        persist_records=False,
        result_ttl_seconds=1,
    )

    async def runner():
        result = create_result()
        result.storage_mode = "ephemeral"
        return result

    submitted = await registry.submit("Unclaimed task", runner)
    await wait_for_status(registry, submitted["job_id"], "AWAITING_DELIVERY")
    await asyncio.sleep(1.2)

    assert await registry.get_job(submitted["job_id"], include_result=True) is None
    assert list(tmp_path.glob("mcp_execution_*.json")) == []
    await registry.shutdown()


@pytest.mark.asyncio
async def test_ephemeral_shutdown_discards_undelivered_result(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=False, result_ttl_seconds=60)

    async def runner():
        result = create_result()
        result.storage_mode = "ephemeral"
        return result

    submitted = await registry.submit("Sensitive shutdown task", runner)
    await wait_for_status(registry, submitted["job_id"], "AWAITING_DELIVERY")
    await registry.shutdown()

    assert await registry.get_job(submitted["job_id"], include_result=True) is None
    assert list(tmp_path.glob("mcp_execution_*.json")) == []


@pytest.mark.asyncio
async def test_background_status(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    mock_orchestrator = MagicMock()
    mock_orchestrator.run_task = AsyncMock(return_value=create_result())

    submitted = await start_medha_task_impl(
        "Status test",
        registry=registry,
        orchestrator_factory=lambda: mock_orchestrator,
    )

    await wait_for_status(registry, submitted["job_id"], "COMPLETED")

    status = await get_execution_status_impl(
        submitted["job_id"],
        registry=registry,
    )

    assert status["job_id"] == submitted["job_id"]
    assert status["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_background_exception_is_sanitized_in_status_and_persistence(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    sensitive_error = "Authorization: Bearer test-provider-secret"

    async def runner():
        raise RuntimeError(sensitive_error)

    submitted = await registry.submit("Failure test", runner)
    failed = await wait_for_status(registry, submitted["job_id"], "FAILED")
    status = await get_execution_status_impl(submitted["job_id"], registry=registry)
    persisted_record = tmp_path / f"mcp_execution_{submitted['job_id']}.json"

    assert failed["error"] == "The provider request failed; execution stopped safely."
    assert status["error"] == failed["error"]
    assert sensitive_error not in persisted_record.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_verification_report_by_job_id_is_unavailable(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    mock_orchestrator = MagicMock()
    mock_orchestrator.run_task = AsyncMock(return_value=create_result())

    submitted = await start_medha_task_impl(
        "Verification test",
        registry=registry,
        orchestrator_factory=lambda: mock_orchestrator,
    )

    await wait_for_status(registry, submitted["job_id"], "COMPLETED")

    report = await get_verification_report_impl(
        submitted["job_id"],
        registry=registry,
    )

    assert report["available"] is True
    assert report["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_invalid_background_task(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    result = await start_medha_task_impl(
        "   ",
        registry=registry,
    )

    assert result["status"] == "REJECTED"
    assert "error" in result


@pytest.mark.asyncio
async def test_capacity_limit_and_concurrent_submissions(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, max_active_jobs=2)
    started = asyncio.Event()
    release = asyncio.Event()

    async def runner():
        started.set()
        await release.wait()
        return create_result()

    submissions = await asyncio.gather(
        *[registry.submit(f"Task {index}", runner) for index in range(2)]
    )
    assert len({item["job_id"] for item in submissions}) == 2
    await started.wait()

    with pytest.raises(RuntimeError, match="capacity reached"):
        await registry.submit("Task over capacity", runner)

    release.set()
    for submission in submissions:
        await wait_for_status(registry, submission["job_id"], "AWAITING_DELIVERY")
        delivered = await get_execution_result_impl(submission["job_id"], registry=registry)
        assert delivered["result"]["final_answer"] == "Background task completed"
        completed = await registry.get_job(submission["job_id"])
        assert completed["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_failed_ephemeral_execution_clears_task_text(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=False)

    async def runner():
        raise RuntimeError("private failure detail")

    submitted = await registry.submit("Sensitive task content", runner)
    failed = await wait_for_status(registry, submitted["job_id"], "FAILED")

    assert failed["task"] == ""
    assert failed["error"] == "The provider request failed; execution stopped safely."
    assert list(tmp_path.glob("mcp_execution_*.json")) == []


@pytest.mark.asyncio
async def test_failed_background_execution_is_persisted(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        raise RuntimeError("background failure")

    submitted = await registry.submit("Failure test", runner)
    failed = await wait_for_status(registry, submitted["job_id"], "FAILED")

    assert failed["error"] == "The provider request failed; execution stopped safely."
    recovered = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    recovered_job = await recovered.get_job(submitted["job_id"])
    assert recovered_job["status"] == "FAILED"
    assert recovered_job["error"] == failed["error"]


@pytest.mark.asyncio
async def test_cancellation_is_graceful_and_isolated(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    started = asyncio.Event()

    async def runner():
        started.set()
        await asyncio.Event().wait()

    submitted = await registry.submit("Cancel test", runner)
    await started.wait()
    cancelled = await registry.cancel(submitted["job_id"])

    assert cancelled["status"] == "RUNNING"
    assert cancelled["cancellation_requested"] is True
    final = await wait_for_status(registry, submitted["job_id"], "CANCELLED")
    assert "cancelled" in final["error"].lower()


@pytest.mark.asyncio
async def test_completed_result_and_interrupted_job_recover_after_restart(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        return create_result()

    completed = await registry.submit("Recovery test", runner)
    await wait_for_status(registry, completed["job_id"], "COMPLETED")

    restarted = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    recovered = await restarted.get_job(completed["job_id"], include_result=True)
    assert recovered["status"] == "COMPLETED"
    assert recovered["result"]["execution_id"] == "exec_background_test"

    active_path = tmp_path / "mcp_execution_mcp_active.json"
    active_path.write_text(
        json.dumps({
            "job_id": "mcp_active",
            "task": "Interrupted task",
            "status": "RUNNING",
            "created_at": "2026-11-05T00:00:00+00:00",
            "started_at": "2026-11-05T00:00:01+00:00",
            "updated_at": "2026-11-05T00:00:01+00:00",
            "result": None,
            "error": None,
        }),
        encoding="utf-8",
    )
    interrupted = await restarted.get_job("mcp_active")
    assert interrupted["status"] == "INTERRUPTED"
    assert "not automatically resumed" in interrupted["error"]


@pytest.mark.asyncio
async def test_verification_report_does_not_read_legacy_claim_payloads(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    result = create_result()
    result.verification_report.update({
        "unverifiable_claims": [{"claim_id": "c2"}],
        "unreviewed_claims": [{"claim_id": "c3"}],
        "needs_revision_claims": [{"claim_id": "c4"}],
        "repair_history": [{"claim_id": "c4", "status": "NEEDS_REVISION"}],
    })
    result.review_decisions = [{"claim_id": "c1", "decision": "ACCEPT"}]

    async def runner():
        return result

    submitted = await registry.submit("Report test", runner)
    await wait_for_status(registry, submitted["job_id"], "COMPLETED")
    report = await get_verification_report_impl(submitted["job_id"], registry=registry)

    assert report["available"] is True
    assert report["status"] == "PARTIALLY_COMPLETED"


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "expected"), [
    ("not_performed", "NOT_PERFORMED"),
    ("completed", "COMPLETED"),
    ("partial", "PARTIALLY_COMPLETED"),
    ("interrupted", "INTERRUPTED"),
])
async def test_verification_status_reflects_retained_execution(tmp_path, scenario, expected):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    result = create_result()
    if scenario == "not_performed":
        result.execution_mode = "single_pass"
        result.verification_report = {"status": "NOT_PERFORMED"}
    elif scenario in {"partial", "interrupted"}:
        result.verification_report["total_claims"] = 2
        result.verification_report["unreviewed_claims"] = [{"claim_id": "c2"}]
        result.claims.append({"claim_id": "c2", "status": "UNREVIEWED"})
        if scenario == "interrupted":
            result.execution_status_reasons = ["verification_interrupted_provider_quota"]

    async def runner():
        return result

    submitted = await registry.submit("Status fixture", runner)
    await wait_for_status(registry, submitted["job_id"], "COMPLETED")
    report = await get_verification_report_impl(submitted["job_id"], registry=registry)
    assert report["status"] == expected
    assert report["available"] is (scenario != "not_performed")


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [
    "specialist_execution_stopped_provider_quota",
    "deliberation_interrupted_local_budget",
    "claim_extraction_interrupted_provider_quota",
])
async def test_verification_reports_interruption_before_any_review(tmp_path, reason):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    result = create_result()
    result.status = "FAILED"
    result.execution_status_reasons = [reason]
    result.verification_report = {
        "total_claims": 0, "verification_strategy": "ADVERSARIAL", "review_decisions": [],
    }
    result.claims = []

    async def runner():
        return result

    submitted = await registry.submit("Stopped before review", runner)
    await wait_for_status(registry, submitted["job_id"], "FAILED")
    report = await get_verification_report_impl(submitted["job_id"], registry=registry)
    assert report["status"] == "INTERRUPTED"


@pytest.mark.asyncio
async def test_empty_verification_report_is_not_completed(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    result = create_result()
    result.verification_report = {"total_claims": 0, "verification_strategy": "ADVERSARIAL"}
    result.claims = []

    async def runner():
        return result

    submitted = await registry.submit("No review", runner)
    await wait_for_status(registry, submitted["job_id"], "COMPLETED")
    report = await get_verification_report_impl(submitted["job_id"], registry=registry)
    assert report["status"] == "NOT_PERFORMED"
    assert report["available"] is False


@pytest.mark.asyncio
async def test_reviewed_claims_do_not_hide_incomplete_claim_extraction(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    result = create_result()
    result.execution_status_reasons = ["claim_extraction_incomplete"]

    async def runner():
        return result

    submitted = await registry.submit("Incomplete extraction", runner)
    await wait_for_status(registry, submitted["job_id"], "COMPLETED")
    report = await get_verification_report_impl(submitted["job_id"], registry=registry)
    assert report["status"] == "PARTIALLY_COMPLETED"


@pytest.mark.asyncio
async def test_tool_option_validation(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    with pytest.raises(TypeError):
        await start_medha_task_impl("valid task", max_concurrency=0, registry=registry)
    invalid_sync = await run_medha_task_impl(
        "   ",
    )

    assert invalid_sync["status"] == "FAILED"
    assert "empty" in invalid_sync["error"].lower()
