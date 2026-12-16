
import asyncio
import pytest

from mcp_server.registry import ExecutionRegistry


@pytest.mark.asyncio
async def test_submit_and_complete(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        await asyncio.sleep(0.01)
        return {
            "execution_id": "exec_test_1",
            "status": "SUCCESS",
            "final_answer": "Test completed",
        }

    submitted = await registry.submit("Test MEDHA task", runner)

    assert submitted["status"] == "QUEUED"
    assert submitted["job_id"].startswith("mcp_")

    for _ in range(50):
        result = await registry.get_job(submitted["job_id"])

        if result["status"] == "COMPLETED":
            break

        await asyncio.sleep(0.01)

    assert result["status"] == "COMPLETED"
    assert result["medha_execution_id"] == "exec_test_1"


@pytest.mark.asyncio
async def test_failed_execution(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        raise RuntimeError("Simulated failure")

    submitted = await registry.submit("Failure test", runner)

    for _ in range(50):
        result = await registry.get_job(submitted["job_id"])

        if result["status"] == "FAILED":
            break

        await asyncio.sleep(0.01)

    assert result["status"] == "FAILED"
    assert result["error"] == "The provider request failed; execution stopped safely."


@pytest.mark.asyncio
async def test_persistent_result_recovery(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        return {
            "execution_id": "exec_persist",
            "status": "SUCCESS",
            "final_answer": "Persisted output",
        }

    submitted = await registry.submit("Persistence test", runner)

    for _ in range(50):
        result = await registry.get_job(
            submitted["job_id"],
            include_result=True,
        )

        if result["status"] == "COMPLETED":
            break

        await asyncio.sleep(0.01)

    new_registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    recovered = await new_registry.get_job(
        submitted["job_id"],
        include_result=True,
    )

    assert recovered["status"] == "COMPLETED"
    assert recovered["result"]["final_answer"] == "Persisted output"


@pytest.mark.asyncio
async def test_interrupted_execution_recovery(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    async def runner():
        await asyncio.sleep(10)

    submitted = await registry.submit("Interrupted task", runner)

    for _ in range(50):
        result = await registry.get_job(submitted["job_id"])

        if result["status"] == "RUNNING":
            break

        await asyncio.sleep(0.01)

    # Simulate a new server process.
    new_registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)

    recovered = await new_registry.get_job(submitted["job_id"])

    assert recovered["status"] == "INTERRUPTED"

    # Clean up the original background task.
    original_job = registry._jobs[submitted["job_id"]]
    original_job._task_handle.cancel()

    with pytest.raises(asyncio.CancelledError):
        await original_job._task_handle


@pytest.mark.asyncio
async def test_cancelled_execution_retains_partial_result(tmp_path):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    started = asyncio.Event()

    async def runner():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as cancellation:
            cancellation.partial_result = {
                "execution_id": "exec_partial",
                "status": "CANCELLED",
                "final_answer": "Specialist work completed before cancellation.",
                "task_results": [{
                    "subtask_id": "T1",
                    "status": "COMPLETED",
                    "output": "Partial specialist result.",
                }],
            }
            raise

    submitted = await registry.submit("Retain MCP partial output", runner)
    job = registry._jobs[submitted["job_id"]]
    worker = job._task_handle
    await started.wait()
    await registry.cancel(submitted["job_id"])
    await asyncio.gather(worker, return_exceptions=True)

    recovered = await registry.get_job(submitted["job_id"], include_result=True)
    assert recovered["status"] == "CANCELLED"
    assert recovered["result"]["task_results"][0]["output"] == "Partial specialist result."


@pytest.mark.asyncio
async def test_result_wins_when_cancellation_races_with_finalization(tmp_path, monkeypatch):
    registry = ExecutionRegistry(logs_dir=tmp_path, persist_records=True)
    started = asyncio.Event()
    release_runner = asyncio.Event()
    serialized = asyncio.Event()
    original_serialize = registry._serialize_result

    def mark_serialized(raw_result):
        result = original_serialize(raw_result)
        serialized.set()
        return result

    monkeypatch.setattr(registry, "_serialize_result", mark_serialized)

    async def runner():
        started.set()
        await release_runner.wait()
        return {
            "execution_id": "exec-won",
            "status": "SUCCESS",
            "final_answer": "Completed before cancellation finalization.",
        }

    submitted = await registry.submit("Race cancellation with completion", runner)
    job = registry._jobs[submitted["job_id"]]
    worker = job._task_handle
    await started.wait()

    await registry._lock.acquire()
    cancel_request = asyncio.create_task(registry.cancel(submitted["job_id"]))
    await asyncio.sleep(0)
    release_runner.set()
    await serialized.wait()
    registry._lock.release()

    cancel_response = await cancel_request
    await asyncio.gather(worker, return_exceptions=True)
    result = await registry.get_job(submitted["job_id"], include_result=True)

    assert cancel_response["cancellation_requested"] is True
    assert result["status"] == "COMPLETED"
    assert result["result"]["final_answer"] == "Completed before cancellation finalization."


@pytest.mark.asyncio
async def test_active_job_limit(tmp_path):
    registry = ExecutionRegistry(
        logs_dir=tmp_path,
        max_active_jobs=1,
    )

    gate = asyncio.Event()

    async def runner():
        await gate.wait()
        return {"status": "SUCCESS"}

    await registry.submit("First task", runner)

    with pytest.raises(RuntimeError, match="capacity reached"):
        await registry.submit("Second task", runner)

    gate.set()

    await asyncio.sleep(0.05)
