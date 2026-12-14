
import json
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

from benchmark.baseline import SingleAgentBaseline
from config.settings import LOGS_DIR, MCP_MAX_RECORDS, MEDHA_DOCUMENTS_DIR, MEDHA_STORAGE_MODE
from core.orchestrator import MedhaOrchestrator, MedhaResult
from mcp_server.registry import ExecutionRegistry, execution_registry
from utils.logger import get_logger

logger = get_logger("mcp_tools")

# Cache of completed in-memory executions.
_execution_cache: Dict[str, MedhaResult] = OrderedDict()


def _validate_task(task: str) -> Optional[str]:
    if not task or not task.strip():
        return "Task description cannot be empty."
    return None


def cache_execution_result(result: MedhaResult) -> None:
    """Store execution result in memory for legacy query tools."""
    if result.storage_mode == "persistent":
        _execution_cache[result.execution_id] = result
        _execution_cache.move_to_end(result.execution_id)
        while len(_execution_cache) > MCP_MAX_RECORDS:
            _execution_cache.popitem(last=False)


def get_cached_or_logged_execution(
    execution_id: str,
) -> Optional[Dict[str, Any]]:
    """Retrieve an execution record from cache or execution logs."""
    if execution_id in _execution_cache:
        return _execution_cache[execution_id].model_dump(mode="json")

    if MEDHA_STORAGE_MODE != "persistent":
        return None

    log_path = LOGS_DIR / f"execution_{execution_id}.json"

    if log_path.exists():
        try:
            with open(log_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to read execution log: %s", exc)

    return None


async def run_medha_task_impl(
    task: str,
    orchestrator: Optional[MedhaOrchestrator] = None,
    documents: Optional[list[str]] = None,
    source_urls: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """Execute a task synchronously through MEDHA."""
    validation_error = _validate_task(task)
    if validation_error:
        return {"error": validation_error, "status": "FAILED"}

    orch = orchestrator or MedhaOrchestrator(
        storage_mode=MEDHA_STORAGE_MODE,
    )

    result = await orch.run_task(
        task,
        documents=documents,
        source_urls=source_urls,
        storage_mode=MEDHA_STORAGE_MODE,
        allowed_document_root=str(MEDHA_DOCUMENTS_DIR),
    )
    cache_execution_result(result)

    return {
        "execution_id": result.execution_id,
        "task": result.task,
        "final_answer": result.final_answer,
        "status": result.status,
        "duration_seconds": result.duration_seconds,
        "provider": result.provider,
        "model": result.model,
        "request_count": result.request_count,
        "retry_count": result.retry_count,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "token_usage": result.token_usage,
        "token_usage_source": result.token_usage_source,
        "storage_mode": result.storage_mode,
        "cleanup_verified": result.cleanup_verified,
        "cleanup_error": result.cleanup_error,
        "retrieval_diagnostics": result.retrieval_diagnostics,
        "error": result.error,
    }


async def start_medha_task_impl(
    task: str,
    registry: Optional[ExecutionRegistry] = None,
    orchestrator_factory: Optional[Callable[[], MedhaOrchestrator]] = None,
    documents: Optional[list[str]] = None,
    source_urls: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """Submit a MEDHA task for background execution."""
    validation_error = _validate_task(task)
    if validation_error:
        return {
            "error": validation_error,
            "status": "REJECTED",
        }

    job_registry = registry or execution_registry

    async def runner():
        orch = (
            orchestrator_factory()
            if orchestrator_factory is not None
            else MedhaOrchestrator(
                storage_mode=MEDHA_STORAGE_MODE,
            )
        )

        result = await orch.run_task(
            task,
            documents=documents,
            source_urls=source_urls,
            storage_mode=MEDHA_STORAGE_MODE,
            allowed_document_root=str(MEDHA_DOCUMENTS_DIR),
        )
        cache_execution_result(result)
        return result

    try:
        job = await job_registry.submit(task, runner)
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "task": job["task"],
            "created_at": job["created_at"],
            "message": "MEDHA execution accepted for background processing.",
        }

    except (ValueError, RuntimeError, TypeError) as exc:
        logger.warning("Unable to submit MEDHA task: %s", exc)
        return {
            "error": str(exc),
            "status": "REJECTED",
        }


async def get_execution_status_impl(
    execution_id: str,
    registry: Optional[ExecutionRegistry] = None,
) -> Dict[str, Any]:
    """Retrieve live job status or a legacy MEDHA execution status."""
    if not execution_id:
        return {"error": "Execution ID must be provided."}

    job_registry = registry or execution_registry

    # First, check the MCP background-job registry.
    job = await job_registry.get_job(execution_id)

    if job is not None:
        return {
            "job_id": job["job_id"],
            "medha_execution_id": job["medha_execution_id"],
            "status": job["status"],
            "created_at": job["created_at"],
            "started_at": job["started_at"],
            "finished_at": job["finished_at"],
            "error": job["error"],
        }

    # Preserve compatibility with existing MEDHA execution IDs.
    data = get_cached_or_logged_execution(execution_id)

    if not data:
        return {"error": f"Execution ID '{execution_id}' not found."}

    metadata = data.get("metadata") or {}
    return {
        "execution_id": execution_id,
        "status": data.get("status", "UNKNOWN"),
        "duration_seconds": data.get("duration_seconds"),
        "provider": data.get("provider", metadata.get("provider")),
        "model": data.get("model", metadata.get("model")),
        "request_count": data.get("request_count", metadata.get("request_count")),
        "retry_count": data.get("retry_count", metadata.get("retry_count")),
        "token_usage": data.get("token_usage", metadata.get("token_usage")),
        "token_usage_source": data.get("token_usage_source", metadata.get("token_usage_source", "unavailable")),
        "error": data.get("error"),
    }


async def get_execution_result_impl(
    job_id: str,
    registry: Optional[ExecutionRegistry] = None,
) -> Dict[str, Any]:
    """Retrieve the final MEDHA result for a background job."""
    if not job_id:
        return {"error": "Job ID must be provided."}

    job_registry = registry or execution_registry

    job = await job_registry.get_job(job_id, include_result=True)

    if job is None:
        return {"error": f"Job ID '{job_id}' not found."}

    if job["status"] in {"QUEUED", "RUNNING"}:
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": "Execution is still in progress.",
        }

    if job["status"] == "INTERRUPTED":
        return {
            "job_id": job_id,
            "status": "INTERRUPTED",
            "error": job["error"],
        }

    if not job.get("result"):
        return {
            "job_id": job_id,
            "status": job["status"],
            "error": job["error"] or "No execution result is available.",
        }

    response = {
        "job_id": job_id,
        "status": job["status"],
        "result": job["result"],
    }
    await job_registry.consume_result(job_id)
    return response


async def get_verification_report_impl(
    execution_id: str,
    registry: Optional[ExecutionRegistry] = None,
) -> Dict[str, Any]:
    """Legacy compatibility response; the single-pass system does not run verification."""
    if not execution_id:
        return {"error": "Execution ID must be provided."}
    return {
        "available": False,
        "execution_id": execution_id,
        "message": "Claim verification is not performed by single-pass MEDHA execution.",
    }


async def run_baseline_impl(
    task: str,
    model: Optional[str] = None,
    baseline_runner: Optional[SingleAgentBaseline] = None,
) -> Dict[str, Any]:
    """Run the single-agent baseline."""
    if not task or not task.strip():
        return {"error": "Task description cannot be empty."}

    runner = baseline_runner or SingleAgentBaseline(model=model)
    result = await runner.run(task)

    return result.model_dump()
