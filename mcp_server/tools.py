
import asyncio
import json
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

from benchmark.baseline import SingleAgentBaseline
from api.security import sanitize_payload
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

    try:
        result = await orch.run_task(
            task,
            documents=documents,
            source_urls=source_urls,
            storage_mode=MEDHA_STORAGE_MODE,
            allowed_document_root=str(MEDHA_DOCUMENTS_DIR),
        )
    except asyncio.CancelledError as cancellation:
        partial_result = getattr(cancellation, "partial_result", None)
        if hasattr(partial_result, "model_dump"):
            partial_result = partial_result.model_dump(mode="json")
        if not isinstance(partial_result, dict):
            partial_result = {
                "task": task,
                "status": "CANCELLED",
                "final_answer": (
                    "Execution was cancelled before partial results could be recovered."
                ),
                "verification_report": {},
            }
        partial_result["status"] = "CANCELLED"
        partial_result.setdefault("task", task)
        partial_result.setdefault("error", "Execution was cancelled.")
        return _foreground_execution_summary(partial_result, job_status="CANCELLED")

    cache_execution_result(result)
    return _foreground_execution_summary(result.model_dump(mode="json"))


def _foreground_execution_summary(
    data: Dict[str, Any],
    *,
    job_status: str = "",
) -> Dict[str, Any]:
    return sanitize_payload({
        "execution_id": data.get("execution_id"),
        "task": data.get("task"),
        "final_answer": data.get("final_answer"),
        "synthesis_audit": data.get("synthesis_audit"),
        "verification": _verification_summary(data, job_status=job_status),
        "verification_report": data.get("verification_report"),
        "task_results": data.get("task_results") or [],
        "claims": data.get("claims") or [],
        "evidence": data.get("evidence") or [],
        "review_decisions": data.get("review_decisions") or [],
        "repair_history": data.get("repair_history") or [],
        "status": data.get("status", "UNKNOWN"),
        "duration_seconds": data.get("duration_seconds"),
        "provider": data.get("provider"),
        "model": data.get("model"),
        "request_count": data.get("request_count"),
        "retry_count": data.get("retry_count"),
        "input_tokens": data.get("input_tokens"),
        "output_tokens": data.get("output_tokens"),
        "token_usage": data.get("token_usage"),
        "token_usage_source": data.get("token_usage_source", "unavailable"),
        "storage_mode": data.get("storage_mode"),
        "cleanup_verified": data.get("cleanup_verified"),
        "cleanup_error": data.get("cleanup_error"),
        "retrieval_diagnostics": data.get("retrieval_diagnostics") or [],
        "error": data.get("error"),
    })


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
            "cancellation_requested": job.get("cancellation_requested", False),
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
            "cancellation_requested": job.get("cancellation_requested", False),
            "message": (
                "Cancellation was requested; execution cleanup is in progress."
                if job.get("cancellation_requested")
                else "Execution is still in progress."
            ),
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

    response = sanitize_payload({
        "job_id": job_id,
        "status": job["status"],
        "result": job["result"],
    })
    await job_registry.consume_result(job_id)
    return response


async def get_verification_report_impl(
    execution_id: str,
    registry: Optional[ExecutionRegistry] = None,
) -> Dict[str, Any]:
    """Report the verification state of the retained execution, without consuming it."""
    if not execution_id:
        return {"error": "Execution ID must be provided."}
    job = await (registry or execution_registry).get_job(execution_id, include_result=True)
    if job is not None:
        if not job.get("result"):
            status = "INTERRUPTED" if job["status"] in {"INTERRUPTED", "CANCELLED"} else "UNAVAILABLE"
            return {"available": False, "execution_id": execution_id, "status": status,
                    "message": "Verification results are not available for this job."}
        return sanitize_payload({
            "execution_id": execution_id, **_verification_summary(job["result"], job["status"]),
        })
    data = get_cached_or_logged_execution(execution_id)
    if data is None:
        return {"error": f"Execution ID '{execution_id}' not found."}
    return sanitize_payload({"execution_id": execution_id, **_verification_summary(data)})


def _verification_summary(data: Dict[str, Any], job_status: str = "") -> Dict[str, Any]:
    metadata = data.get("metadata") or {}
    report = data.get("verification_report") or metadata.get("verification_report")
    reasons = data.get("execution_status_reasons") or metadata.get("execution_status_reasons") or []
    interrupted = job_status in {"CANCELLED", "INTERRUPTED"} or any(
        str(reason).startswith((
            "verification_interrupted", "repair_interrupted", "execution_cancelled",
            "deliberation_interrupted", "claim_extraction_interrupted",
            "specialist_execution_stopped",
        ))
        for reason in reasons
    )
    if data.get("execution_mode") == "single_pass" or (
        isinstance(report, dict) and report.get("status") == "NOT_PERFORMED"
    ):
        return {"available": False, "status": "NOT_PERFORMED",
                "message": "Independent verification was not performed."}
    if not isinstance(report, dict) or not report:
        return {
            "available": False,
            "status": "INTERRUPTED" if interrupted else "UNAVAILABLE",
            "message": (
                "Verification was interrupted before a report was available."
                if interrupted
                else "Verification results are unavailable."
            ),
        }
    categories = (
        "accepted_claims", "rejected_claims", "needs_revision_claims",
        "unverifiable_claims", "unreviewed_claims",
    )
    counts = {key: len(report.get(key) or []) for key in categories}
    unreviewed = counts["unreviewed_claims"] or any(
        claim.get("status") in {"PENDING", "UNREVIEWED"}
        for claim in (data.get("claims") or []) if isinstance(claim, dict)
    )
    known_count = sum(counts.values())
    total = report.get("total_claims")
    incomplete = (
        unreviewed or not isinstance(total, int) or known_count != total
        or "claim_extraction_incomplete" in reasons
    )
    reviewed_count = sum(counts[key] for key in categories if key != "unreviewed_claims")
    review_decisions = report.get("review_decisions") or data.get("review_decisions")
    if interrupted:
        status = "INTERRUPTED"
    elif not reviewed_count and not review_decisions and isinstance(total, int):
        status = "NOT_PERFORMED"
    elif incomplete:
        status = "PARTIALLY_COMPLETED"
    elif reviewed_count or review_decisions:
        status = "COMPLETED"
    else:
        status = "UNAVAILABLE"
    return {
        "available": status not in {"UNAVAILABLE", "NOT_PERFORMED"},
        "status": status,
        "message": (
            "Verification was interrupted; completed decisions and pending claims are retained."
            if status == "INTERRUPTED" else
            "No independent claim reviews were recorded."
            if status == "NOT_PERFORMED" else
            "Verification is incomplete; some claims remain unreviewed or unavailable."
            if status == "PARTIALLY_COMPLETED" else
            "All recorded claims were reviewed; review support is not proof of truth."
            if status == "COMPLETED" else
            "Verification execution could not be established from the available result."
        ),
        "verification_report": report,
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

    return {**result.model_dump(), "verification_status": "NOT_PERFORMED"}
