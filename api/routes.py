import asyncio
import json
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from api.execution_manager import (
    ExecutionCapacityError,
    ExecutionNotFoundError,
    TERMINAL_STATUSES,
    WebExecutionManager,
)
from api.persisted_records import (
    available_benchmark_reports,
    find_persisted_execution,
    read_persisted_executions,
)
from api.schemas import (
    ExecutionAccepted,
    ExecutionDetailResponse,
    ExecutionPage,
    ExecutionSubmission,
    ExecutionSummary,
    ExecutionStatusResponse,
    BenchmarkReportsResponse,
    HealthResponse,
    SettingsResponse,
    VerificationResponse,
)
from api.security import sanitize_payload
from config import settings
from models.execution_policy import get_execution_mode_profile
from utils.cost_policy import provider_readiness


router = APIRouter(prefix="/api")
VERSION = "1.0.0"


def _manager(request: Request) -> WebExecutionManager:
    return request.app.state.execution_manager


def _provider_metadata() -> list[dict]:
    metadata = []
    for provider, model, key, confirmed, free_models in (
        (
            "groq",
            settings.GROQ_MODEL,
            settings.GROQ_API_KEY,
            settings.MEDHA_GROQ_FREE_TIER_CONFIRMED,
            settings.MEDHA_GROQ_FREE_MODELS,
        ),
        (
            "gemini",
            settings.GEMINI_MODEL,
            settings.GEMINI_API_KEY,
            settings.MEDHA_GEMINI_FREE_TIER_CONFIRMED,
            settings.MEDHA_GEMINI_FREE_MODELS,
        ),
    ):
        readiness = provider_readiness(provider, model=model, api_key=key)
        configured = bool(key and model)
        metadata.append({
            "id": provider,
            "model": model,
            "configured": configured,
            "configuration_status": "configured" if configured else "missing",
            "verification_status": "not_checked",
            "free_tier_confirmed": confirmed,
            "model_free_tier_approved": model in free_models if model else False,
            **readiness.as_dict(),
        })
    return metadata


def _find_persisted(execution_id: str) -> Optional[dict]:
    return find_persisted_execution(execution_id)


@router.post("/executions", response_model=ExecutionAccepted, status_code=202)
async def submit_execution(submission: ExecutionSubmission, request: Request):
    try:
        job = await _manager(request).submit(submission)
    except ExecutionCapacityError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    execution_id = job["execution_id"]
    return ExecutionAccepted(
        execution_id=execution_id,
        status=job["status"],
        created_at=job["created_at"],
        task=job["task"],
        status_url=f"/api/executions/{execution_id}/status",
        events_url=f"/api/executions/{execution_id}/events",
    )


@router.get("/executions", response_model=ExecutionPage)
async def list_executions(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    q: Optional[str] = Query(default=None, max_length=200),
    status: Optional[str] = Query(default=None, max_length=32),
    sort_by: Literal["created_at", "status", "duration_seconds", "task"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
):
    live = await _manager(request).list_executions(limit=60, offset=0)
    persisted = read_persisted_executions(limit=100, query=q, status=status)
    records = {item["execution_id"]: item for item in persisted}
    records.update({item["execution_id"]: item for item in live["items"]})
    items = list(records.values())
    if q:
        normalized_query = q.casefold()
        items = [
            item for item in items
            if normalized_query in item["task"].casefold()
            or normalized_query in item["execution_id"].casefold()
        ]
    if status:
        items = [item for item in items if item["status"].upper() == status.upper()]
    available = [item for item in items if item.get(sort_by) is not None]
    unavailable = [item for item in items if item.get(sort_by) is None]
    available.sort(key=lambda item: item[sort_by], reverse=sort_order == "desc")
    items = available + unavailable
    total = len(items)
    selected = items[offset:offset + limit]
    return {"items": selected, "total": total, "limit": limit, "offset": offset}


@router.get("/executions/{execution_id}", response_model=ExecutionDetailResponse)
async def get_execution(execution_id: str, request: Request):
    result = await _manager(request).get(execution_id)
    if result is None:
        result = _find_persisted(execution_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Execution not found.")
    return sanitize_payload(result)


@router.get("/executions/{execution_id}/status", response_model=ExecutionStatusResponse)
async def get_execution_status(execution_id: str, request: Request):
    status = await _manager(request).get_status(execution_id)
    if status is not None:
        return status
    result = _find_persisted(execution_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Execution not found.")
    return {
        "execution_id": execution_id,
        "status": result["status"],
        "duration_seconds": result["duration_seconds"],
        "source": "persisted",
    }


def _sse(event: str, data: dict, sequence: Optional[int] = None) -> str:
    lines = []
    if sequence is not None:
        lines.append(f"id: {sequence}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(sanitize_payload(data), separators=(",", ":")))
    return "\n".join(lines) + "\n\n"


@router.get("/executions/{execution_id}/events")
async def stream_execution_events(
    execution_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
):
    manager = _manager(request)
    detail = await manager.get(execution_id)
    if detail is None:
        if _find_persisted(execution_id) is not None:
            raise HTTPException(status_code=409, detail="Live event history is unavailable for persisted executions.")
        raise HTTPException(status_code=404, detail="Execution not found.")

    last_event_id = request.headers.get("last-event-id")
    try:
        cursor = max(after, int(last_event_id)) if last_event_id else after
    except ValueError:
        cursor = after

    async def event_stream():
        stream_cursor = cursor
        current = await manager.get(execution_id)
        if current is None:
            return
        events = await manager.get_events(execution_id, after_sequence=0)
        latest_sequence = events[-1]["sequence"] if events else 0
        yield _sse(
            "snapshot",
            {
                "execution_id": execution_id,
                "status": current["status"],
                "last_sequence": latest_sequence,
                "result_available": current["status"] in TERMINAL_STATUSES and "final_answer" in current,
            },
        )

        while True:
            events = await manager.get_events(execution_id, after_sequence=stream_cursor)
            if events is None:
                return
            for event in events:
                stream_cursor = event["sequence"]
                yield _sse(event["event_type"], event, sequence=stream_cursor)

            status = await manager.get_status(execution_id)
            if status is None or status["status"] in TERMINAL_STATUSES:
                return
            changed = await manager.wait_for_change(
                execution_id,
                after_sequence=stream_cursor,
                timeout=15.0,
            )
            if not changed:
                status = await manager.get_status(execution_id)
                if status is None or status["status"] in TERMINAL_STATUSES:
                    return
                yield ": keepalive\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/executions/{execution_id}/verification", response_model=VerificationResponse)
async def get_verification(execution_id: str, request: Request):
    result = await _manager(request).get(execution_id)
    if result is None:
        result = _find_persisted(execution_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Execution not found.")
    fields = ("claims", "evidence", "review_decisions", "repair_history", "verification_report")
    return {
        "execution_id": execution_id,
        "available": all(result.get(field) is not None for field in fields),
        "unavailable_fields": [field for field in fields if result.get(field) is None],
        **{field: result.get(field) for field in fields},
    }


@router.delete("/executions/{execution_id}")
async def cancel_execution(execution_id: str, request: Request):
    result = await _manager(request).cancel(execution_id)
    if result is None:
        if _find_persisted(execution_id) is not None:
            raise HTTPException(status_code=409, detail="Persisted executions cannot be cancelled.")
        raise HTTPException(status_code=404, detail="Execution not found.")
    if result["status"] in TERMINAL_STATUSES:
        return Response(status_code=204)
    return result


@router.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok", "version": VERSION, "providers": _provider_metadata()}


@router.get("/benchmark", response_model=BenchmarkReportsResponse)
async def benchmark_reports():
    return available_benchmark_reports()


@router.get("/settings", response_model=SettingsResponse)
async def safe_settings():
    profile = get_execution_mode_profile(settings.MEDHA_EXECUTION_MODE)
    return {
        "version": VERSION,
        "default_provider": settings.LLM_PROVIDER,
        "execution_mode": settings.MEDHA_EXECUTION_MODE,
        "max_specialists_per_execution": settings.MAX_SPECIALISTS_PER_EXECUTION,
        "max_concurrency": settings.MAX_CONCURRENT_AGENTS,
        "max_repair_iterations": settings.MAX_REPAIR_ITERATIONS,
        "effective_repair_iterations": profile.repair_iterations or 0,
        "execution_timeout_seconds": settings.EXECUTION_TIMEOUT_SECONDS,
        "max_input_tokens_per_task": settings.MAX_INPUT_TOKENS_PER_TASK,
        "max_output_tokens_per_call": settings.MAX_OUTPUT_TOKENS_PER_CALL,
        "max_total_tokens_per_task": settings.MAX_TOTAL_TOKENS_PER_TASK,
        "zero_cost_policy_enabled": settings.MEDHA_ZERO_COST_POLICY_ENABLED,
        "storage_mode": settings.MEDHA_STORAGE_MODE,
        "logging_level": settings.LOG_LEVEL,
        "providers": _provider_metadata(),
        "token_usage_available": True,
    }
