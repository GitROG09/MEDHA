import asyncio
import json
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from api.schemas import ExecutionSubmission
from api.security import sanitize_payload
from config import settings
from models.execution_events import ExecutionEvent, ExecutionEventType
from models.execution_policy import get_execution_mode_profile
from utils.helpers import generate_id
from utils.token_tracker import TokenTracker


TERMINAL_STATUSES = {"SUCCESS", "PARTIAL_FAILURE", "FAILED", "CANCELLED"}
MAX_RETAINED_EXECUTIONS = 60
MAX_ACTIVE_EXECUTIONS = 4
MAX_EVENTS_PER_EXECUTION = 250
RESULT_TTL_SECONDS = 1800
MAX_MESSAGE_CONTENT_CHARS = 5000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ManagedExecution:
    execution_id: str
    submission: ExecutionSubmission
    status: str = "QUEUED"
    created_at: str = field(default_factory=utc_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    events: Deque[Dict[str, Any]] = field(default_factory=deque)
    next_sequence: int = 1
    task_handle: Optional[asyncio.Task] = field(default=None, repr=False)
    changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


class ExecutionCapacityError(RuntimeError):
    pass


class ExecutionNotFoundError(LookupError):
    pass


class WebExecutionManager:
    """Bounded in-process web job registry that delegates work to MedhaOrchestrator."""

    def __init__(
        self,
        orchestrator_factory: Optional[Callable[[ExecutionSubmission], Any]] = None,
        max_records: int = MAX_RETAINED_EXECUTIONS,
        max_active: int = MAX_ACTIVE_EXECUTIONS,
        event_limit: int = MAX_EVENTS_PER_EXECUTION,
        result_ttl_seconds: int = RESULT_TTL_SECONDS,
    ) -> None:
        if min(max_records, max_active, event_limit, result_ttl_seconds) < 1:
            raise ValueError("Execution manager limits must be positive.")
        self.orchestrator_factory = orchestrator_factory
        self.max_records = max_records
        self.max_active = max_active
        self.event_limit = event_limit
        self.result_ttl_seconds = result_ttl_seconds
        self._jobs: OrderedDict[str, ManagedExecution] = OrderedDict()
        self._lock = asyncio.Lock()
        self._event_lock = threading.RLock()

    async def submit(self, submission: ExecutionSubmission) -> Dict[str, Any]:
        provider = submission.provider or settings.LLM_PROVIDER
        execution_mode = submission.execution_mode or settings.MEDHA_EXECUTION_MODE
        specialist_limit = settings.MAX_CONCURRENT_AGENTS
        if provider == "groq_gemini":
            mode_limit = get_execution_mode_profile(execution_mode).max_specialists
            if mode_limit is not None:
                specialist_limit = min(specialist_limit, mode_limit)
        if (
            submission.max_specialists is not None
            and submission.max_specialists > specialist_limit
        ):
            raise ValueError(
                "The requested specialist count exceeds the selected mode or backend limit."
            )
        if self.orchestrator_factory is None:
            if provider == "groq_gemini":
                configured = all((
                    settings.GROQ_API_KEY,
                    settings.GROQ_MODEL,
                    settings.GEMINI_API_KEY,
                    settings.GEMINI_MODEL,
                ))
            else:
                configured = (
                    settings.GROQ_API_KEY and settings.GROQ_MODEL
                    if provider == "groq"
                    else settings.GEMINI_API_KEY and settings.GEMINI_MODEL
                )
            if not configured:
                raise ValueError(f"The selected provider ({provider}) is not configured.")
        async with self._lock:
            self._prune_locked()
            active = sum(job.status in {"QUEUED", "RUNNING"} for job in self._jobs.values())
            if active >= self.max_active:
                raise ExecutionCapacityError("MEDHA execution capacity is currently full.")

            execution_id = generate_id("exec")
            job = ManagedExecution(execution_id=execution_id, submission=submission)
            self._jobs[execution_id] = job
            self._append_event(
                job,
                {
                    "event_type": "execution_queued",
                    "execution_id": execution_id,
                    "timestamp": job.created_at,
                    "details": {"status": "QUEUED"},
                },
            )
            job.task_handle = asyncio.create_task(
                self._run(job),
                name=f"medha-web-{execution_id}",
            )
            self._prune_locked()
            return self._summary(job)

    async def _run(self, job: ManagedExecution) -> None:
        async with self._lock:
            if job.status != "QUEUED":
                return
            job.status = "RUNNING"
            job.started_at = utc_now()
            job.changed.set()

        provider = job.submission.provider or settings.LLM_PROVIDER
        execution_mode = job.submission.execution_mode or settings.MEDHA_EXECUTION_MODE
        try:
            from core.orchestrator import MedhaOrchestrator

            if self.orchestrator_factory is None:
                from core.llm_client import create_llm_client, create_stage_clients

                if provider == "groq_gemini":
                    stage_clients = create_stage_clients(
                        provider,
                        token_tracker=TokenTracker(name=f"web_{job.execution_id}"),
                    )
                    client_kwargs = {
                        "llm_client": stage_clients.specialist_client,
                        "planner_client": stage_clients.planner_client,
                        "specialist_client": stage_clients.specialist_client,
                        "synthesizer_client": stage_clients.synthesizer_client,
                    }
                else:
                    client_kwargs = {"llm_client": create_llm_client(provider=provider)}
                orchestrator = MedhaOrchestrator(
                    **client_kwargs,
                    max_concurrency=(
                        job.submission.max_specialists or settings.MAX_CONCURRENT_AGENTS
                    ),
                    max_repair_iterations=settings.MAX_REPAIR_ITERATIONS,
                    timeout_seconds=settings.EXECUTION_TIMEOUT_SECONDS,
                    storage_mode=settings.MEDHA_STORAGE_MODE,
                    execution_mode=execution_mode if provider == "groq_gemini" else None,
                )
            else:
                orchestrator = self.orchestrator_factory(job.submission)

            run = (
                orchestrator._run_legacy_orchestrated_task
                if provider == "groq_gemini"
                else orchestrator.run_task
            )
            result = await run(
                user_input=job.submission.task,
                source_urls=job.submission.source_urls,
                storage_mode=settings.MEDHA_STORAGE_MODE,
                execution_id=job.execution_id,
                event_callback=lambda event: self._append_event(job, event),
            )
            result_data = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
            if provider == "groq_gemini":
                provider_calls = result_data.get("provider_call_records") or []
                result_data.update({
                    "provider": provider,
                    "model": f"{settings.GROQ_MODEL} + {settings.GEMINI_MODEL}",
                    "request_count": len(provider_calls),
                    "retry_count": sum(
                        1 for call in provider_calls if (call.get("retry_number") or 0) > 0
                    ),
                })
            result_data = sanitize_payload(result_data)
            self._bound_message_history(result_data)
            job.result = result_data
            job.status = str(result_data.get("status", "FAILED")).upper()
            if job.status not in TERMINAL_STATUSES:
                job.status = "FAILED"
                job.error = "Execution returned an unsupported terminal status."
            if job.status == "FAILED":
                job.error = "MEDHA did not complete this execution successfully."
        except asyncio.CancelledError:
            job.status = "CANCELLED"
            job.error = "Execution was cancelled."
            self._append_terminal_event_once(
                job,
                "execution_cancelled",
                {"status": job.status},
            )
            raise
        except Exception as error:
            job.status = "FAILED"
            job.error = f"Execution failed ({type(error).__name__})."
            self._append_terminal_event_once(
                job,
                "execution_failed",
                {"status": job.status, "error": job.error},
            )
        finally:
            job.finished_at = utc_now()
            job.task_handle = None
            job.changed.set()
            async with self._lock:
                self._prune_locked()

    @staticmethod
    def _bound_message_history(result: Dict[str, Any]) -> None:
        messages = result.get("message_history")
        if not isinstance(messages, list):
            return
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str) and len(content) > MAX_MESSAGE_CONTENT_CHARS:
                message["content"] = content[:MAX_MESSAGE_CONTENT_CHARS] + "...[truncated]"

    def _append_event(self, job: ManagedExecution, payload: Dict[str, Any]) -> None:
        try:
            raw_type = payload.get("event_type")
            event_type = ExecutionEventType(raw_type)
            message = payload.get("message")
            details = payload.get("details") or ({"message": message} if message else {})
            if message and isinstance(details, dict):
                details = {**details, "message": message}
            if isinstance(details, dict) and isinstance(details.get("message"), dict):
                content = details["message"].get("content")
                if isinstance(content, str) and len(content) > MAX_MESSAGE_CONTENT_CHARS:
                    details["message"] = {
                        **details["message"],
                        "content": content[:MAX_MESSAGE_CONTENT_CHARS] + "...[truncated]",
                    }
            message_data = message if isinstance(message, dict) else {}
            with self._event_lock:
                event = ExecutionEvent(
                    execution_id=job.execution_id,
                    sequence=job.next_sequence,
                    event_type=event_type,
                    timestamp=payload.get("timestamp") or utc_now(),
                    entity_id=payload.get("entity_id") or payload.get("subtask_id") or message_data.get("message_id"),
                    agent_id=payload.get("agent_id") or message_data.get("sender_id"),
                    subtask_id=payload.get("subtask_id") or message_data.get("subtask_id"),
                    details=sanitize_payload(details),
                ).model_dump(mode="json")
                job.next_sequence += 1
                job.events.append(event)
                while len(job.events) > self.event_limit:
                    job.events.popleft()
                job.changed.set()
        except Exception:
            # Telemetry cannot change an execution outcome.
            return

    def _append_terminal_event_once(
        self,
        job: ManagedExecution,
        event_type: str,
        details: Dict[str, Any],
    ) -> None:
        with self._event_lock:
            if any(event["event_type"] == event_type for event in job.events):
                return
            self._append_event(
                job,
                {
                    "event_type": event_type,
                    "execution_id": job.execution_id,
                    "details": details,
                },
            )

    async def get(self, execution_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            job = self._jobs.get(execution_id)
            if job is None:
                return None
            return self._details(job)

    async def get_status(self, execution_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            job = self._jobs.get(execution_id)
            if job is None:
                return None
            return self._summary(job)

    async def list_executions(
        self,
        limit: int = 50,
        offset: int = 0,
        query: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        async with self._lock:
            self._prune_locked()
            items = [self._summary(job) for job in reversed(self._jobs.values())]
        if query:
            query = query.casefold()
            items = [item for item in items if query in item["task"].casefold() or query in item["execution_id"].casefold()]
        if status:
            items = [item for item in items if item["status"].upper() == status.upper()]
        return {"items": items[offset:offset + limit], "total": len(items)}

    async def get_events(self, execution_id: str, after_sequence: int = 0) -> Optional[List[Dict[str, Any]]]:
        async with self._lock:
            job = self._jobs.get(execution_id)
            if job is None:
                return None
            with self._event_lock:
                return [event for event in job.events if event["sequence"] > after_sequence]

    async def wait_for_change(
        self,
        execution_id: str,
        after_sequence: int = 0,
        timeout: float = 15.0,
    ) -> bool:
        async with self._lock:
            job = self._jobs.get(execution_id)
            if job is None:
                raise ExecutionNotFoundError(execution_id)
            with self._event_lock:
                if any(event["sequence"] > after_sequence for event in job.events):
                    return True
                if job.status in TERMINAL_STATUSES:
                    return False
                job.changed.clear()
            changed = job.changed
        try:
            await asyncio.wait_for(changed.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def cancel(self, execution_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            job = self._jobs.get(execution_id)
            if job is None:
                return None
            if job.status not in {"QUEUED", "RUNNING"} or job.task_handle is None:
                return self._summary(job)
            task = job.task_handle
            if job.status == "QUEUED":
                job.status = "CANCELLED"
                job.error = "Execution was cancelled before it started."
                job.finished_at = utc_now()
                job.task_handle = None
                self._append_event(
                    job,
                    {
                        "event_type": "execution_cancelled",
                        "execution_id": job.execution_id,
                        "details": {"status": job.status},
                    },
                )
                task.cancel()
                job.changed.set()
                return self._summary(job)
        task.cancel()
        return self._summary(job)

    async def shutdown(self) -> None:
        async with self._lock:
            tasks = [
                job.task_handle for job in self._jobs.values()
                if job.task_handle is not None and not job.task_handle.done()
            ]
            for task in tasks:
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _prune_locked(self) -> None:
        now = datetime.now(timezone.utc)
        for execution_id, job in list(self._jobs.items()):
            if job.status not in TERMINAL_STATUSES or not job.finished_at:
                continue
            try:
                age = (now - datetime.fromisoformat(job.finished_at)).total_seconds()
            except ValueError:
                age = self.result_ttl_seconds
            if age >= self.result_ttl_seconds:
                self._jobs.pop(execution_id, None)

        while len(self._jobs) > self.max_records:
            removable = next(
                (key for key, job in self._jobs.items() if job.status in TERMINAL_STATUSES),
                None,
            )
            if removable is None:
                break
            self._jobs.pop(removable, None)

    @staticmethod
    def _summary(job: ManagedExecution) -> Dict[str, Any]:
        result = job.result or {}
        report = result.get("verification_report") or {}
        single_pass = result.get("execution_mode") == "single_pass"
        unavailable_fields = []
        if result.get("token_usage") is None:
            unavailable_fields.append("token_usage")
        if single_pass or report.get("support_rate") is None:
            unavailable_fields.append("claim_support_rate")
        if single_pass or result.get("task_results") is None:
            unavailable_fields.append("specialist_count")
        return sanitize_payload({
            "execution_id": job.execution_id,
            "task": job.submission.task,
            "status": job.status,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "duration_seconds": result.get("duration_seconds"),
            "specialist_count": None if single_pass else len(result.get("task_results") or []),
            "provider": result.get("provider"),
            "model": result.get("model"),
            "execution_mode": result.get("execution_mode"),
            "request_count": result.get("request_count"),
            "retry_count": result.get("retry_count"),
            "claim_support_rate": None if single_pass else report.get("support_rate"),
            "token_usage": result.get("token_usage"),
            "token_usage_source": result.get("token_usage_source", "unavailable"),
            "source": "live",
            "execution_kind": "single_pass" if single_pass else "multi_agent",
            "unavailable_fields": unavailable_fields,
        })

    def _details(self, job: ManagedExecution) -> Dict[str, Any]:
        result = job.result or {}
        with self._event_lock:
            events = list(job.events)
        return sanitize_payload({
            **self._summary(job),
            **result,
            "error": job.error or result.get("error"),
            "events": events,
            "event_stream": {"truncated": job.next_sequence > len(events) + 1},
        })
