import asyncio
import contextvars
from contextlib import asynccontextmanager
from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, Iterator, Optional

from config.settings import (
    MAX_PARALLEL_LLM_REQUESTS,
)
from models.provider_call import (
    AccountingSnapshot,
    AccountingContext,
    ProviderCallRecord,
    ProviderCallStatus,
)
from utils.cost_policy import ExecutionBudget

MAX_RETAINED_PROVIDER_CALLS = 4096

_active_call_slot: contextvars.ContextVar[bool] = contextvars.ContextVar("_active_call_slot", default=False)
_active_operation: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_active_request_operation", default="general"
)
_active_tracker_overrides: contextvars.ContextVar[Optional[Dict[int, "TokenTracker"]]] = (
    contextvars.ContextVar("_active_tracker_overrides", default=None)
)
_active_accounting_scope: contextvars.ContextVar[Optional["AccountingScope"]] = (
    contextvars.ContextVar("_active_accounting_scope", default=None)
)
_active_call_attribution: contextvars.ContextVar[Optional[Dict[str, Any]]] = (
    contextvars.ContextVar("_active_call_attribution", default=None)
)


@dataclass
class AccountingScope:
    """One context-local usage/call-record boundary, optionally backed by an isolated tracker."""

    tracker: "TokenTracker"
    context: AccountingContext
    started_at: float = field(default_factory=perf_counter)
    records: Any = field(default_factory=lambda: deque(maxlen=MAX_RETAINED_PROVIDER_CALLS))
    dropped_provider_call_records: int = 0

    @property
    def provider_calls(self) -> list[ProviderCallRecord]:
        return list(self.records)

    def snapshot(self) -> AccountingSnapshot:
        return AccountingSnapshot(
            context=self.context,
            duration_seconds=round(perf_counter() - self.started_at, 6),
            provider_calls=self.provider_calls,
            dropped_provider_call_records=self.dropped_provider_call_records,
        )


class ProviderCallRecorder:
    """Mutable in-flight handle used only to fill a serializable ProviderCallRecord."""

    def __init__(self, record: ProviderCallRecord, started_at: float):
        self.record = record
        self.started_at = started_at
        self.enabled = True

    def set_response_metadata(self, response: Any) -> None:
        if not self.enabled:
            return
        response_model = getattr(response, "model", None)
        if isinstance(response_model, str) and response_model.strip():
            self.record.response_model = response_model.strip()
        response_revision = getattr(response, "model_version", None)
        if isinstance(response_revision, str) and response_revision.strip():
            self.record.model_version = response_revision.strip()
            self.record.model_version_source = "provider_response"
        usage = getattr(response, "usage_metadata", None) or getattr(response, "usage", None)
        if usage is None:
            return

        def token_value(*names: str) -> Optional[int]:
            for name in names:
                value = getattr(usage, name, None)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    return value
            return None

        input_tokens = token_value("prompt_token_count", "prompt_tokens", "input_tokens")
        output_tokens = token_value(
            "candidates_token_count",
            "completion_tokens",
            "output_tokens",
        )
        total_tokens = token_value("total_token_count", "total_tokens")
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        if any(value is not None for value in (input_tokens, output_tokens, total_tokens)):
            self.record.input_tokens = input_tokens
            self.record.output_tokens = output_tokens
            self.record.total_tokens = total_tokens
            self.record.token_usage_source = "provider_reported"

    def finish(self, status: ProviderCallStatus, error: Optional[BaseException] = None) -> None:
        if not self.enabled:
            return
        self.record.duration_seconds = round(perf_counter() - self.started_at, 6)
        self.record.status = status
        if error is not None:
            classified_error = error
            retry_classification = "NOT_APPLICABLE"
            if isinstance(error, Exception):
                try:
                    from utils.retry import (
                        classify_error,
                        extract_provider_error_code,
                        extract_status_code,
                    )

                    retryable, classified_error = classify_error(error)
                    retry_classification = "RETRYABLE" if retryable else "NON_RETRYABLE"
                    self.record.provider_error_code = extract_provider_error_code(error)
                    self.record.http_status_code = (
                        getattr(classified_error, "status_code", None)
                        or extract_status_code(error)
                    )
                except Exception:
                    classified_error = error
            error_name = type(classified_error).__name__
            self.record.error_category = error_name
            self.record.retry_classification = retry_classification
            status_code = self.record.http_status_code
            self.record.sanitized_error = (
                f"{error_name} (status {status_code})"
                if isinstance(status_code, int)
                else error_name
            )


class TokenTracker:
    """Thread-safe provider request counter, concurrency limiter, and call telemetry store."""

    def __init__(
        self,
        name: str = "global",
        max_parallel_requests: int = MAX_PARALLEL_LLM_REQUESTS,
        **_ignored_legacy_token_settings: Any,
    ):
        self.name = name
        if max_parallel_requests < 1:
            raise ValueError("max_parallel_requests must be at least 1.")
        self.max_parallel_requests = max_parallel_requests
        self._parallel_request_semaphore = asyncio.Semaphore(max_parallel_requests)
        self._request_count: int = 0
        self._failed_request_count: int = 0
        self._in_flight_requests: int = 0
        self._lock = asyncio.Lock()
        self._provider_call_records = deque(maxlen=MAX_RETAINED_PROVIDER_CALLS)
        self._dropped_provider_call_records = 0
        self._execution_budget = ExecutionBudget.from_settings()

    def _effective_tracker(self) -> "TokenTracker":
        overrides = _active_tracker_overrides.get() or {}
        return overrides.get(id(self), self)

    def get_execution_budget(self) -> ExecutionBudget:
        """Return this execution's fallback budget when no explicit run scope exists."""
        effective = self._effective_tracker()
        return effective._execution_budget

    @asynccontextmanager
    async def task_budget(self, **_ignored_legacy_token_settings: Any):
        """Legacy no-op; token task budgets are no longer calculated or enforced."""
        yield None

    @asynccontextmanager
    async def accounting_session(
        self,
        context: Optional[AccountingContext] = None,
        isolate_usage: bool = True,
    ):
        """Create a task-local call-record scope and optionally isolate all tracker counters."""
        parent = self._effective_tracker()
        child = (
            TokenTracker(
                name=f"{parent.name}:accounting_scope",
                max_parallel_requests=parent.max_parallel_requests,
            )
            if isolate_usage
            else parent
        )
        scope = AccountingScope(tracker=child, context=context or AccountingContext())
        overrides = dict(_active_tracker_overrides.get() or {})
        if isolate_usage:
            overrides[id(self)] = child
        override_token = _active_tracker_overrides.set(overrides)
        scope_token = _active_accounting_scope.set(scope)
        previous_attribution = dict(_active_call_attribution.get() or {})
        previous_attribution.update(scope.context.model_dump(exclude_none=True))
        attribution_token = _active_call_attribution.set(previous_attribution)
        try:
            yield scope
        finally:
            _active_call_attribution.reset(attribution_token)
            _active_accounting_scope.reset(scope_token)
            _active_tracker_overrides.reset(override_token)

    @contextmanager
    def call_context(self, **attribution: Any):
        """Temporarily attach execution/agent attribution to provider calls in this task."""
        merged = dict(_active_call_attribution.get() or {})
        merged.update({key: value for key, value in attribution.items() if value is not None})
        token = _active_call_attribution.set(merged)
        try:
            yield
        finally:
            _active_call_attribution.reset(token)

    @asynccontextmanager
    async def provider_call(
        self,
        *,
        attempt_number: int,
        retry_number: int = 0,
        max_retry_attempts: Optional[int] = None,
        is_fallback: bool = False,
        operator_model_version: Optional[str] = None,
        model_identifier_policy: str = "provider_may_resolve_mutable_alias",
        provider: str,
        model: Optional[str],
        model_version: Optional[str],
        temperature: Optional[float],
        timeout_seconds: Optional[float],
    ):
        """Record one provider transport attempt without allowing telemetry to affect its result."""
        effective = self._effective_tracker()
        if effective is not self:
            recorder = None
            try:
                async with effective.provider_call(
                    attempt_number=attempt_number,
                    retry_number=retry_number,
                    max_retry_attempts=max_retry_attempts,
                    is_fallback=is_fallback,
                    operator_model_version=operator_model_version,
                    model_identifier_policy=model_identifier_policy,
                    provider=provider,
                    model=model,
                    model_version=model_version,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                ) as recorder:
                    yield recorder
            finally:
                if recorder is not None:
                    try:
                        if len(self._provider_call_records) == MAX_RETAINED_PROVIDER_CALLS:
                            self._dropped_provider_call_records += 1
                        self._provider_call_records.append(recorder.record)
                    except Exception:
                        pass
            return

        attribution = dict(_active_call_attribution.get() or {})
        scope = _active_accounting_scope.get()
        try:
            record = ProviderCallRecord(
                attempt_number=attempt_number,
                retry_number=retry_number,
                max_retry_attempts=max_retry_attempts,
                is_fallback=is_fallback,
                operator_model_version=operator_model_version,
                model_identifier_policy=model_identifier_policy,
                model_version_source="unavailable",
                timeout_source=("explicit_request" if timeout_seconds is not None else "provider_sdk_default"),
                provider=provider,
                model=model,
                model_version=model_version,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                experiment_id=attribution.get("experiment_id"),
                task_block_id=attribution.get("task_block_id"),
                trial_id=attribution.get("trial_id"),
                treatment_id=attribution.get("treatment_id"),
                execution_id=attribution.get("execution_id"),
                stage=attribution.get("stage") or {
                    "specialist": "specialist_execution",
                }.get(_active_operation.get(), _active_operation.get()),
                agent_id=attribution.get("agent_id"),
                agent_role=attribution.get("agent_role"),
            )
            recorder = ProviderCallRecorder(record, perf_counter())
            if scope is not None:
                if len(scope.records) == MAX_RETAINED_PROVIDER_CALLS:
                    scope.dropped_provider_call_records += 1
                scope.records.append(record)
            else:
                if len(self._provider_call_records) == MAX_RETAINED_PROVIDER_CALLS:
                    self._dropped_provider_call_records += 1
                self._provider_call_records.append(record)
        except Exception:
            # Telemetry setup is best-effort; it must never prevent the provider request.
            recorder = None

        try:
            yield recorder
        except asyncio.CancelledError as error:
            self._finish_provider_recorder(recorder, ProviderCallStatus.CANCELLED, error)
            raise
        except BaseException as error:
            status = (
                ProviderCallStatus.TIMED_OUT
                if isinstance(error, (asyncio.TimeoutError, TimeoutError))
                else ProviderCallStatus.FAILED
            )
            self._finish_provider_recorder(recorder, status, error)
            raise
        else:
            self._finish_provider_recorder(recorder, ProviderCallStatus.SUCCEEDED)

    @staticmethod
    def _finish_provider_recorder(
        recorder: Optional[ProviderCallRecorder],
        status: ProviderCallStatus,
        error: Optional[BaseException] = None,
    ) -> None:
        if recorder is None:
            return
        try:
            recorder.finish(status, error)
        except Exception:
            # Telemetry failures must not alter provider outcomes or turn a successful call into failure.
            try:
                recorder.record.status = status
                recorder.record.duration_seconds = round(perf_counter() - recorder.started_at, 6)
                if error is not None:
                    recorder.record.error_category = type(error).__name__
                    recorder.record.sanitized_error = type(error).__name__
            except Exception:
                return

    def get_provider_call_records(
        self,
        execution_id: Optional[str] = None,
    ) -> list[ProviderCallRecord]:
        effective = self._effective_tracker()
        if effective is not self:
            return effective.get_provider_call_records(execution_id)
        scope = _active_accounting_scope.get()
        if scope is not None and scope.tracker is self:
            records = list(scope.records)
        else:
            records = list(self._provider_call_records)
        if execution_id is not None:
            records = [record for record in records if record.execution_id == execution_id]
        return records

    def mark_cancelled_provider_calls_timed_out(self, call_ids: set[str]) -> None:
        """Reclassify only cancelled attempts known to belong to an expired outer request deadline."""
        if not call_ids:
            return
        effective = self._effective_tracker()
        if effective is not self:
            effective.mark_cancelled_provider_calls_timed_out(call_ids)
            return
        scope = _active_accounting_scope.get()
        records = (
            list(scope.records)
            if scope is not None and scope.tracker is self
            else list(self._provider_call_records)
        )
        for record in records:
            if record.call_id not in call_ids or record.status != ProviderCallStatus.CANCELLED:
                continue
            record.status = ProviderCallStatus.TIMED_OUT
            record.error_category = "LLMTimeoutError"
            record.http_status_code = 408
            record.retry_classification = "RETRYABLE"
            record.sanitized_error = "LLMTimeoutError (status 408)"

    def get_provider_call_records_dropped(self) -> int:
        effective = self._effective_tracker()
        if effective is not self:
            return effective.get_provider_call_records_dropped()
        scope = _active_accounting_scope.get()
        if scope is not None and scope.tracker is self:
            return scope.dropped_provider_call_records
        return self._dropped_provider_call_records

    def get_active_accounting_snapshot(self) -> Optional[AccountingSnapshot]:
        effective = self._effective_tracker()
        scope = _active_accounting_scope.get()
        if scope is None or scope.tracker is not effective:
            return None
        try:
            return scope.snapshot()
        except Exception:
            return None

    @contextmanager
    def operation(self, category: str) -> Iterator[None]:
        token = _active_operation.set(category)
        try:
            yield
        finally:
            _active_operation.reset(token)

    @asynccontextmanager
    async def parallel_request_slot(self):
        """Share one in-flight request cap across all agents using this tracker."""
        effective = self._effective_tracker()
        if effective is not self:
            async with effective.parallel_request_slot():
                yield
            return
        async with self._parallel_request_semaphore:
            yield

    @asynccontextmanager
    async def track_call(
        self,
        max_calls: int = 0,
    ):
        """Atomically reserve a request slot and enforce only the request-count cap."""
        from utils.retry import LLMBudgetExceededError

        effective = self._effective_tracker()
        if effective is not self:
            async with effective.track_call(max_calls):
                yield
            return

        async with self._lock:
            total_allocated = self._in_flight_requests + self._request_count + self._failed_request_count
            if max_calls > 0 and total_allocated >= max_calls:
                raise LLMBudgetExceededError(
                    f"Central LLM call budget exceeded: {total_allocated}/{max_calls} requests executed or in-flight."
                )

            self._in_flight_requests += 1

        token = _active_call_slot.set(True)
        try:
            yield
        finally:
            async with self._lock:
                if _active_call_slot.get():
                    if self._in_flight_requests > 0:
                        self._in_flight_requests -= 1
                    _active_call_slot.set(False)
            _active_call_slot.reset(token)

    async def record_failure(self) -> None:
        """Record a failed API request, transitioning in-flight slot if active."""
        effective = self._effective_tracker()
        if effective is not self:
            await effective.record_failure()
            return
        async with self._lock:
            if _active_call_slot.get():
                if self._in_flight_requests > 0:
                    self._in_flight_requests -= 1
                _active_call_slot.set(False)
            self._failed_request_count += 1

    async def record_success(self) -> None:
        """Record a successful request without collecting token usage."""
        effective = self._effective_tracker()
        if effective is not self:
            await effective.record_success()
            return
        async with self._lock:
            if _active_call_slot.get():
                if self._in_flight_requests > 0:
                    self._in_flight_requests -= 1
                _active_call_slot.set(False)
            self._request_count += 1

    def record_success_sync(self) -> None:
        """Record a successful provider request from synchronous callers and test setup."""
        effective = self._effective_tracker()
        if effective is not self:
            effective.record_success_sync()
            return
        self._request_count += 1

    def record_failure_sync(self) -> None:
        """Record a failed API request synchronously."""
        effective = self._effective_tracker()
        if effective is not self:
            effective.record_failure_sync()
            return
        self._failed_request_count += 1

    async def get_summary(self) -> Dict[str, Any]:
        """Return the current token usage summary."""
        effective = self._effective_tracker()
        if effective is not self:
            return await effective.get_summary()
        async with self._lock:
            return self._build_dict()

    def get_summary_sync(self) -> Dict[str, Any]:
        """Return current summary synchronously."""
        effective = self._effective_tracker()
        if effective is not self:
            return effective.get_summary_sync()
        return self._build_dict()

    def _build_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "successful_requests": self._request_count,
            "failed_requests": self._failed_request_count,
            "in_flight_requests": self._in_flight_requests,
            "total_requests": self._request_count + self._failed_request_count,
        }

    async def reset(self) -> None:
        """Reset all tracked counters."""
        effective = self._effective_tracker()
        if effective is not self:
            await effective.reset()
            return
        async with self._lock:
            self._request_count = 0
            self._failed_request_count = 0
            self._in_flight_requests = 0

    def check_call_budget(self, max_calls: int) -> None:
        """Synchronous budget check (accounting for completed and in-flight requests)."""
        effective = self._effective_tracker()
        if effective is not self:
            effective.check_call_budget(max_calls)
            return
        if max_calls > 0:
            current_calls = self._in_flight_requests + self._request_count + self._failed_request_count
            if current_calls >= max_calls:
                from utils.retry import LLMBudgetExceededError

                raise LLMBudgetExceededError(
                    f"Central LLM call budget exceeded: {current_calls}/{max_calls} requests executed or in-flight."
                )
