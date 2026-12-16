import asyncio
import contextvars
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any, AsyncGenerator, Callable, Coroutine, Optional, ParamSpec, TypeVar

from config import settings
from models.execution_policy import ExecutionResourceBudget
from utils.retry import LLMBudgetExceededError, LLMCostPolicyError

P = ParamSpec("P")
R = TypeVar("R")

MAX_EVALUATION_REQUESTS = 16
MAX_EVALUATION_TOTAL_TOKENS = 12_000

_active_execution_budget: contextvars.ContextVar[Optional["ExecutionBudget"]] = (
    contextvars.ContextVar("_active_execution_budget", default=None)
)
_active_evaluation_budget: contextvars.ContextVar[Optional["ExecutionBudget"]] = (
    contextvars.ContextVar("_active_evaluation_budget", default=None)
)
_active_token_limit: contextvars.ContextVar[Optional["_TokenLimit"]] = (
    contextvars.ContextVar("_active_token_limit", default=None)
)


@dataclass(frozen=True)
class ProviderReadiness:
    provider: str
    ready: bool
    status: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "ready": self.ready,
            "readiness_status": self.status,
            "readiness_message": self.message,
        }


def provider_readiness(
    provider: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ProviderReadiness:
    """Return safe readiness metadata for an explicitly allowlisted free-tier model."""
    normalized = provider.strip().lower()
    if normalized not in {"groq", "gemini"}:
        return ProviderReadiness(normalized, False, "unsupported_provider", "Provider is not supported.")
    if not settings.MEDHA_ZERO_COST_POLICY_ENABLED:
        return ProviderReadiness(
            normalized,
            False,
            "zero_cost_policy_disabled",
            "The zero-cost policy is disabled; provider requests are blocked.",
        )

    if normalized == "groq":
        configured_key = api_key if api_key is not None else settings.GROQ_API_KEY
        configured_model = model if model is not None else settings.GROQ_MODEL
        permission = settings.MEDHA_GROQ_FREE_TIER_CONFIRMED
        permitted_models = settings.MEDHA_GROQ_FREE_MODELS
    else:
        configured_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        configured_model = model if model is not None else settings.GEMINI_MODEL
        permission = settings.MEDHA_GEMINI_FREE_TIER_CONFIRMED
        permitted_models = settings.MEDHA_GEMINI_FREE_MODELS

    if not configured_key or not configured_model:
        return ProviderReadiness(
            normalized,
            False,
            "provider_not_configured",
            f"{normalized} credentials or model are not configured.",
        )
    if not permission:
        return ProviderReadiness(
            normalized,
            False,
            "free_tier_access_not_confirmed",
            f"{normalized} free-tier access has not been explicitly confirmed.",
        )
    if configured_model not in permitted_models:
        return ProviderReadiness(
            normalized,
            False,
            "model_pricing_unknown",
            f"{normalized} model is not explicitly allowlisted as free-tier.",
        )
    return ProviderReadiness(
        normalized,
        True,
        "ready",
        "Provider configuration is explicitly permitted; account billing status is not independently verified.",
    )


def require_provider_readiness(
    provider: str,
    model: Optional[str],
    api_key: Optional[str],
) -> None:
    readiness = provider_readiness(provider, model=model, api_key=api_key)
    if not readiness.ready:
        raise LLMCostPolicyError(readiness.message, readiness.status)


@dataclass
class _ProviderUsage:
    requests: int = 0
    input_tokens: int = 0
    total_tokens: int = 0


@dataclass
class _TokenLimit:
    budget: "ExecutionBudget"
    maximum: int
    used: int = 0


class BudgetReservation:
    def __init__(
        self,
        budget: "ExecutionBudget",
        provider: str,
        input_tokens: int,
        output_tokens: int,
        token_limit: Optional[_TokenLimit] = None,
    ) -> None:
        self._budget = budget
        self._provider = provider
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._token_limit = token_limit
        self._committed = False
        self._reconciled = False

    def commit(self) -> None:
        self._committed = True

    async def reconcile(
        self,
        actual_input_tokens: int,
        actual_output_tokens: int,
        actual_total_tokens: Optional[int] = None,
    ) -> None:
        if not self._committed:
            raise RuntimeError("Only committed provider requests can be reconciled.")
        if self._reconciled:
            raise RuntimeError("Provider request usage has already been reconciled.")
        if min(actual_input_tokens, actual_output_tokens) < 0:
            raise ValueError("Provider-reported token usage cannot be negative.")
        await self._budget._reconcile(
            self._provider,
            self._input_tokens,
            self._output_tokens,
            actual_input_tokens,
            actual_output_tokens,
            actual_total_tokens,
            self._token_limit,
        )
        self._reconciled = True

    async def release_if_uncommitted(self) -> None:
        if self._committed:
            return
        await self._budget._release(
            self._provider,
            self._input_tokens,
            self._output_tokens,
            self._token_limit,
        )


class ExecutionBudget:
    """Atomic shared request and token reservations for one MEDHA execution."""

    def __init__(
        self,
        max_requests: int,
        max_input_tokens: int,
        max_output_tokens_per_call: int,
        max_total_tokens: int,
        *,
        require_reported_usage: bool = False,
    ) -> None:
        if min(
            max_requests,
            max_input_tokens,
            max_output_tokens_per_call,
            max_total_tokens,
        ) < 1:
            raise ValueError("Execution cost limits must be positive.")
        self.max_requests = max_requests
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens_per_call = max_output_tokens_per_call
        self.max_total_tokens = max_total_tokens
        self.require_reported_usage = require_reported_usage
        self._lock = asyncio.Lock()
        self._usage = _ProviderUsage()
        self._providers: dict[str, _ProviderUsage] = {}
        self._stopped_reason: Optional[str] = None

    @classmethod
    def for_evaluation(
        cls,
        max_requests: int = MAX_EVALUATION_REQUESTS,
        max_total_tokens: int = MAX_EVALUATION_TOTAL_TOKENS,
    ) -> "ExecutionBudget":
        if min(max_requests, max_total_tokens) < 1:
            raise ValueError("Evaluation cost limits must be positive.")
        request_limit = min(
            max_requests,
            MAX_EVALUATION_REQUESTS,
            settings.MAX_LLM_CALLS_PER_TASK,
        )
        total_token_limit = min(
            max_total_tokens,
            MAX_EVALUATION_TOTAL_TOKENS,
            settings.MAX_TOTAL_TOKENS_PER_TASK,
        )
        return cls(
            max_requests=request_limit,
            max_input_tokens=min(total_token_limit, settings.MAX_INPUT_TOKENS_PER_TASK),
            max_output_tokens_per_call=min(
                total_token_limit,
                settings.MAX_OUTPUT_TOKENS_PER_CALL,
                settings.MAX_TOTAL_TOKENS_PER_TASK,
            ),
            max_total_tokens=total_token_limit,
            require_reported_usage=True,
        )

    @classmethod
    def from_settings(
        cls,
        resource_limits: Optional[ExecutionResourceBudget] = None,
    ) -> "ExecutionBudget":
        return cls(
            max_requests=min(
                settings.MAX_LLM_CALLS_PER_TASK,
                resource_limits.max_requests if resource_limits else settings.MAX_LLM_CALLS_PER_TASK,
            ),
            max_input_tokens=min(
                settings.MAX_INPUT_TOKENS_PER_TASK,
                resource_limits.max_input_tokens if resource_limits else settings.MAX_INPUT_TOKENS_PER_TASK,
            ),
            max_output_tokens_per_call=min(
                settings.MAX_OUTPUT_TOKENS_PER_CALL,
                resource_limits.max_output_tokens_per_call
                if resource_limits
                else settings.MAX_OUTPUT_TOKENS_PER_CALL,
            ),
            max_total_tokens=min(
                settings.MAX_TOTAL_TOKENS_PER_TASK,
                resource_limits.max_total_tokens if resource_limits else settings.MAX_TOTAL_TOKENS_PER_TASK,
            ),
        )

    async def reserve(
        self,
        provider: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
    ) -> BudgetReservation:
        if (
            input_tokens is None
            or output_tokens is None
            or input_tokens < 0
            or output_tokens < 0
        ):
            raise LLMCostPolicyError(
                "The request token budget could not be estimated safely.",
                "token_estimate_unavailable",
            )
        normalized = provider.strip().lower()
        async with self._lock:
            if self._stopped_reason is not None:
                raise LLMCostPolicyError(
                    self._stopped_reason,
                    "execution_stopped_safely",
                )
            provider_usage = self._providers.setdefault(normalized, _ProviderUsage())
            total_tokens = input_tokens + output_tokens
            token_limit = _active_token_limit.get()
            if token_limit is not None and token_limit.budget is not self:
                token_limit = None
            if token_limit is not None and token_limit.used + total_tokens > token_limit.maximum:
                raise LLMBudgetExceededError("The deliberation token limit is exhausted.")
            if output_tokens > self.max_output_tokens_per_call:
                raise LLMBudgetExceededError(
                    "Local per-call output-token limit exceeded "
                    f"({output_tokens}/{self.max_output_tokens_per_call})."
                )
            if self._usage.requests >= self.max_requests:
                raise LLMBudgetExceededError(
                    f"Local execution request budget exhausted ({self._usage.requests}/{self.max_requests})."
                )
            if provider_usage.requests >= self.max_requests:
                raise LLMBudgetExceededError(
                    f"Local {normalized} request budget exhausted ({provider_usage.requests}/{self.max_requests})."
                )
            if (
                self._usage.input_tokens + input_tokens > self.max_input_tokens
                or provider_usage.input_tokens + input_tokens > self.max_input_tokens
            ):
                raise LLMBudgetExceededError(
                    "Local execution input-token budget exhausted "
                    f"({self._usage.input_tokens + input_tokens}/{self.max_input_tokens})."
                )
            if (
                self._usage.total_tokens + total_tokens > self.max_total_tokens
                or provider_usage.total_tokens + total_tokens > self.max_total_tokens
            ):
                raise LLMBudgetExceededError(
                    "Local execution total-token budget exhausted "
                    f"({self._usage.total_tokens + total_tokens}/{self.max_total_tokens})."
                )
            self._usage.requests += 1
            self._usage.input_tokens += input_tokens
            self._usage.total_tokens += total_tokens
            provider_usage.requests += 1
            provider_usage.input_tokens += input_tokens
            provider_usage.total_tokens += total_tokens
            if token_limit is not None:
                token_limit.used += total_tokens
        return BudgetReservation(self, normalized, input_tokens, output_tokens, token_limit)

    async def _release(
        self, provider: str, input_tokens: int, output_tokens: int,
        token_limit: Optional[_TokenLimit] = None,
    ) -> None:
        async with self._lock:
            provider_usage = self._providers[provider]
            self._usage.requests -= 1
            self._usage.input_tokens -= input_tokens
            self._usage.total_tokens -= input_tokens + output_tokens
            provider_usage.requests -= 1
            provider_usage.input_tokens -= input_tokens
            provider_usage.total_tokens -= input_tokens + output_tokens
            if token_limit is not None:
                token_limit.used -= input_tokens + output_tokens

    async def _reconcile(
        self,
        provider: str,
        reserved_input_tokens: int,
        reserved_output_tokens: int,
        actual_input_tokens: int,
        actual_output_tokens: int,
        actual_total_tokens: Optional[int],
        token_limit: Optional[_TokenLimit],
    ) -> None:
        reserved_total = reserved_input_tokens + reserved_output_tokens
        actual_total = (
            actual_input_tokens + actual_output_tokens
            if actual_total_tokens is None
            else actual_total_tokens
        )
        if actual_total < 0:
            raise ValueError("Provider-reported total token usage cannot be negative.")
        input_delta = actual_input_tokens - reserved_input_tokens
        total_delta = actual_total - reserved_total
        async with self._lock:
            provider_usage = self._providers[provider]
            self._usage.input_tokens += input_delta
            self._usage.total_tokens += total_delta
            provider_usage.input_tokens += input_delta
            provider_usage.total_tokens += total_delta
            if token_limit is not None:
                token_limit.used += total_delta
            if (
                actual_output_tokens > self.max_output_tokens_per_call
                or self._usage.input_tokens > self.max_input_tokens
                or provider_usage.input_tokens > self.max_input_tokens
                or self._usage.total_tokens > self.max_total_tokens
                or provider_usage.total_tokens > self.max_total_tokens
                or (token_limit is not None and token_limit.used > token_limit.maximum)
            ):
                self._stopped_reason = (
                    "Provider-reported token usage exceeded the reserved execution budget; "
                    "execution stopped safely."
                )

    async def remaining(self) -> tuple[int, int]:
        """Snapshot available requests and total tokens, including reservations."""
        async with self._lock:
            if self._stopped_reason or self._usage.input_tokens >= self.max_input_tokens:
                return 0, 0
            return (
                max(0, self.max_requests - self._usage.requests),
                max(0, self.max_total_tokens - self._usage.total_tokens),
            )

    async def usage_snapshot(self) -> dict[str, Any]:
        async with self._lock:
            return {
                "requests": self._usage.requests,
                "input_tokens": self._usage.input_tokens,
                "total_tokens": self._usage.total_tokens,
                "requests_remaining": max(0, self.max_requests - self._usage.requests),
                "tokens_remaining": max(0, self.max_total_tokens - self._usage.total_tokens),
                "stopped_reason": self._stopped_reason,
            }

    @asynccontextmanager
    async def token_limit(self, maximum: int) -> AsyncGenerator[None, None]:
        if maximum < 0:
            raise ValueError("Token limit must be non-negative.")
        if _active_token_limit.get() is not None:
            raise RuntimeError("Nested execution token limits are not supported.")
        token = _active_token_limit.set(_TokenLimit(self, maximum))
        try:
            yield
        finally:
            _active_token_limit.reset(token)

    async def stop_for_provider_failure(self, message: str) -> None:
        async with self._lock:
            self._stopped_reason = message

    def stop_for_provider_failure_nowait(self, message: str) -> None:
        self._stopped_reason = message


@asynccontextmanager
async def execution_budget_scope(
    resource_limits: Optional[ExecutionResourceBudget] = None,
) -> AsyncGenerator[ExecutionBudget, None]:
    budget = ExecutionBudget.from_settings(resource_limits)
    token = _active_execution_budget.set(budget)
    try:
        yield budget
    finally:
        _active_execution_budget.reset(token)


@asynccontextmanager
async def evaluation_budget_scope(
    budget: ExecutionBudget,
) -> AsyncGenerator[ExecutionBudget, None]:
    if not budget.require_reported_usage:
        raise ValueError(
            "Evaluation scopes require a budget created with ExecutionBudget.for_evaluation()."
        )
    existing = _active_evaluation_budget.get()
    if existing is not None and existing is not budget:
        raise RuntimeError("A different evaluation budget is already active.")
    execution_token = _active_execution_budget.set(budget)
    evaluation_token = _active_evaluation_budget.set(budget)
    try:
        yield budget
    finally:
        _active_evaluation_budget.reset(evaluation_token)
        _active_execution_budget.reset(execution_token)


def active_execution_budget() -> Optional[ExecutionBudget]:
    return _active_execution_budget.get()


def active_evaluation_budget() -> Optional[ExecutionBudget]:
    return _active_evaluation_budget.get()


def budgeted_execution(
    function: Callable[P, Coroutine[Any, Any, R]], *, reuse_existing: bool = False,
) -> Callable[P, Coroutine[Any, Any, R]]:
    @wraps(function)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        if active_evaluation_budget() is not None:
            return await function(*args, **kwargs)
        if reuse_existing and active_execution_budget() is not None:
            return await function(*args, **kwargs)
        instance = args[0] if args else None
        profile = getattr(instance, "execution_mode_profile", None)
        resource_limits = getattr(profile, "resource_budget", None)
        async with execution_budget_scope(resource_limits=resource_limits):
            return await function(*args, **kwargs)

    return wrapped


def conservative_token_estimate(text: str) -> int:
    """Use MEDHA's existing UTF-8-byte estimate without assuming a provider tokenizer."""
    byte_count = len(text.encode("utf-8"))
    return (byte_count + 3) // 4
