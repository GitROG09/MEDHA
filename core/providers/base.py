import asyncio
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Optional, Type, TypeVar
from pydantic import BaseModel

from config.settings import MAX_LLM_CALLS_PER_TASK, MAX_RETRIES, MODEL_VERSION
from utils.token_tracker import TokenTracker
from utils.cost_policy import (
    active_evaluation_budget,
    active_execution_budget,
    conservative_token_estimate,
    require_provider_readiness,
)
from models.provider_call import ProviderCallStatus

T = TypeVar("T", bound=BaseModel)


class BaseLLMClient(ABC):
    """Abstract base class for all MEDHA LLM provider implementations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        token_tracker: Optional[TokenTracker] = None,
    ):
        self.api_key = api_key
        self.default_model = default_model
        self.token_tracker = token_tracker or TokenTracker(name="llm_client")

    @abstractmethod
    async def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: int = MAX_RETRIES,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate unstructured text from the LLM provider."""
        pass

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: int = MAX_RETRIES,
        max_tokens: Optional[int] = None,
    ) -> T:
        """Generate structured data adhering to a Pydantic schema."""
        pass

    def get_token_tracker(self) -> TokenTracker:
        """Return the token consumption tracker associated with this client."""
        return self.token_tracker

    def provider_call(
        self,
        *,
        attempt_number: int,
        retry_number: int = 0,
        max_retry_attempts: Optional[int] = None,
        is_fallback: bool = False,
        model: Optional[str],
        temperature: Optional[float],
        timeout_seconds: Optional[float],
    ):
        """Create common telemetry around one actual provider transport attempt."""
        operator_model_version = MODEL_VERSION.strip() if MODEL_VERSION and MODEL_VERSION.strip() else None
        if operator_model_version and operator_model_version.casefold() == "unknown":
            operator_model_version = None
        provider_name = getattr(
            self,
            "provider_name",
            self.__class__.__name__.removesuffix("Client").lower(),
        )
        return self.token_tracker.provider_call(
            attempt_number=attempt_number,
            retry_number=retry_number,
            max_retry_attempts=max_retry_attempts,
            is_fallback=is_fallback,
            operator_model_version=operator_model_version,
            model_identifier_policy="provider_may_resolve_mutable_alias",
            provider=provider_name,
            model=model,
            model_version=None,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    async def execute_provider_request(
        self,
        request: Callable[[], Awaitable[Any]],
        *,
        attempt_number: int,
        retry_number: int = 0,
        max_retry_attempts: Optional[int] = None,
        is_fallback: bool = False,
        model: Optional[str],
        temperature: Optional[float],
        timeout_seconds: Optional[float],
        attempt_recorders: Optional[list[Any]] = None,
        estimated_input_tokens: Optional[int] = None,
        reserved_output_tokens: Optional[int] = None,
    ) -> tuple[Any, Any]:
        """Guard, reserve, and account for exactly one external provider request."""
        request_started = False
        response_received = False
        call_recorder = None
        reservation = None
        provider_name = getattr(
            self,
            "provider_name",
            self.__class__.__name__.removesuffix("Client").lower(),
        )
        budget = active_execution_budget() or self.token_tracker.get_execution_budget()
        try:
            async with self.token_tracker.parallel_request_slot():
                require_provider_readiness(provider_name, model, self.api_key)
                reservation = await budget.reserve(
                    provider_name,
                    estimated_input_tokens,
                    reserved_output_tokens,
                )
                async with self.token_tracker.track_call(MAX_LLM_CALLS_PER_TASK):
                    async with self.provider_call(
                        attempt_number=attempt_number,
                        retry_number=retry_number,
                        max_retry_attempts=max_retry_attempts,
                        is_fallback=is_fallback,
                        model=model,
                        temperature=temperature,
                        timeout_seconds=timeout_seconds,
                    ) as call_recorder:
                        request_started = True
                        if attempt_recorders is not None and call_recorder is not None:
                            try:
                                attempt_recorders.append(call_recorder)
                            except Exception:
                                pass
                        reservation.commit()
                        response = await request()
                        response_received = True
                        if call_recorder is not None:
                            call_recorder.set_response_metadata(response)
                        if (
                            reservation is not None
                            and active_evaluation_budget() is budget
                        ):
                            input_tokens = (
                                call_recorder.record.input_tokens
                                if call_recorder is not None
                                else None
                            )
                            output_tokens = (
                                call_recorder.record.output_tokens
                                if call_recorder is not None
                                else None
                            )
                            total_tokens = (
                                call_recorder.record.total_tokens
                                if call_recorder is not None
                                else None
                            )
                            if input_tokens is not None and output_tokens is not None:
                                await reservation.reconcile(
                                    input_tokens,
                                    output_tokens,
                                    total_tokens,
                                )
                            elif budget.require_reported_usage:
                                await budget.stop_for_provider_failure(
                                    "Provider token usage was not reported; evaluation stopped safely "
                                    "because the hard token budget could not be verified."
                                )
                    await self.token_tracker.record_success()
            return response, call_recorder
        except asyncio.CancelledError:
            if request_started and not response_received:
                await self.token_tracker.record_failure()
            raise
        except Exception as error:
            if request_started and not response_received:
                await self.token_tracker.record_failure()
            from utils.retry import (
                LLMQuotaExhaustedError,
                LLMQuotaStateUnknownError,
                classify_error,
            )

            _, classified = classify_error(error)
            if isinstance(classified, (LLMQuotaExhaustedError, LLMQuotaStateUnknownError)):
                await budget.stop_for_provider_failure(
                    "Execution stopped safely because provider quota state is exhausted or unknown."
                )
            raise
        finally:
            if reservation is not None:
                await reservation.release_if_uncommitted()

    @staticmethod
    def mark_timed_out_provider_calls(call_recorders: list[Any], error: Exception) -> None:
        """Reclassify transport cancellations when the retry wrapper confirms a timeout."""
        if error.__class__.__name__ not in {"LLMTimeoutError", "TimeoutError"}:
            return
        for recorder in call_recorders:
            if recorder is None or recorder.record.status != ProviderCallStatus.CANCELLED:
                continue
            try:
                recorder.finish(ProviderCallStatus.TIMED_OUT, error)
            except Exception:
                continue

    def stop_execution_after_retry_exhaustion(
        self,
        attempt_number: int,
        max_retries: int,
        error: Exception,
    ) -> None:
        if attempt_number <= max_retries:
            return
        from utils.retry import (
            LLMAuthError,
            LLMCostPolicyError,
            LLMModelNotFoundError,
            LLMNetworkError,
            LLMQuotaExhaustedError,
            LLMQuotaStateUnknownError,
            LLMRateLimitError,
            LLMServerError,
            LLMTimeoutError,
            classify_error,
            user_safe_error_message,
        )

        _, classified = classify_error(error)
        if not isinstance(
            classified,
            (
                LLMAuthError,
                LLMCostPolicyError,
                LLMModelNotFoundError,
                LLMNetworkError,
                LLMQuotaExhaustedError,
                LLMQuotaStateUnknownError,
                LLMRateLimitError,
                LLMServerError,
                LLMTimeoutError,
            ),
        ):
            return
        budget = active_execution_budget() or self.token_tracker.get_execution_budget()
        budget.stop_for_provider_failure_nowait(
            f"Execution stopped safely: {user_safe_error_message(classified)}"
        )

