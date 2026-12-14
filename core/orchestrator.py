import asyncio
import math
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from communication.message_bus import MessageBus
from communication.deliberation_coordinator import DeliberationCoordinator
from communication.deliberation_policy import temporary_claim_reference
from communication.shared_context import SharedContext
from config import settings
from config.settings import (
    EXECUTION_TIMEOUT_SECONDS,
    MAX_CONCURRENT_AGENTS,
    MAX_REPAIR_ITERATIONS,
    validate_settings,
)
from core.agent_factory import AgentFactory
from core.execution_engine import ExecutionEngine
from core.llm_client import BaseLLMClient, create_llm_client
from core.planner import TaskPlanner
from core.workflow import WorkflowState, WorkflowTracker
from models.execution_policy import ExecutionMode, OrchestrationPolicy, get_execution_mode_profile
from models.deliberation_models import DeliberationReport, DeliberationTerminationReason
from models.execution_events import ExecutionEvent, ExecutionEventType
from models.frozen_plan import FrozenTaskPlan
from models.provider_call import AccountingContext, AccountingSnapshot, ProviderCallRecord
from models.schemas import BaseSchema, ClaimStatus, EvidenceSourceType, TaskStatus
from models.task_models import TaskPlan, TaskResult
from models.verification_models import Claim, Evidence, RepairAttempt, ReviewFeedback
from utils.helpers import generate_id, utcnow_iso
from utils.logger import ExecutionRecord, get_logger
from utils.privacy import active_storage_mode, current_storage_mode, storage_mode_context
from utils.retry import (
    LLMBudgetExceededError,
    LLMAuthError,
    LLMQuotaExhaustedError,
    LLMServerError,
    LLMTimeoutError,
)
from utils.token_tracker import TokenTracker
from storage.workspace import CleanupResult, ExecutionWorkspace, ExecutionWorkspaceManager
from verification.adversarial_reviewer import AdversarialReviewer
from verification.claim_extractor import ClaimExtractor
from verification.evidence_ledger import EvidenceLedger
from verification.repair_engine import RepairEngine

logger = get_logger("orchestrator")


def _estimate_token_count(text: str) -> int:
    """Conservative local estimate; provider-reported usage remains authoritative."""
    return math.ceil(len(text.encode("utf-8")) / 4) if text else 0


def _emit_execution_event(
    callback: Optional[Callable[[Dict[str, Any]], None]],
    execution_id: str,
    event_type: ExecutionEventType,
    entity_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    subtask_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    if callback is None:
        return
    try:
        event = ExecutionEvent(
            execution_id=execution_id,
            event_type=event_type,
            entity_id=entity_id,
            agent_id=agent_id,
            subtask_id=subtask_id,
            details=details or {},
        )
        callback(event.model_dump(mode="json"))
    except Exception:
        logger.warning("Execution event callback failed.")


def _format_deliberation_context(report: Optional[DeliberationReport]) -> str:
    """Format the transcript as unverified reviewer context, never as evidence."""
    if report is None:
        return ""

    trigger_by_exchange = {trigger.exchange_id: trigger for trigger in report.triggers}
    lines = [
        "DELIBERATION TRANSCRIPT: UNVERIFIED CONTEXT ONLY; NOT REGISTERED EVIDENCE.",
        f"Termination reason: {report.termination_reason}",
    ]
    for exchange in report.exchanges:
        trigger = trigger_by_exchange.get(exchange.exchange_id)
        lines.append(
            f"Exchange {exchange.exchange_id}; round={exchange.round_number}; "
            f"type={exchange.trigger_type}; initiator={exchange.initiator_agent_id}; "
            f"target={exchange.target_agent_id}; claim_reference={exchange.claim_reference or 'none'}; "
            f"correlation_id={exchange.correlation_id}."
        )
        if trigger is not None:
            lines.append(f"- Challenge/request reason (unverified): {trigger.reason}")
            lines.append(f"- Target-selection rationale: {trigger.target_selection_rationale}")
        lines.append(
            f"- Message IDs: request={exchange.request_message_id}; response={exchange.response_message_id}"
        )
        if exchange.response_content:
            lines.append(f"- Response ({exchange.response_type}, unverified): {exchange.response_content}")
        for index, claim_text in enumerate(exchange.introduced_claims):
            claim_id = exchange.introduced_claim_ids[index] if index < len(exchange.introduced_claim_ids) else None
            claim_ref = (
                exchange.introduced_claim_references[index]
                if index < len(exchange.introduced_claim_references)
                else "unmapped"
            )
            lines.append(
                f"- Introduced claim [{claim_id or 'unregistered'}; temporary_ref={claim_ref}] "
                f"(unverified until reviewed): {claim_text}"
            )
        lines.extend(f"- Clarification (unverified): {text}" for text in exchange.clarifications)
        lines.extend(f"- Assumption (unverified): {text}" for text in exchange.assumptions)
        if exchange.evidence_references:
            lines.append(
                "- Agent-supplied evidence references (unverified, not ledger evidence): "
                + ", ".join(exchange.evidence_references)
            )
        lines.extend(f"- Unresolved question: {question}" for question in exchange.unresolved_questions)
        if exchange.disagreement:
            lines.append("- Disagreement remains unresolved; disagreement is not evidence.")
        if exchange.diagnostic:
            lines.append(f"- Diagnostic: {exchange.diagnostic}")

    lines.extend(
        f"Suppressed trigger: type={item.trigger_type}; claim={item.claim_reference or 'none'}; "
        f"source={item.source_agent_id}; target={item.target_agent_id}; reason={item.reason}"
        for item in report.suppressed_triggers
    )
    lines.extend(f"Unresolved disagreement: {item}" for item in report.unresolved_disagreements)
    lines.extend(f"Unresolved question: {item}" for item in report.unresolved_questions)
    lines.extend(f"Deliberation diagnostic: {item}" for item in report.diagnostics)
    return "\n".join(lines)


class MedhaResult(BaseSchema):
    """Complete, transparent outcome returned by the MEDHA multi-agent system."""

    execution_id: str
    task: str
    final_answer: str
    provider: str = "unknown"
    model: Optional[str] = None
    request_count: int = 0
    retry_count: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    token_usage: Optional[int] = None
    token_usage_source: Literal[
        "provider_reported", "partially_reported", "estimated", "unavailable"
    ] = "unavailable"
    plan_artifact: Optional[FrozenTaskPlan] = None
    task_plan: Optional[TaskPlan] = None
    message_history: List[Dict[str, Any]] = Field(default_factory=list)
    accounting: Optional[AccountingSnapshot] = None
    provider_call_records: List[ProviderCallRecord] = Field(default_factory=list)
    provider_call_records_dropped: int = 0
    status: str = "SUCCESS"  # Truthful status: SUCCESS, PARTIAL_FAILURE, FAILED
    execution_status_reasons: List[str] = Field(default_factory=list)
    execution_mode: str = "full"
    duration_seconds: float = 0.0
    generated_agents: List[Dict[str, Any]] = Field(default_factory=list)
    task_results: List[Dict[str, Any]] = Field(default_factory=list)
    deliberation_report: Optional[DeliberationReport] = None
    claims: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    review_decisions: List[Dict[str, Any]] = Field(default_factory=list)
    repair_history: List[Dict[str, Any]] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    claim_extraction_errors: List[str] = Field(default_factory=list)
    verification_report: Dict[str, Any] = Field(default_factory=dict)
    workflow_stages: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_diagnostics: List[str] = Field(default_factory=list)
    storage_mode: str = "ephemeral"
    cleanup_verified: Optional[bool] = None
    cleanup_error: Optional[str] = None
    error: Optional[str] = None


class MedhaOrchestrator:
    """Master controller managing the dynamic lifecycle of MEDHA."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        max_concurrency: int = MAX_CONCURRENT_AGENTS,
        max_repair_iterations: int = MAX_REPAIR_ITERATIONS,
        timeout_seconds: float = EXECUTION_TIMEOUT_SECONDS,
        storage_mode: Optional[str] = None,
        execution_mode: Optional[str] = None,
        planner_client: Optional[BaseLLMClient] = None,
        specialist_client: Optional[BaseLLMClient] = None,
        synthesizer_client: Optional[BaseLLMClient] = None,
    ):
        fallback_client = llm_client or specialist_client or synthesizer_client or planner_client
        if fallback_client is None:
            self.tracker = TokenTracker(name="medha_orchestrator")
            fallback_client = create_llm_client(token_tracker=self.tracker)
        else:
            self.tracker = fallback_client.get_token_tracker()
        self.client = llm_client or fallback_client
        self.planner_client = planner_client or fallback_client
        self.specialist_client = specialist_client or fallback_client
        self.synthesizer_client = synthesizer_client or fallback_client
        self.max_concurrency = max_concurrency
        self.max_repair_iterations = max_repair_iterations
        self.timeout_seconds = timeout_seconds
        self.execution_mode_profile = get_execution_mode_profile(
            execution_mode or settings.MEDHA_EXECUTION_MODE
        )
        self.storage_mode = (storage_mode or current_storage_mode()).strip().lower()
        if self.storage_mode not in ("ephemeral", "persistent"):
            raise ValueError("storage_mode must be 'ephemeral' or 'persistent'.")

    @asynccontextmanager
    async def _execution_workspace(
        self,
        execution_id: str,
        storage_mode: Optional[str] = None,
    ):
        mode = (storage_mode or active_storage_mode() or self.storage_mode).strip().lower()
        manager = ExecutionWorkspaceManager(mode=mode)
        manager.cleanup_abandoned()
        workspace = manager.create(execution_id)
        manager.start_watchdog()
        try:
            with storage_mode_context(mode):
                try:
                    yield workspace
                finally:
                    workspace.close()
        finally:
            await manager.stop_watchdog()

    async def _build_retriever(
        self,
        workspace: ExecutionWorkspace,
        documents: Optional[List[str]],
        source_urls: Optional[List[str]],
        allowed_document_root: Optional[str] = None,
    ):
        if not documents and not source_urls:
            return None, []
        if not settings.MEDHA_RETRIEVAL_ENABLED:
            return None, ["Retrieval was disabled; supplied sources were not used."]
        from retrieval.embedding_engine import EmbeddingUnavailableError
        from retrieval.retriever import HybridRetriever, RetrievalError

        try:
            retriever = HybridRetriever.for_workspace(workspace)
        except Exception as error:
            return None, [f"Retrieval index initialization failed ({type(error).__name__})."]

        diagnostics: List[str] = []
        for path in documents or []:
            try:
                await asyncio.to_thread(
                    retriever.ingest_local_async,
                    [path],
                    allowed_document_root,
                )
            except (EmbeddingUnavailableError, RetrievalError, OSError, ValueError) as error:
                diagnostics.append(f"Local source was skipped ({type(error).__name__}).")
            except Exception as error:
                diagnostics.append(f"Local source ingestion failed ({type(error).__name__}).")
        for url in source_urls or []:
            try:
                await retriever.ingest_urls([url])
            except (EmbeddingUnavailableError, RetrievalError, OSError, ValueError) as error:
                diagnostics.append(f"Approved online source was skipped ({type(error).__name__}).")
            except Exception as error:
                diagnostics.append(f"Approved online source retrieval failed ({type(error).__name__}).")
        return retriever, diagnostics

    @staticmethod
    def _add_status_reason(result: MedhaResult, reason: str) -> None:
        if reason not in result.execution_status_reasons:
            result.execution_status_reasons.append(reason)

    @staticmethod
    def _deliberation_diagnostic_summary(report: Optional[DeliberationReport]) -> Optional[Dict[str, Any]]:
        if report is None:
            return None

        def enum_value(value: Any) -> Optional[str]:
            return getattr(value, "value", value) if value is not None else None

        return {
            "termination_reason": enum_value(report.termination_reason),
            "claims_considered": report.claims_considered,
            "trigger_count": report.trigger_count,
            "suppressed_trigger_count": report.suppressed_trigger_count,
            "coalesced_duplicate_trigger_count": report.coalesced_duplicate_trigger_count,
            "challenge_count": report.challenge_count,
            "exchange_count": report.exchange_count,
            "completed_exchange_count": report.completed_exchange_count,
            "completed_round_count": report.completed_round_count,
            "total_messages": report.total_messages,
            "rounds": [
                {
                    "round_number": round_record.round_number,
                    "exchange_count": len(round_record.exchange_ids),
                    "message_count": round_record.message_count,
                    "completed": round_record.completed,
                    "termination_reason": enum_value(round_record.termination_reason),
                }
                for round_record in report.rounds
            ],
            "exchanges": [
                {
                    "round_number": exchange.round_number,
                    "trigger_type": enum_value(exchange.trigger_type),
                    "claim_reference": exchange.claim_reference,
                    "related_claim_references": list(exchange.related_claim_references),
                    "source_references": list(exchange.source_references),
                    "attempts": [
                        {
                            "attempt_number": attempt.attempt_number,
                            "retry_number": attempt.retry_number,
                            "max_retry_attempts": attempt.max_retry_attempts,
                            "status": enum_value(attempt.status),
                            "error_category": attempt.error_category,
                            "http_status_code": attempt.http_status_code,
                            "provider_error_code": attempt.provider_error_code,
                            "retry_classification": attempt.retry_classification,
                        }
                        for attempt in exchange.provider_attempts
                    ],
                }
                for exchange in report.exchanges
            ],
        }

    @staticmethod
    def _emit_diagnostics_callback(
        callback: Optional[Callable[[Dict[str, Any]], None]],
        result: Optional[MedhaResult],
        tracker: TokenTracker,
        execution_id: str,
        interrupted: bool = False,
        diagnostic_phase: str = "before_cleanup",
        cleanup_result: Optional[CleanupResult] = None,
    ) -> None:
        if callback is None:
            return
        snapshot = {
            "execution_id": execution_id,
            "diagnostic_phase": diagnostic_phase,
            "execution_mode": result.execution_mode if result else None,
            "status": "INTERRUPTED" if interrupted else (result.status if result else "FAILED"),
            "status_reasons": (
                ["execution_cancelled"] if interrupted
                else list(result.execution_status_reasons) if result else ["execution_setup_failed"]
            ),
            "provider_call_records": (
                list(result.provider_call_records) if result and result.provider_call_records
                else tracker.get_provider_call_records(execution_id)
            ),
            "provider_call_records_dropped": (
                result.provider_call_records_dropped if result
                else tracker.get_provider_call_records_dropped()
            ),
            "deliberation": (
                MedhaOrchestrator._deliberation_diagnostic_summary(result.deliberation_report)
                if result else None
            ),
            "cleanup_mode": cleanup_result.mode if cleanup_result else None,
            "cleanup_verified": cleanup_result.verified if cleanup_result else None,
            "cleanup_removed": cleanup_result.removed if cleanup_result else None,
        }
        try:
            callback(snapshot)
        except Exception:
            logger.warning("Execution diagnostics callback failed.")

    @staticmethod
    def _attach_tracker_diagnostics(
        result: MedhaResult,
        tracker: TokenTracker,
        execution_id: str,
    ) -> None:
        if not result.provider_call_records:
            result.provider_call_records = tracker.get_provider_call_records(execution_id)
        if not result.provider_call_records_dropped:
            result.provider_call_records_dropped = tracker.get_provider_call_records_dropped()

    @staticmethod
    def _apply_cleanup_result(result: MedhaResult, cleanup: Optional[CleanupResult]) -> None:
        if cleanup is None:
            result.cleanup_verified = False
            result.cleanup_error = "Workspace cleanup did not return a verification result."
            MedhaOrchestrator._add_status_reason(result, "workspace_cleanup_result_unavailable")
            if result.status != "FAILED":
                result.status = "PARTIAL_FAILURE"
            return
        if cleanup.mode == "persistent":
            result.cleanup_verified = None
            result.cleanup_error = cleanup.error
            if cleanup.error:
                result.status = "PARTIAL_FAILURE"
                result.error = "Persistent workspace state could not be finalized cleanly."
                MedhaOrchestrator._add_status_reason(result, "persistent_workspace_finalization_failed")
            return
        result.cleanup_verified = cleanup.verified
        result.cleanup_error = cleanup.error
        if cleanup.verified and cleanup.error is None:
            return
        result.cleanup_error = cleanup.error or "Workspace still exists after cleanup."
        result.status = "PARTIAL_FAILURE"
        result.error = "Execution completed, but ephemeral workspace cleanup could not be verified."
        MedhaOrchestrator._add_status_reason(result, "ephemeral_workspace_cleanup_unverified")

    @staticmethod
    def _execution_failure_result(execution_id: str, task: str, error: Exception, storage_mode: str) -> MedhaResult:
        category = type(error).__name__
        return MedhaResult(
            execution_id=execution_id,
            task=task,
            final_answer=(
                "# Execution Failure Report\n\n"
                "MEDHA could not start or complete this task. No execution result is being presented as verified.\n\n"
                f"Failure category: {category}."
            ),
            status="FAILED",
            execution_status_reasons=[f"execution_setup_failed:{category}"],
            error=f"Execution setup failed ({category}).",
            storage_mode=storage_mode,
        )

    @staticmethod
    def _single_pass_usage(
        provider_calls: List[ProviderCallRecord],
        estimated_input_tokens: int,
        answer: Optional[str],
    ) -> Dict[str, Any]:
        reported_calls = [
            call for call in provider_calls
            if call.token_usage_source == "provider_reported" and call.total_tokens is not None
        ]
        if reported_calls:
            input_values = [call.input_tokens for call in reported_calls]
            output_values = [call.output_tokens for call in reported_calls]
            return {
                "input_tokens": sum(input_values) if all(value is not None for value in input_values) else None,
                "output_tokens": sum(output_values) if all(value is not None for value in output_values) else None,
                "token_usage": sum(call.total_tokens or 0 for call in reported_calls),
                "token_usage_source": (
                    "provider_reported" if len(reported_calls) == len(provider_calls) else "partially_reported"
                ),
            }
        if not provider_calls:
            return {
                "input_tokens": estimated_input_tokens or None,
                "output_tokens": None,
                "token_usage": None,
                "token_usage_source": "estimated" if estimated_input_tokens else "unavailable",
            }
        estimated_output_tokens = _estimate_token_count(answer or "") if answer is not None else 0
        return {
            "input_tokens": estimated_input_tokens,
            "output_tokens": estimated_output_tokens if answer is not None else None,
            "token_usage": estimated_input_tokens + estimated_output_tokens,
            "token_usage_source": "estimated",
        }

    async def _run_single_pass_task(
        self,
        user_input: str,
        documents: Optional[List[str]] = None,
        source_urls: Optional[List[str]] = None,
        storage_mode: Optional[str] = None,
        allowed_document_root: Optional[str] = None,
        diagnostics_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        execution_id: Optional[str] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> MedhaResult:
        execution_id = execution_id or generate_id("exec")
        mode = (storage_mode or active_storage_mode() or self.storage_mode).strip().lower()
        started = time.perf_counter()
        execution_record = ExecutionRecord(execution_id=execution_id, task_description=user_input or "")
        workspace: Optional[ExecutionWorkspace] = None
        result: Optional[MedhaResult] = None
        diagnostics_emitted = False
        retrieval_diagnostics: List[str] = []
        prompt = (user_input or "").strip()
        system_instruction = (
            "You are MEDHA, a focused assistant. Answer the user's task directly in one response. "
            "Do not invent statistics, citations, datasets, or external sources. Distinguish supplied evidence, "
            "reasoning, assumptions, and recommendations; state what is missing when needed. "
            "Do not claim independent verification."
        )
        estimated_input_tokens = 0
        provider = getattr(
            self.specialist_client,
            "provider_name",
            self.specialist_client.__class__.__name__.removesuffix("Client").lower(),
        )
        model = getattr(self.specialist_client, "default_model", None)
        _emit_execution_event(event_callback, execution_id, ExecutionEventType.EXECUTION_STARTED)

        try:
            async with self._execution_workspace(execution_id, storage_mode=mode) as workspace:
                try:
                    if not prompt:
                        raise ValueError("Task description cannot be empty.")

                    retriever, retrieval_diagnostics = await self._build_retriever(
                        workspace,
                        documents,
                        source_urls,
                        allowed_document_root=allowed_document_root,
                    )
                    if retriever is not None:
                        try:
                            chunks = await retriever.retrieve(prompt)
                            if chunks:
                                excerpts = [item.to_evidence_dict() for item in chunks]
                                source_context = "\n\n".join(
                                    f"Source: {item.get('source_reference', 'reference unavailable')}\n"
                                    f"Evidence ID: {item.get('chunk_id', item.get('source_id', 'unknown'))}\n"
                                    f"Excerpt: {item.get('supporting_content', '')}"
                                    for item in excerpts
                                )
                                prompt += (
                                    "\n\nSUPPLIED SOURCE EXCERPTS (context, not independent verification):\n"
                                    + source_context
                                )
                        except Exception as error:
                            retrieval_diagnostics.append(
                                f"Source retrieval failed ({type(error).__name__})."
                            )
                    if retrieval_diagnostics:
                        prompt += (
                            "\n\nSource retrieval was incomplete. Do not claim to have used sources "
                            "that are not present above."
                        )

                    estimated_input_tokens = _estimate_token_count(system_instruction + "\n" + prompt)
                    if estimated_input_tokens > settings.MAX_INPUT_TOKENS_PER_TASK:
                        raise LLMBudgetExceededError(
                            "Estimated input size exceeds MAX_INPUT_TOKENS_PER_TASK "
                            f"({estimated_input_tokens}/{settings.MAX_INPUT_TOKENS_PER_TASK})."
                        )

                    remaining_seconds = self.timeout_seconds - (time.perf_counter() - started)
                    if remaining_seconds <= 0:
                        raise TimeoutError("Execution deadline expired before generation started.")

                    _emit_execution_event(event_callback, execution_id, ExecutionEventType.GENERATION_STARTED)
                    with self.tracker.call_context(execution_id=execution_id, stage="generation"):
                        with self.tracker.operation("generation"):
                            answer = await asyncio.wait_for(
                                self.specialist_client.generate_text(
                                    prompt=prompt,
                                    system_instruction=system_instruction,
                                    temperature=settings.TEMPERATURE,
                                    timeout_seconds=settings.PROVIDER_REQUEST_TIMEOUT_SECONDS,
                                    max_retries=settings.MAX_RETRIES,
                                    max_tokens=settings.MAX_OUTPUT_TOKENS_PER_CALL,
                                ),
                                timeout=remaining_seconds,
                            )

                    provider_calls = self.tracker.get_provider_call_records(execution_id)
                    usage = self._single_pass_usage(provider_calls, estimated_input_tokens, answer)
                    result = MedhaResult(
                        execution_id=execution_id,
                        task=user_input,
                        final_answer=answer,
                        provider=provider,
                        model=model,
                        request_count=len(provider_calls),
                        retry_count=sum(1 for call in provider_calls if call.retry_number > 0),
                        **usage,
                        status="PARTIAL_FAILURE" if retrieval_diagnostics else "SUCCESS",
                        execution_status_reasons=["retrieval_incomplete"] if retrieval_diagnostics else [],
                        execution_mode="single_pass",
                        duration_seconds=round(time.perf_counter() - started, 3),
                        provider_call_records=provider_calls,
                        provider_call_records_dropped=self.tracker.get_provider_call_records_dropped(),
                        retrieval_diagnostics=retrieval_diagnostics,
                        verification_report={
                            "status": "NOT_PERFORMED",
                            "summary_message": "Verification is not performed in single-pass mode.",
                            "support_rate": None,
                        },
                        storage_mode=mode,
                    )
                    _emit_execution_event(
                        event_callback,
                        execution_id,
                        ExecutionEventType.GENERATION_COMPLETED,
                        details={"request_count": result.request_count},
                    )
                except asyncio.CancelledError:
                    execution_record.record_error(component="generation", message="Execution cancelled.")
                    execution_record.metadata["provider_calls"] = [
                        call.model_dump(mode="json")
                        for call in self.tracker.get_provider_call_records(execution_id)
                    ]
                    execution_record.finish(status="CANCELLED")
                    execution_record.save(persistent=mode == "persistent")
                    raise
                except Exception as error:
                    provider_calls = self.tracker.get_provider_call_records(execution_id)
                    usage = self._single_pass_usage(provider_calls, estimated_input_tokens, None)
                    result = self._execution_failure_result(execution_id, user_input, error, mode)
                    if isinstance(error, (ValueError, LLMBudgetExceededError)):
                        safe_error = str(error)
                    elif isinstance(error, LLMQuotaExhaustedError):
                        safe_error = "The selected provider quota is exhausted."
                    elif isinstance(error, LLMAuthError):
                        safe_error = "The selected provider rejected authentication."
                    elif isinstance(error, (LLMTimeoutError, TimeoutError, asyncio.TimeoutError)):
                        safe_error = "The execution or provider request timed out."
                    elif isinstance(error, LLMServerError):
                        safe_error = "The provider remained unavailable after bounded retries."
                    else:
                        safe_error = f"Generation failed ({type(error).__name__})."
                    result.error = safe_error
                    result.final_answer = f"# Generation Failure\n\n{safe_error}"
                    result.provider = provider
                    result.model = model
                    result.request_count = len(provider_calls)
                    result.retry_count = sum(1 for call in provider_calls if call.retry_number > 0)
                    result.input_tokens = usage["input_tokens"]
                    result.output_tokens = usage["output_tokens"]
                    result.token_usage = usage["token_usage"]
                    result.token_usage_source = usage["token_usage_source"]
                    result.execution_mode = "single_pass"
                    result.duration_seconds = round(time.perf_counter() - started, 3)
                    result.provider_call_records = provider_calls
                    result.provider_call_records_dropped = self.tracker.get_provider_call_records_dropped()
                    result.retrieval_diagnostics = retrieval_diagnostics
                    execution_record.record_error(
                        component="generation",
                        message=f"{type(error).__name__}.",
                    )

                if result is None:
                    result = self._execution_failure_result(
                        execution_id,
                        user_input,
                        RuntimeError("No execution result was produced."),
                        mode,
                    )
                execution_record.metadata.update({
                    "provider": result.provider,
                    "model": result.model,
                    "execution_mode": result.execution_mode,
                    "request_count": result.request_count,
                    "retry_count": result.retry_count,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "token_usage": result.token_usage,
                    "token_usage_source": result.token_usage_source,
                    "provider_calls": [
                        call.model_dump(mode="json") for call in result.provider_call_records
                    ],
                    "final_answer": result.final_answer,
                })
                execution_record.finish(status=result.status)
                execution_record.save(persistent=mode == "persistent")
                self._emit_diagnostics_callback(
                    diagnostics_callback,
                    result,
                    self.tracker,
                    execution_id,
                )
                diagnostics_emitted = True
        except asyncio.CancelledError:
            self._emit_diagnostics_callback(
                diagnostics_callback,
                None,
                self.tracker,
                execution_id,
                interrupted=True,
                diagnostic_phase="after_cleanup",
                cleanup_result=workspace.cleanup_result if workspace else None,
            )
            _emit_execution_event(
                event_callback,
                execution_id,
                ExecutionEventType.EXECUTION_CANCELLED,
                details={"status": "CANCELLED"},
            )
            raise
        except Exception as error:
            result = self._execution_failure_result(execution_id, user_input, error, mode)

        if result is None:
            result = self._execution_failure_result(
                execution_id,
                user_input,
                RuntimeError("No execution result was produced."),
                mode,
            )
        result.execution_mode = "single_pass"
        self._attach_tracker_diagnostics(result, self.tracker, execution_id)
        if not diagnostics_emitted:
            self._emit_diagnostics_callback(
                diagnostics_callback,
                result,
                self.tracker,
                execution_id,
            )
        self._apply_cleanup_result(result, workspace.cleanup_result if workspace else None)
        result.storage_mode = mode
        _emit_execution_event(
            event_callback,
            execution_id,
            ExecutionEventType.EXECUTION_FAILED if result.status == "FAILED" else ExecutionEventType.EXECUTION_COMPLETED,
            details={
                "status": result.status,
                "duration_seconds": result.duration_seconds,
                "request_count": result.request_count,
                "retry_count": result.retry_count,
            },
        )
        return result

    async def run_task(
        self,
        user_input: str,
        documents: Optional[List[str]] = None,
        source_urls: Optional[List[str]] = None,
        storage_mode: Optional[str] = None,
        allowed_document_root: Optional[str] = None,
        diagnostics_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        execution_id: Optional[str] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> MedhaResult:
        return await self._run_single_pass_task(
            user_input=user_input,
            documents=documents,
            source_urls=source_urls,
            storage_mode=storage_mode,
            allowed_document_root=allowed_document_root,
            diagnostics_callback=diagnostics_callback,
            execution_id=execution_id,
            event_callback=event_callback,
        )

    async def _run_legacy_orchestrated_task(
        self,
        user_input: str,
        documents: Optional[List[str]] = None,
        source_urls: Optional[List[str]] = None,
        storage_mode: Optional[str] = None,
        allowed_document_root: Optional[str] = None,
        diagnostics_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        execution_id: Optional[str] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> MedhaResult:
        execution_id = execution_id or generate_id("exec")
        mode = (storage_mode or active_storage_mode() or self.storage_mode).strip().lower()
        result: Optional[MedhaResult] = None
        workspace: Optional[ExecutionWorkspace] = None
        diagnostics_emitted = False
        profile = self.execution_mode_profile
        max_subtasks = (
            min(self.max_concurrency, profile.max_specialists)
            if profile.max_specialists is not None
            else self.max_concurrency
        )
        execution_concurrency = (
            min(self.max_concurrency, profile.specialist_concurrency_cap)
            if profile.specialist_concurrency_cap is not None
            else self.max_concurrency
        )
        repair_iterations = (
            profile.repair_iterations
            if profile.repair_iterations is not None
            else self.max_repair_iterations
        )
        _emit_execution_event(event_callback, execution_id, ExecutionEventType.EXECUTION_STARTED)
        try:
            async with self._execution_workspace(execution_id, storage_mode=mode) as workspace:
                try:
                    retriever, retrieval_diagnostics = await self._build_retriever(
                        workspace,
                        documents,
                        source_urls,
                        allowed_document_root=allowed_document_root,
                    )
                    with self.tracker.call_context(execution_id=execution_id):
                        result = await self._run_task(
                            user_input,
                            policy=profile.policy,
                            execution_id=execution_id,
                            retriever=retriever,
                            retrieval_diagnostics=retrieval_diagnostics,
                            max_subtasks=max_subtasks,
                            execution_concurrency=execution_concurrency,
                            max_repair_iterations=repair_iterations,
                            event_callback=event_callback,
                        )
                except asyncio.CancelledError:
                    self._emit_diagnostics_callback(
                        diagnostics_callback,
                        None,
                        self.tracker,
                        execution_id,
                        interrupted=True,
                    )
                    diagnostics_emitted = True
                    raise
                except Exception as error:
                    result = self._execution_failure_result(execution_id, user_input, error, mode)
                if result is None:
                    result = self._execution_failure_result(
                        execution_id, user_input, RuntimeError("No result was produced."), mode
                    )
                result.storage_mode = mode
                result.execution_mode = profile.mode.value
                self._attach_tracker_diagnostics(result, self.tracker, execution_id)
                self._emit_diagnostics_callback(
                    diagnostics_callback,
                    result,
                    self.tracker,
                    execution_id,
                )
                diagnostics_emitted = True
        except asyncio.CancelledError:
            self._emit_diagnostics_callback(
                diagnostics_callback,
                None,
                self.tracker,
                execution_id,
                interrupted=True,
                diagnostic_phase="after_cleanup",
                cleanup_result=workspace.cleanup_result if workspace else None,
            )
            _emit_execution_event(
                event_callback,
                execution_id,
                ExecutionEventType.EXECUTION_CANCELLED,
                details={"status": "CANCELLED"},
            )
            raise
        except Exception as error:
            result = self._execution_failure_result(execution_id, user_input, error, mode)
        if result is None:
            result = self._execution_failure_result(
                execution_id, user_input, RuntimeError("No result was produced."), mode
            )
        result.execution_mode = profile.mode.value
        self._attach_tracker_diagnostics(result, self.tracker, execution_id)
        if not diagnostics_emitted:
            self._emit_diagnostics_callback(
                diagnostics_callback,
                result,
                self.tracker,
                execution_id,
            )
        self._apply_cleanup_result(result, workspace.cleanup_result if workspace else None)
        result.storage_mode = mode
        terminal_event = (
            ExecutionEventType.EXECUTION_FAILED
            if result.status == "FAILED"
            else ExecutionEventType.EXECUTION_COMPLETED
        )
        _emit_execution_event(
            event_callback,
            execution_id,
            terminal_event,
            details={"status": result.status, "duration_seconds": result.duration_seconds},
        )
        return result

    async def prepare_frozen_plan(
        self,
        user_input: str,
        accounting_context: Optional[AccountingContext] = None,
        storage_mode: Optional[str] = None,
    ) -> FrozenTaskPlan:
        planning_execution_id = generate_id("exec_plan")
        async with self._execution_workspace(
            planning_execution_id,
            storage_mode=storage_mode or active_storage_mode() or self.storage_mode,
        ) as workspace:
            result = await self._prepare_frozen_plan_in_workspace(
                user_input,
                planning_execution_id,
                accounting_context,
            )
        if workspace.cleanup_result is None or not workspace.cleanup_result.verified:
            raise RuntimeError("Plan-preparation workspace cleanup could not be verified.")
        return result

    async def _prepare_frozen_plan_in_workspace(
        self,
        user_input: str,
        planning_execution_id: str,
        accounting_context: Optional[AccountingContext] = None,
    ) -> FrozenTaskPlan:
        """Generate and validate one reusable, deterministic plan artifact for a task."""
        base_context = accounting_context or AccountingContext()
        context_values = base_context.model_dump(exclude_none=True)
        context_values.pop("trial_id", None)
        context_values.pop("treatment_id", None)
        context_values.update(
            execution_id=planning_execution_id,
            scope_kind="plan_preparation",
        )
        plan_context = AccountingContext.model_validate(context_values)
        execution_record = ExecutionRecord(
            execution_id=planning_execution_id,
            task_description=user_input,
        )
        preparation_accounting: Optional[AccountingSnapshot] = None

        def persist_plan_record(status: str, error: Optional[BaseException] = None) -> None:
            provider_calls = self.tracker.get_provider_call_records(planning_execution_id)
            execution_record.metadata["provider_calls"] = [
                call.model_dump(mode="json") for call in provider_calls
            ]
            execution_record.metadata["provider_call_records_dropped"] = (
                preparation_accounting.dropped_provider_call_records
                if preparation_accounting is not None
                else self.tracker.get_provider_call_records_dropped()
            )
            execution_record.metadata["accounting"] = (
                preparation_accounting.model_dump(mode="json")
                if preparation_accounting is not None
                else None
            )
            if error is not None:
                execution_record.record_error(
                    component="plan_preparation",
                    message=f"{type(error).__name__} during plan preparation.",
                )
            execution_record.finish(status=status)
            execution_record.save()

        try:
            async with self.tracker.accounting_session(plan_context) as accounting_scope:
                with self.tracker.call_context(
                    execution_id=planning_execution_id,
                    stage="planning",
                ):
                    try:
                        planner = TaskPlanner(llm_client=self.planner_client)
                        with self.tracker.operation("planning"):
                            plan = await planner.create_plan(
                                task_description=user_input,
                                max_subtasks=self.max_concurrency,
                            )
                        preparation_accounting = accounting_scope.snapshot()
                    except asyncio.CancelledError:
                        preparation_accounting = accounting_scope.snapshot()
                        raise
                    except Exception:
                        preparation_accounting = accounting_scope.snapshot()
                        raise
            frozen_plan = FrozenTaskPlan.from_plan(
                user_input,
                plan,
                preparation_accounting=preparation_accounting,
            )
            execution_record.metadata["frozen_plan"] = frozen_plan.model_dump(mode="json")
            persist_plan_record("SUCCESS")
            return frozen_plan
        except asyncio.CancelledError as error:
            try:
                error.preparation_accounting = preparation_accounting
            except Exception:
                pass
            persist_plan_record("CANCELLED", error)
            raise
        except Exception as error:
            try:
                error.preparation_accounting = preparation_accounting
            except Exception:
                pass
            persist_plan_record("FAILED", error)
            raise

    async def run_planned_task(
        self,
        user_input: str,
        frozen_plan: FrozenTaskPlan,
        policy: OrchestrationPolicy,
        accounting_context: Optional[AccountingContext] = None,
        storage_mode: Optional[str] = None,
    ) -> MedhaResult:
        """Run the multi-agent lifecycle against a previously prepared frozen plan."""
        if not policy.verification_enabled or not policy.synthesis_enabled:
            raise ValueError(
                "Planned multi-agent runs require verification and synthesis; "
                "the baseline runs through SingleAgentBaseline."
            )
        frozen_plan.load_plan(user_input)
        execution_id = generate_id("exec")
        base_context = accounting_context or AccountingContext()
        trial_context = AccountingContext.model_validate({
            **base_context.model_dump(exclude_none=True),
            "execution_id": execution_id,
            "scope_kind": "trial_execution",
        })
        mode = (storage_mode or active_storage_mode() or self.storage_mode).strip().lower()
        result = None
        workspace = None
        with self.tracker.call_context(execution_id=execution_id):
            async with self._execution_workspace(execution_id, storage_mode=mode) as workspace:
                retriever = None
                async with self.tracker.accounting_session(trial_context) as accounting_scope:
                    try:
                        result = await self._run_task(
                            user_input,
                            frozen_plan=frozen_plan,
                            policy=policy,
                            execution_id=execution_id,
                            retriever=retriever,
                        )
                        trial_accounting = accounting_scope.snapshot()
                        result.accounting = trial_accounting
                        result.provider_call_records = result.accounting.provider_calls
                    except asyncio.CancelledError as error:
                        try:
                            error.accounting_snapshot = accounting_scope.snapshot()
                        except Exception:
                            pass
                        raise
        if result is None:
            result = self._execution_failure_result(execution_id, user_input, RuntimeError("No result."), mode)
        self._apply_cleanup_result(result, workspace.cleanup_result if workspace else None)
        result.storage_mode = mode
        return result

    async def _run_task(
        self,
        user_input: str,
        frozen_plan: Optional[FrozenTaskPlan] = None,
        policy: Optional[OrchestrationPolicy] = None,
        execution_id: Optional[str] = None,
        retriever: Optional[Any] = None,
        retrieval_diagnostics: Optional[List[str]] = None,
        max_subtasks: Optional[int] = None,
        execution_concurrency: Optional[int] = None,
        max_repair_iterations: Optional[int] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> MedhaResult:
        """Execute the end-to-end evidence-driven multi-agent lifecycle for a given user task."""
        policy = policy or OrchestrationPolicy()
        max_subtasks = self.max_concurrency if max_subtasks is None else max_subtasks
        execution_concurrency = self.max_concurrency if execution_concurrency is None else execution_concurrency
        max_repair_iterations = (
            self.max_repair_iterations if max_repair_iterations is None else max_repair_iterations
        )
        execution_id = execution_id or generate_id("exec")
        exec_record = ExecutionRecord(execution_id=execution_id, task_description=user_input)
        workflow = WorkflowTracker(execution_id=execution_id)
        start_perf = time.perf_counter()

        logger.info(f"=== Starting MEDHA Execution [{execution_id}] ===")
        logger.info(f"Task: '{user_input[:80]}...'")

        ledger = EvidenceLedger(task_id=execution_id)
        review_feedbacks: List[ReviewFeedback] = []
        deterministic_check_results = []
        reviewer: Optional[AdversarialReviewer] = None
        repair_attempts: List[RepairAttempt] = []
        claim_extraction_errors: List[str] = []
        quota_interrupted_note: Optional[str] = None
        task_results: List[TaskResult] = []
        status_reasons: List[str] = []
        retrieval_diagnostics = list(retrieval_diagnostics or [])
        deliberation_report: Optional[DeliberationReport] = None
        plan_artifact = frozen_plan
        plan: Optional[TaskPlan] = None
        message_bus: Optional[MessageBus] = None
        agent_factory = AgentFactory(
            llm_client=self.client,
            specialist_client=self.specialist_client,
            synthesizer_client=self.synthesizer_client,
        )

        try:
            # -------------------------------------------------------------
            # Stage 1: DYNAMIC TASK PLANNING & SPECIALIST IDENTIFICATION
            # -------------------------------------------------------------
            workflow.transition_to(WorkflowState.PLANNING)
            _emit_execution_event(event_callback, execution_id, ExecutionEventType.PLANNING_STARTED)
            if frozen_plan is None:
                planner = TaskPlanner(llm_client=self.planner_client)
                with self.tracker.operation("planning"):
                    plan: TaskPlan = await planner.create_plan(
                        task_description=user_input,
                        max_subtasks=max_subtasks,
                    )
            else:
                plan = frozen_plan.load_plan(user_input)
            _emit_execution_event(
                event_callback,
                execution_id,
                ExecutionEventType.PLANNING_COMPLETED,
                details={
                    "subtasks": [
                        {
                            "id": subtask.id,
                            "role": subtask.role,
                            "objective": subtask.objective,
                            "instructions": subtask.instructions,
                            "expected_output": subtask.expected_output,
                            "dependencies": list(subtask.dependencies),
                        }
                        for subtask in plan.subtasks
                    ]
                },
            )
            if plan_artifact is not None:
                exec_record.metadata["frozen_plan"] = plan_artifact.model_dump(mode="json")

            # -------------------------------------------------------------
            # Stage 2: AGENT FACTORY & DEPENDENCY-AWARE EXECUTION
            # -------------------------------------------------------------
            workflow.transition_to(
                WorkflowState.EXECUTING_SUBTASKS,
                details={"planned_subtasks": [s.role for s in plan.subtasks]},
            )
            message_bus = MessageBus(event_callback=event_callback)
            shared_context = SharedContext(task_id=execution_id, task_description=user_input)

            execution_engine = ExecutionEngine(
                max_concurrency=execution_concurrency,
                timeout_seconds=self.timeout_seconds,
            )
            with self.tracker.operation("specialist"):
                task_results = await execution_engine.execute_plan(
                    plan=plan,
                    agent_factory=agent_factory,
                    message_bus=message_bus,
                    shared_context=shared_context,
                    task_id=execution_id,
                    execution_policy=policy.execution,
                    retriever=retriever,
                    event_callback=event_callback,
                )

            task_results_by_subtask = {result.subtask_id: result for result in task_results}
            for subtask in plan.subtasks:
                task_result = task_results_by_subtask.get(subtask.id)
                if task_result is not None:
                    subtask.status = task_result.status

            # Log agent activity to execution record
            for r in task_results:
                exec_record.log_agent_activity(
                    agent_id=r.agent_id,
                    role=r.role,
                    task_id=r.subtask_id,
                    status=r.status,
                    duration_seconds=r.duration_seconds,
                    error=r.error,
                )
            for message in message_bus.get_history(task_id=execution_id):
                exec_record.log_message(message.model_dump(mode="json"))

            # -------------------------------------------------------------
            # Evaluate Specialist Subtask Outcomes
            # -------------------------------------------------------------
            completed_tasks = [r for r in task_results if str(r.status) == "COMPLETED" and not r.error]
            failed_tasks = [r for r in task_results if str(r.status) != "COMPLETED" or r.error]
            retrieval_diagnostics.extend(
                diagnostic
                for result in task_results
                for diagnostic in result.retrieval_diagnostics
            )

            if not completed_tasks:
                execution_status = "FAILED"
                status_reasons.append("no_specialist_subtasks_completed")
            elif failed_tasks:
                execution_status = "PARTIAL_FAILURE"
                for task_result in failed_tasks:
                    task_status = getattr(task_result.status, "value", str(task_result.status)).lower()
                    reason = f"specialist_subtask_{task_status}"
                    if reason not in status_reasons:
                        status_reasons.append(reason)
                    if task_result.error and task_status == "completed":
                        status_reasons.append("specialist_subtask_reported_error")
            else:
                execution_status = "SUCCESS"

            execution_notices = [quota_interrupted_note] if quota_interrupted_note else []
            if retrieval_diagnostics:
                status_reasons.append("retrieval_incomplete")
                execution_notices.append(
                    "Knowledge retrieval incomplete: " + " | ".join(retrieval_diagnostics)
                )
                if completed_tasks and execution_status == "SUCCESS":
                    execution_status = "PARTIAL_FAILURE"
            if failed_tasks:
                execution_notices.append(
                    "Some specialist subtasks failed or were dependency-blocked: "
                    + "; ".join(
                        f"{r.subtask_id} [{r.status}]: {r.error or 'No diagnostic provided'}"
                        for r in failed_tasks
                    )
                )
            partial_execution_notice = "\n".join(execution_notices) or None

            workflow.transition_to(
                WorkflowState.DELIBERATING,
                details={
                    "completed_specialists": len(completed_tasks),
                    "failed_or_blocked_specialists": len(failed_tasks),
                    "deliberation_enabled": policy.deliberation_enabled,
                },
            )
            usable_completed_tasks = [
                result for result in completed_tasks
                if result.output.strip()
                or result.findings
                or result.claims
                or result.assumptions
                or result.unresolved_questions
                or result.evidence_items
            ]
            if not policy.deliberation_enabled:
                deliberation_report = None
            elif not completed_tasks:
                deliberation_report = DeliberationReport(
                    execution_id=execution_id,
                    diagnostics=["Deliberation skipped: no specialist completed successfully."],
                    termination_reason=DeliberationTerminationReason.AGENT_FAILURE,
                )
            elif not usable_completed_tasks:
                deliberation_report = DeliberationReport(
                    execution_id=execution_id,
                    diagnostics=["Deliberation skipped: completed specialists produced no usable output."],
                    termination_reason=DeliberationTerminationReason.NO_RELEVANT_TRIGGER,
                )
            else:
                try:
                    coordinator = DeliberationCoordinator(
                        execution_id=execution_id,
                        task_results=completed_tasks,
                        plan=plan,
                        agent_factory=agent_factory,
                        message_bus=message_bus,
                        shared_context=shared_context,
                        token_tracker=self.tracker,
                    )
                    deliberation_report = await coordinator.run()
                    if deliberation_report.termination_reason == DeliberationTerminationReason.TASK_CANCELLED:
                        raise asyncio.CancelledError("Deliberation was cancelled.")
                except asyncio.CancelledError:
                    raise
                except Exception as deliberation_error:
                    diagnostic = (
                        "Deliberation coordinator failed: "
                        f"{type(deliberation_error).__name__}: {deliberation_error}"
                    )
                    exec_record.record_error("deliberation", diagnostic)
                    deliberation_report = DeliberationReport(
                        execution_id=execution_id,
                        triggered=True,
                        diagnostics=[diagnostic],
                        termination_reason=DeliberationTerminationReason.AGENT_FAILURE,
                    )

            if deliberation_report is not None:
                exec_record.metadata["deliberation_report"] = deliberation_report.model_dump(mode="json")
                if deliberation_report.termination_reason in {
                    DeliberationTerminationReason.AGENT_FAILURE,
                    DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED,
                    DeliberationTerminationReason.TIMEOUT,
                    DeliberationTerminationReason.PROVIDER_FAILURE,
                    DeliberationTerminationReason.TASK_CANCELLED,
                    DeliberationTerminationReason.MESSAGE_BUDGET_EXHAUSTED,
                    DeliberationTerminationReason.MAX_ROUNDS_REACHED,
                    DeliberationTerminationReason.MAX_EXCHANGES_REACHED,
                } and deliberation_report.triggered:
                    termination_reason = getattr(
                        deliberation_report.termination_reason,
                        "value",
                        deliberation_report.termination_reason,
                    )
                    status_reasons.append(
                        f"deliberation_incomplete_{str(termination_reason).lower()}"
                    )
                    diagnostics = "; ".join(deliberation_report.diagnostics) or str(
                        deliberation_report.termination_reason
                    )
                    execution_notices.append(f"Deliberation incomplete: {diagnostics}")
                    partial_execution_notice = "\n".join(execution_notices)
                    if completed_tasks and execution_status == "SUCCESS":
                        execution_status = "PARTIAL_FAILURE"

            workflow.transition_to(WorkflowState.EXTRACTING_CLAIMS)
            _emit_execution_event(event_callback, execution_id, ExecutionEventType.CLAIM_EXTRACTION_STARTED)
            claim_extractor = ClaimExtractor(llm_client=self.client)
            extraction_interruption: Optional[Exception] = None
            temporary_claim_ids: Dict[str, str] = {}

            for result in task_results:
                if str(result.status) != "COMPLETED" or result.error:
                    continue

                if not result.claims and extraction_interruption is not None:
                    diagnostic = (
                        f"Claim extraction skipped [subtask {result.subtask_id}, {result.role}]: "
                        f"previous extraction interruption: {type(extraction_interruption).__name__}: "
                        f"{extraction_interruption}"
                    )
                    claim_extraction_errors.append(diagnostic)
                    exec_record.record_error("claim_extractor", diagnostic)
                    continue

                with self.tracker.operation("claim_extraction"):
                    outcome = await claim_extractor.extract_claims_with_diagnostics(
                        result=result,
                        task_id=execution_id,
                    )
                extracted_claims = outcome.claims
                if outcome.error is not None:
                    diagnostic = (
                        f"Claim extraction failure [subtask {result.subtask_id}, {result.role}]: "
                        f"{type(outcome.error).__name__}: {outcome.error}"
                    )
                    claim_extraction_errors.append(diagnostic)
                    exec_record.record_error(
                        "claim_extractor",
                        diagnostic,
                        details=f"source={outcome.source}",
                    )
                    if isinstance(outcome.error, (LLMQuotaExhaustedError, LLMBudgetExceededError)):
                        extraction_interruption = outcome.error

                registered_claim_ids = await ledger.register_claims_batch(extracted_claims)
                if len(registered_claim_ids) < len(extracted_claims):
                    registered_unique_count = len(set(registered_claim_ids))
                    merged_count = len(registered_claim_ids) - registered_unique_count
                    unregistered_count = len(extracted_claims) - len(registered_claim_ids)
                    diagnostic = (
                        f"Claim ledger capacity overflow [subtask {result.subtask_id}]: "
                        f"discovered={len(extracted_claims)}, registered={registered_unique_count}, "
                        f"merged_duplicates={merged_count}, unregistered={unregistered_count}, "
                        f"capacity={ledger.max_claims}."
                    )
                    claim_extraction_errors.append(diagnostic)
                    exec_record.record_error("claim_ledger", diagnostic)

                ledger_claims = await ledger.get_all_claims()
                claim_ids_by_text = {
                    " ".join(claim.claim_text.split()).casefold(): claim.claim_id
                    for claim in ledger_claims
                }
                for claim_index, claim_text in enumerate(result.claims):
                    canonical_id = claim_ids_by_text.get(" ".join(claim_text.split()).casefold())
                    if canonical_id:
                        temporary_claim_ids[
                            temporary_claim_reference(execution_id, result.subtask_id, claim_index)
                        ] = canonical_id

                # Register specialist evidence items/references as model reasoning/inference provenance.
                claim_ids = list(dict.fromkeys(registered_claim_ids))
                for ev_item in getattr(result, "evidence_items", []):
                    ref_text = ev_item.get("reference") if isinstance(ev_item, dict) else str(ev_item)
                    if ref_text:
                        try:
                            evidence_source = EvidenceSourceType(
                                ev_item.get("source_type", EvidenceSourceType.REASONING_INFERENCE)
                            ) if isinstance(ev_item, dict) else EvidenceSourceType.REASONING_INFERENCE
                        except ValueError:
                            evidence_source = EvidenceSourceType.REASONING_INFERENCE
                        ev = Evidence(
                            evidence_id=(ev_item.get("evidence_id") if isinstance(ev_item, dict) else None) or generate_id("ev"),
                            source_type=evidence_source,
                            source_reference=(
                                ev_item.get("source_reference") or ref_text
                                if isinstance(ev_item, dict)
                                else f"Specialist [{result.role}] analytical derivation"
                            ),
                            supporting_content=(
                                ev_item.get("supporting_content") or ref_text
                                if isinstance(ev_item, dict)
                                else ref_text
                            ),
                            originating_agent=result.agent_id,
                            associated_claim_ids=claim_ids,
                            artifact_type=ev_item.get("content_type") if isinstance(ev_item, dict) else None,
                            source_identifier=ev_item.get("source_identifier") if isinstance(ev_item, dict) else None,
                            retrieval_timestamp=ev_item.get("retrieval_timestamp") if isinstance(ev_item, dict) else None,
                            evidence_location=ev_item.get("evidence_location") if isinstance(ev_item, dict) else None,
                            metadata=(
                                {key: ev_item[key] for key in ("source_id", "chunk_id", "chunk_index", "relevance_score") if key in ev_item}
                                if isinstance(ev_item, dict)
                                else {}
                            ),
                        )
                        await ledger.register_evidence(ev)
                        for claim in extracted_claims:
                            if ev.evidence_id not in claim.evidence_references:
                                claim.evidence_references.append(ev.evidence_id)

            if deliberation_report is not None:
                for exchange in deliberation_report.exchanges:
                    if not exchange.introduced_claims:
                        continue
                    response_agent = agent_factory.get_agent(exchange.target_agent_id)
                    response_result_source = next(
                        (item for item in completed_tasks if item.agent_id == exchange.target_agent_id),
                        None,
                    )
                    if response_agent is None or response_result_source is None:
                        diagnostic = (
                            f"Deliberation claim extraction skipped [exchange {exchange.exchange_id}]: "
                            "responding specialist identity was not available."
                        )
                        claim_extraction_errors.append(diagnostic)
                        exec_record.record_error("deliberation_claim_extractor", diagnostic)
                        continue

                    response_subtask_id = (
                        response_agent.assigned_subtask_id or response_result_source.subtask_id
                    )
                    response_task_result = TaskResult(
                        task_id=execution_id,
                        subtask_id=response_subtask_id,
                        agent_id=response_agent.agent_id,
                        role=response_agent.role,
                        status=TaskStatus.COMPLETED,
                        output=exchange.response_content or "",
                        claims=list(exchange.introduced_claims),
                        assumptions=list(exchange.assumptions),
                    )
                    with self.tracker.operation("claim_extraction"):
                        response_outcome = await claim_extractor.extract_claims_with_diagnostics(
                            result=response_task_result,
                            task_id=execution_id,
                        )
                    response_claims = response_outcome.claims
                    if response_outcome.error is not None:
                        diagnostic = (
                            f"Deliberation claim extraction failure [exchange {exchange.exchange_id}, "
                            f"response {exchange.response_message_id}]: "
                            f"{type(response_outcome.error).__name__}: {response_outcome.error}"
                        )
                        claim_extraction_errors.append(diagnostic)
                        exec_record.record_error(
                            "deliberation_claim_extractor",
                            diagnostic,
                            details=f"source={response_outcome.source}",
                        )

                    if len(exchange.introduced_claim_references) == len(response_claims):
                        response_claim_references = exchange.introduced_claim_references
                    else:
                        response_claim_references = [
                            temporary_claim_reference(
                                execution_id,
                                f"{response_subtask_id}:response:{exchange.response_message_id or exchange.exchange_id}",
                                index,
                            )
                            for index in range(len(response_claims))
                        ]
                    parent_claim_id = temporary_claim_ids.get(exchange.claim_reference or "", "")
                    for index, claim in enumerate(response_claims):
                        claim.source_provenance.append({
                            "agent_id": response_agent.agent_id,
                            "role": response_agent.role,
                            "subtask_id": response_subtask_id,
                            "source_kind": "DELIBERATION_RESPONSE",
                            "execution_id": execution_id,
                            "exchange_id": exchange.exchange_id,
                            "response_message_id": exchange.response_message_id or "",
                            "introduced_claim_reference": response_claim_references[index],
                            "parent_claim_reference": exchange.claim_reference or "",
                            "parent_claim_id": parent_claim_id,
                        })
                        claim.unverified_evidence_references = list(exchange.evidence_references)

                    response_registered_ids = await ledger.register_claims_batch(response_claims)
                    ledger_claims = await ledger.get_all_claims()
                    canonical_response_ids = {
                        source.get("introduced_claim_reference", ""): claim.claim_id
                        for claim in ledger_claims
                        for source in claim.source_provenance
                        if source.get("source_kind") == "DELIBERATION_RESPONSE"
                        and source.get("exchange_id") == exchange.exchange_id
                    }
                    exchange.introduced_claim_ids = [
                        canonical_response_ids.get(reference)
                        for reference in response_claim_references
                    ]
                    if len(response_registered_ids) < len(response_claims):
                        registered_unique_count = len(set(response_registered_ids))
                        merged_count = len(response_registered_ids) - registered_unique_count
                        unregistered_count = len(response_claims) - len(response_registered_ids)
                        diagnostic = (
                            f"Deliberation claim ledger capacity overflow [exchange {exchange.exchange_id}]: "
                            f"discovered={len(response_claims)}, registered={registered_unique_count}, "
                            f"merged_duplicates={merged_count}, unregistered={unregistered_count}, "
                            f"capacity={ledger.max_claims}."
                        )
                        claim_extraction_errors.append(diagnostic)
                        exec_record.record_error("claim_ledger", diagnostic)

            if deliberation_report is not None:
                exec_record.metadata["deliberation_report"] = deliberation_report.model_dump(mode="json")

            _emit_execution_event(
                event_callback,
                execution_id,
                ExecutionEventType.CLAIM_EXTRACTION_COMPLETED,
                details={"claims_registered": len(await ledger.get_all_claims())},
            )

            if claim_extraction_errors:
                status_reasons.append("claim_extraction_incomplete")
                execution_notices.append("Claim extraction diagnostics: " + " | ".join(claim_extraction_errors))
                partial_execution_notice = "\n".join(execution_notices)
                if completed_tasks and execution_status == "SUCCESS":
                    execution_status = "PARTIAL_FAILURE"

            if extraction_interruption is not None:
                if isinstance(extraction_interruption, LLMQuotaExhaustedError):
                    status_reasons.append("claim_extraction_interrupted_provider_quota")
                    quota_interrupted_note = (
                        f"Claim extraction interrupted after provider quota error: {extraction_interruption}"
                    )
                else:
                    status_reasons.append("claim_extraction_interrupted_local_budget")
                    quota_interrupted_note = (
                        f"Claim extraction interrupted by local application budget: {extraction_interruption}"
                    )
                execution_notices.insert(0, quota_interrupted_note)
                partial_execution_notice = "\n".join(execution_notices)
                for claim in await ledger.get_all_claims(status=ClaimStatus.PENDING):
                    await ledger.update_claim_status(
                        claim_id=claim.claim_id,
                        status=ClaimStatus.UNREVIEWED,
                        reviewer_feedback=quota_interrupted_note,
                    )
                if completed_tasks:
                    execution_status = "PARTIAL_FAILURE"
            elif policy.verification_enabled:
                # Stages 4 and 5: audit and repair, with quota protection.
                try:
                    workflow.transition_to(WorkflowState.AUDITING_CLAIMS)
                    _emit_execution_event(event_callback, execution_id, ExecutionEventType.REVIEW_STARTED)
                    with self.tracker.operation("verification"):
                        reviewer_agent = agent_factory.create_reviewer()
                        reviewer = AdversarialReviewer(reviewer_agent=reviewer_agent, llm_client=self.client)
                        review_feedbacks = await reviewer.review_claims(
                            ledger=ledger,
                            task_context=user_input,
                            deliberation_context=_format_deliberation_context(deliberation_report),
                        )
                        _emit_execution_event(
                            event_callback,
                            execution_id,
                            ExecutionEventType.REVIEW_COMPLETED,
                            details={"decisions": len(review_feedbacks)},
                        )

                        workflow.transition_to(WorkflowState.REPAIRING_CLAIMS)
                        _emit_execution_event(event_callback, execution_id, ExecutionEventType.REPAIR_STARTED)
                        repair_engine = RepairEngine(
                            max_repair_iterations=max_repair_iterations,
                            llm_client=self.client,
                        )
                        repair_attempts = await repair_engine.execute_repair_loop(
                            ledger=ledger,
                            reviewer=reviewer,
                            agent_factory=agent_factory,
                            task_context=user_input,
                        )
                        _emit_execution_event(
                            event_callback,
                            execution_id,
                            ExecutionEventType.REPAIR_COMPLETED,
                            details={"attempts": len(repair_attempts)},
                        )
                except (LLMQuotaExhaustedError, LLMBudgetExceededError) as quota_err:
                    status_reasons.append(
                        "verification_interrupted_provider_quota"
                        if isinstance(quota_err, LLMQuotaExhaustedError)
                        else "verification_interrupted_local_budget"
                    )
                    logger.warning(
                        f"Verification pipeline stopped due to quota/budget exhaustion: {quota_err}"
                    )
                    quota_interrupted_note = f"Verification pipeline interrupted: {quota_err}"
                    execution_notices.insert(0, quota_interrupted_note)
                    partial_execution_notice = "\n".join(execution_notices)

                    for claim in await ledger.get_all_claims(status=ClaimStatus.PENDING):
                        await ledger.update_claim_status(
                            claim_id=claim.claim_id,
                            status=ClaimStatus.UNREVIEWED,
                            reviewer_feedback="Audit interrupted before verification due to LLM quota or budget limit.",
                        )

                    if completed_tasks:
                        execution_status = "PARTIAL_FAILURE"

                if reviewer is not None:
                    deterministic_check_results = list(reviewer.deterministic_checks)
            else:
                for claim in await ledger.get_all_claims(status=ClaimStatus.PENDING):
                    await ledger.update_claim_status(
                        claim_id=claim.claim_id,
                        status=ClaimStatus.UNREVIEWED,
                        reviewer_feedback="Adversarial review and repair were disabled for this run.",
                    )

            if claim_extraction_errors and completed_tasks and execution_status == "SUCCESS":
                execution_status = "PARTIAL_FAILURE"

            # -------------------------------------------------------------
            # Stage 6: FINAL SYNTHESIS & REPORT GENERATION
            # -------------------------------------------------------------
            workflow.transition_to(WorkflowState.SYNTHESIZING)
            verification_report = await ledger.generate_report(
                review_decisions=review_feedbacks,
                repair_history=repair_attempts,
                deterministic_checks=deterministic_check_results,
            )

            # Collect unresolved questions from results and agents
            all_questions = []
            for r in task_results:
                all_questions.extend(r.unresolved_questions)
            for a in agent_factory.list_agents():
                all_questions.extend(a.unresolved_questions)
            if deliberation_report is not None:
                all_questions.extend(deliberation_report.unresolved_questions)
                all_questions.extend(
                    f"Unresolved deliberation disagreement: {item}"
                    for item in deliberation_report.unresolved_disagreements
                )
            all_questions = list(dict.fromkeys(all_questions))

            # Synthesize final answer truthfully based on execution status
            if execution_status == "FAILED":
                final_answer = (
                    "# Execution Failure Report\n\n"
                    "### Status: FAILED\n\n"
                    "No specialist subtask completed successfully. "
                    "No verified claims or findings could be established.\n\n"
                    "### Subtask Outcomes:\n"
                    + "\n".join(
                        f"- **{r.role}** ({r.subtask_id}) [{r.status}]: "
                        f"{r.error or 'No deliverable was produced.'}"
                        for r in task_results
                    )
                    + "\n\n### Verification Status:\n"
                    f"{verification_report.summary_message or 'Verification was unavailable.'}\n\n"
                    "### Unresolved Questions / Risks:\n"
                    + ("\n".join(f"- {q}" for q in all_questions) if all_questions else "- Workflow aborted before domain verification.")
                )
            else:
                synthesizer = agent_factory.create_synthesizer()
                _emit_execution_event(event_callback, execution_id, ExecutionEventType.SYNTHESIS_STARTED)
                with self.tracker.operation("synthesis"):
                    final_answer = await synthesizer.synthesize(
                        task_description=user_input,
                        specialist_results=[r.model_dump() for r in task_results],
                        verification_report=verification_report,
                        unresolved_questions=all_questions,
                        partial_execution_notice=partial_execution_notice,
                        deliberation_report=deliberation_report,
                        review_performed=policy.verification_enabled,
                    )
                _emit_execution_event(event_callback, execution_id, ExecutionEventType.SYNTHESIS_COMPLETED)

            if execution_status == "FAILED":
                workflow.fail("Execution produced no successful specialist deliverables.")
            elif execution_status == "PARTIAL_FAILURE":
                workflow.transition_to(
                    WorkflowState.PARTIAL_FAILURE,
                    details={
                        "completed": len(completed_tasks),
                        "failed": len(failed_tasks),
                        "quota_interrupted": bool(quota_interrupted_note),
                    },
                )
            else:
                workflow.transition_to(
                    WorkflowState.SUCCESS,
                    details={"completed": len(completed_tasks)},
                )

            total_duration = round(time.perf_counter() - start_perf, 3)

            provider_call_records = self.tracker.get_provider_call_records(execution_id)
            exec_record.metadata["provider_calls"] = [
                call.model_dump(mode="json") for call in provider_call_records
            ]
            exec_record.metadata["provider_call_records_dropped"] = (
                self.tracker.get_provider_call_records_dropped()
            )
            accounting_snapshot = self.tracker.get_active_accounting_snapshot()
            if accounting_snapshot is not None:
                exec_record.metadata["accounting"] = accounting_snapshot.model_dump(mode="json")

            # Finalize execution record and save structured log
            exec_record.metadata["final_answer"] = final_answer
            exec_record.metadata["execution_status_reasons"] = list(dict.fromkeys(status_reasons))
            if plan is not None:
                exec_record.metadata["task_plan"] = plan.model_dump(mode="json")
            exec_record.finish(status=execution_status)
            exec_record.save()

            logger.info(
                f"=== MEDHA Execution [{execution_id}] {execution_status} in {total_duration}s ==="
            )

            all_claims_list = [c.model_dump() for c in await ledger.get_all_claims()]
            all_evidence_list = [e.model_dump() for e in await ledger.get_all_evidence()]

            return MedhaResult(
                execution_id=execution_id,
                task=user_input,
                final_answer=final_answer,
                plan_artifact=plan_artifact,
                task_plan=plan,
                message_history=(
                    [message.model_dump(mode="json") for message in message_bus.get_history(task_id=execution_id)]
                    if message_bus is not None
                    else []
                ),
                accounting=accounting_snapshot,
                provider_call_records=provider_call_records,
                status=execution_status,
                duration_seconds=total_duration,
                generated_agents=[a.get_summary() for a in agent_factory.list_agents()],
                task_results=[r.model_dump() for r in task_results],
                deliberation_report=deliberation_report,
                claims=all_claims_list,
                evidence=all_evidence_list,
                review_decisions=[rf.model_dump() for rf in review_feedbacks],
                repair_history=[ra.model_dump() for ra in repair_attempts],
                unresolved_questions=all_questions,
                claim_extraction_errors=claim_extraction_errors,
                retrieval_diagnostics=retrieval_diagnostics,
                verification_report=verification_report.model_dump(),
                workflow_stages=workflow.get_summary(),
                error=quota_interrupted_note,
                execution_status_reasons=list(dict.fromkeys(status_reasons)),
                provider_call_records_dropped=self.tracker.get_provider_call_records_dropped(),
            )

        except asyncio.CancelledError:
            cancellation_message = "MEDHA execution was cancelled."
            workflow.cancel(cancellation_message)
            exec_record.record_error(component="orchestrator", message=cancellation_message)
            provider_call_records = self.tracker.get_provider_call_records(execution_id)
            exec_record.metadata["provider_calls"] = [
                call.model_dump(mode="json") for call in provider_call_records
            ]
            accounting_snapshot = self.tracker.get_active_accounting_snapshot()
            if accounting_snapshot is not None:
                exec_record.metadata["accounting"] = accounting_snapshot.model_dump(mode="json")
            exec_record.metadata["provider_call_records_dropped"] = (
                self.tracker.get_provider_call_records_dropped()
            )
            if deliberation_report is not None:
                exec_record.metadata["deliberation_report"] = deliberation_report.model_dump(mode="json")
            exec_record.metadata["execution_status_reasons"] = ["execution_cancelled"]
            exec_record.finish(status="CANCELLED")
            exec_record.save()
            raise

        except Exception as e:
            total_duration = round(time.perf_counter() - start_perf, 3)
            logger.error(f"MEDHA Execution [{execution_id}] encountered fatal error: {e}", exc_info=True)
            workflow.fail(str(e))
            exec_record.record_error(component="orchestrator", message=str(e))
            provider_call_records = self.tracker.get_provider_call_records(execution_id)
            exec_record.metadata["provider_calls"] = [
                call.model_dump(mode="json") for call in provider_call_records
            ]
            accounting_snapshot = self.tracker.get_active_accounting_snapshot()
            if accounting_snapshot is not None:
                exec_record.metadata["accounting"] = accounting_snapshot.model_dump(mode="json")
            exec_record.metadata["provider_call_records_dropped"] = (
                self.tracker.get_provider_call_records_dropped()
            )
            exec_record.finish(status="FAILED")
            exec_record.metadata["execution_status_reasons"] = [
                f"execution_error:{type(e).__name__}"
            ]
            exec_record.save()

            all_claims_list = [c.model_dump() for c in await ledger.get_all_claims()]
            all_evidence_list = [e.model_dump() for e in await ledger.get_all_evidence()]
            v_report = (await ledger.generate_report()).model_dump()

            return MedhaResult(
                execution_id=execution_id,
                task=user_input,
                final_answer=f"# Execution Error\n\nMEDHA encountered an error during task processing: {e}",
                plan_artifact=plan_artifact,
                task_plan=plan,
                message_history=(
                    [message.model_dump(mode="json") for message in message_bus.get_history(task_id=execution_id)]
                    if message_bus is not None
                    else []
                ),
                accounting=accounting_snapshot,
                provider_call_records=provider_call_records,
                status="FAILED",
                duration_seconds=total_duration,
                task_results=[r.model_dump() for r in task_results],
                deliberation_report=deliberation_report,
                claim_extraction_errors=claim_extraction_errors,
                claims=all_claims_list,
                evidence=all_evidence_list,
                verification_report=v_report,
                workflow_stages=workflow.get_summary(),
                error=str(e),
                execution_status_reasons=[f"execution_error:{type(e).__name__}"],
                provider_call_records_dropped=self.tracker.get_provider_call_records_dropped(),
            )
