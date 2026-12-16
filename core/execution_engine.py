import asyncio
import math
import time
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional

from communication.message import Message
from communication.message_bus import MessageBus
from communication.shared_context import SharedContext
from config.settings import EXECUTION_TIMEOUT_SECONDS, MAX_CONCURRENT_AGENTS
from core.agent_factory import AgentFactory
from core.task_manager import TaskManager
from models.schemas import AgentStatus, MessageType, TaskStatus
from models.execution_policy import ExecutionPolicy
from models.task_models import SubTask, TaskPlan, TaskResult
from utils.helpers import utcnow_iso
from utils.logger import get_logger
from utils.retry import (
    LLMBudgetExceededError,
    LLMCostPolicyError,
    LLMError,
    LLMQuotaExhaustedError,
    LLMQuotaStateUnknownError,
    LLMStructuredOutputError,
    user_safe_error_message,
)
from utils.token_tracker import TokenTracker

logger = get_logger("execution_engine")


class ExecutionCancelledError(asyncio.CancelledError):
    """Cancellation carrying the completed and terminalized specialist results."""

    def __init__(self, partial_results: List[TaskResult]) -> None:
        super().__init__("MEDHA specialist execution was cancelled.")
        self.partial_results = [result.model_copy(deep=True) for result in partial_results]


def _format_subtask_error(error: Exception, subtask_id: str) -> str:
    if isinstance(
        error,
        (
            LLMBudgetExceededError,
            LLMCostPolicyError,
            LLMQuotaExhaustedError,
            LLMQuotaStateUnknownError,
        ),
    ):
        category = "Budget/quota interruption"
    elif isinstance(error, LLMStructuredOutputError):
        category = "Structured output validation failure"
    elif error.__class__.__name__ == "SpecialistOutputRecoveryError":
        category = "Structured output recovery failure"
    elif isinstance(error, LLMError):
        category = "Provider/API failure"
    else:
        category = "Specialist execution failure"
    original_type = (
        f" (caused by {type(error.__cause__).__name__})"
        if error.__cause__ is not None
        else ""
    )
    safe_message = user_safe_error_message(error)
    return (
        f"{category} [subtask {subtask_id}]: {type(error).__name__}{original_type}. "
        f"{safe_message}"
    )


class ExecutionEngine:
    """Dependency-aware parallel execution engine with concurrency limits and fault tolerance."""

    def __init__(
        self,
        max_concurrency: int = MAX_CONCURRENT_AGENTS,
        timeout_seconds: float = EXECUTION_TIMEOUT_SECONDS,
    ):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number.")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")
        self.max_concurrency = max_concurrency
        self.timeout_seconds = timeout_seconds
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def execute_plan(
        self,
        plan: TaskPlan,
        agent_factory: AgentFactory,
        message_bus: MessageBus,
        shared_context: SharedContext,
        task_id: str = "",
        execution_policy: Optional[ExecutionPolicy] = None,
        retriever: Optional[Any] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[TaskResult]:
        """Execute all planned subtasks respecting dependencies, running parallel stages concurrently."""
        policy = execution_policy or ExecutionPolicy()
        task_manager = TaskManager(
            plan=plan,
            task_id=task_id,
            honor_dependencies=policy.honor_dependencies,
        )
        start_time = time.perf_counter()
        deadline = start_time + self.timeout_seconds

        logger.info(
            f"ExecutionEngine starting plan with {len(plan.subtasks)} subtasks. "
            f"Max concurrency: {self.max_concurrency}, Timeout: {self.timeout_seconds}s"
        )
        for subtask in plan.subtasks:
            self._emit_event(
                event_callback,
                "subtask_queued",
                task_id,
                subtask,
                details={"dependencies": list(subtask.dependencies)},
            )

        while not task_manager.is_all_finished():
            remaining_seconds = deadline - time.perf_counter()
            if remaining_seconds <= 0:
                self._mark_deadline_expired_pending(task_manager, agent_factory, event_callback)
                break

            ready_subtasks = task_manager.get_ready_subtasks()
            if not ready_subtasks:
                if not task_manager.is_all_finished():
                    blocked = task_manager.block_unrunnable_subtasks()
                    for result in blocked:
                        subtask = task_manager.subtasks.get(result.subtask_id)
                        if subtask is not None:
                            self._emit_event(
                                event_callback,
                                "subtask_blocked",
                                task_id,
                                subtask,
                                agent_id="scheduler",
                                status="BLOCKED",
                                error=result.error,
                            )
                    logger.warning(
                        "No runnable subtasks remain; recorded %d dependency-blocked task(s).",
                        len(blocked),
                    )
                    continue
                break

            logger.info(
                f"Executing parallel batch of {len(ready_subtasks)} ready subtask(s): "
                f"{[s.id for s in ready_subtasks]}"
            )

            # Mark all ready tasks as in progress
            for subtask in ready_subtasks:
                self._emit_event(
                    event_callback,
                    "subtask_ready",
                    task_id,
                    subtask,
                    details={"dependencies": list(subtask.dependencies)},
                )
                task_manager.mark_in_progress(subtask.id)

            # Execute batch concurrently under semaphore control
            tasks = {
                asyncio.create_task(
                    self._execute_single_subtask_with_timestamp(
                        subtask=subtask,
                        task_manager=task_manager,
                        agent_factory=agent_factory,
                        message_bus=message_bus,
                        shared_context=shared_context,
                        task_id=task_id,
                        execution_policy=policy,
                        retriever=retriever,
                        event_callback=event_callback,
                    ),
                    name=f"medha-subtask-{subtask.id}",
                ): subtask
                for subtask in ready_subtasks
            }

            try:
                done, pending = await asyncio.wait(
                    tasks,
                    timeout=max(0.0, remaining_seconds),
                    return_when=asyncio.ALL_COMPLETED,
                )
            except asyncio.CancelledError:
                self._record_finished_tasks(
                    done_tasks={task for task in tasks if task.done()},
                    task_map=tasks,
                    task_manager=task_manager,
                    deadline=deadline,
                    agent_factory=agent_factory,
                    event_callback=event_callback,
                )
                unfinished = {task for task in tasks if not task.done()}
                for task in unfinished:
                    task.cancel()
                await self._cancel_and_wait(unfinished)
                self._record_finished_tasks(
                    done_tasks=unfinished,
                    task_map=tasks,
                    task_manager=task_manager,
                    deadline=deadline,
                    agent_factory=agent_factory,
                    event_callback=event_callback,
                )
                task_manager.cancel_unfinished_subtasks("Parent MEDHA execution was cancelled.")
                raise ExecutionCancelledError(self._ordered_results(task_manager, plan.subtasks))

            timed_out = set()
            if pending:
                timed_out.update(pending)
                for task in pending:
                    task.cancel()
                cancellation_received = await self._cancel_and_wait(pending)
                if cancellation_received:
                    self._record_finished_tasks(
                        done_tasks=pending,
                        task_map=tasks,
                        task_manager=task_manager,
                        deadline=deadline,
                        agent_factory=agent_factory,
                        event_callback=event_callback,
                    )
                    task_manager.cancel_unfinished_subtasks(
                        "Parent MEDHA execution was cancelled during timeout cleanup."
                    )
                    raise ExecutionCancelledError(self._ordered_results(task_manager, plan.subtasks))

            timed_out.update(
                task
                for task in done
                if not task.cancelled() and self._completion_time(task) > deadline
            )
            self._record_finished_tasks(
                done_tasks=done - timed_out,
                task_map=tasks,
                task_manager=task_manager,
                deadline=deadline,
                agent_factory=agent_factory,
                event_callback=event_callback,
            )

            for task in timed_out:
                self._record_terminal_tasks(
                    {task},
                    tasks,
                    task_manager,
                    agent_factory,
                    TaskStatus.TIMED_OUT,
                    f"Execution deadline of {self.timeout_seconds}s expired; worker cancellation was awaited.",
                    event_callback=event_callback,
                )

            if timed_out or deadline - time.perf_counter() <= 0:
                self._mark_deadline_expired_pending(task_manager, agent_factory, event_callback)
                break

        total_duration = round(time.perf_counter() - start_time, 3)
        summary = task_manager.get_summary()
        logger.info(
            f"ExecutionEngine finished plan in {total_duration}s. "
            f"Completed: {summary['completed']}, Failed: {summary['failed']}, Blocked: {summary['blocked']}"
        )

        return list(task_manager.results.values())

    @staticmethod
    def _emit_event(
        callback: Optional[Callable[[Dict[str, Any]], None]],
        event_type: str,
        task_id: str,
        subtask: SubTask,
        agent_id: Optional[str] = None,
        status: Optional[str] = None,
        error: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        if callback is None:
            return
        payload = {
            "event_type": event_type,
            "execution_id": task_id,
            "timestamp": utcnow_iso(),
            "entity_id": subtask.id,
            "subtask_id": subtask.id,
            "agent_id": agent_id,
            "details": {
                "role": subtask.role,
                **(details or {}),
            },
        }
        if status is not None:
            payload["details"]["status"] = status
        if error:
            payload["details"]["error"] = error
        try:
            callback(payload)
        except Exception:
            logger.warning("Execution event callback failed.")

    async def _execute_single_subtask_with_timestamp(self, **kwargs):
        result = await self._execute_single_subtask(**kwargs)
        return result, time.perf_counter()

    @staticmethod
    async def _cancel_and_wait(tasks) -> bool:
        """Cancel child tasks and await cleanup, deferring any additional parent cancellation."""
        unfinished = [task for task in tasks if not task.done()]
        for task in unfinished:
            task.cancel()
        if not unfinished:
            return False

        cleanup = asyncio.gather(*unfinished, return_exceptions=True)
        cancellation_received = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancellation_received = True
        return cancellation_received

    @staticmethod
    def _completion_time(task: asyncio.Task) -> float:
        try:
            _, completed_at = task.result()
            return completed_at
        except BaseException:
            return float("inf")

    @staticmethod
    def _ordered_results(task_manager, subtasks) -> List[TaskResult]:
        return [
            task_manager.results[subtask.id].model_copy(deep=True)
            for subtask in subtasks
            if subtask.id in task_manager.results
        ]

    def _record_finished_tasks(
        self,
        done_tasks,
        task_map,
        task_manager,
        deadline,
        agent_factory=None,
        event_callback=None,
    ) -> None:
        for task in done_tasks:
            subtask = task_map[task]
            try:
                result, completed_at = task.result()
            except asyncio.CancelledError:
                reason = "Worker task was cancelled before producing a result."
                agent = self._find_agent(agent_factory, subtask.id)
                if agent is not None:
                    agent.update_status(AgentStatus.CANCELLED)
                self._record_result_status(
                    task_manager,
                    subtask,
                    TaskStatus.CANCELLED,
                    reason,
                    agent,
                )
                self._emit_event(
                    event_callback,
                    "agent_failed",
                    task_manager.task_id,
                    subtask,
                    status="CANCELLED",
                    error=reason,
                )
            except Exception as error:
                logger.error(
                    "Worker for subtask [%s] raised an unhandled exception (%s).",
                    subtask.id,
                    type(error).__name__,
                )
                agent = self._find_agent(agent_factory, subtask.id)
                if agent is not None:
                    agent.update_status(AgentStatus.FAILED)
                failure = TaskResult(
                    subtask_id=subtask.id,
                    agent_id=getattr(agent, "agent_id", "unknown"),
                    role=subtask.role,
                    status=TaskStatus.FAILED,
                    output="",
                    error=_format_subtask_error(error, subtask.id),
                )
                task_manager.record_result(failure)
                self._emit_event(
                    event_callback,
                    "agent_failed",
                    task_manager.task_id,
                    subtask,
                    agent_id=failure.agent_id,
                    status=getattr(failure.status, "value", str(failure.status)),
                    error=failure.error,
                )
            else:
                if completed_at > deadline:
                    reason = f"Execution deadline of {self.timeout_seconds}s expired before the worker completed."
                    agent = self._find_agent(agent_factory, subtask.id)
                    if agent is not None:
                        agent.update_status(AgentStatus.TIMED_OUT)
                    self._record_result_status(
                        task_manager,
                        subtask,
                        TaskStatus.TIMED_OUT,
                        reason,
                        agent,
                    )
                    self._emit_event(
                        event_callback,
                        "agent_failed",
                        task_manager.task_id,
                        subtask,
                        status="TIMED_OUT",
                        error=reason,
                    )
                else:
                    task_manager.record_result(result)
                    event_type = "agent_completed" if result.status == TaskStatus.COMPLETED else "agent_failed"
                    self._emit_event(
                        event_callback,
                        event_type,
                        task_manager.task_id,
                        subtask,
                        agent_id=result.agent_id,
                        status=getattr(result.status, "value", str(result.status)),
                        error=result.error,
                        details={"duration_seconds": result.duration_seconds},
                    )

    @staticmethod
    def _find_agent(agent_factory, subtask_id: str):
        if agent_factory is None:
            return None
        agents = agent_factory.list_agents()
        return next(
            (
                agent for agent in agents
                if getattr(agent, "assigned_subtask_id", None) == subtask_id
            ),
            None,
        )

    def _record_terminal_tasks(
        self,
        selected_tasks,
        task_map,
        task_manager,
        agent_factory,
        status: TaskStatus,
        reason: str,
        event_callback=None,
    ) -> None:
        for task in selected_tasks:
            subtask = task_map[task]
            agents = agent_factory.list_agents()
            agent = next(
                (
                    item for item in agents
                    if getattr(item, "assigned_subtask_id", None) == subtask.id
                ),
                None,
            ) if isinstance(agents, list) else None
            if agent is not None:
                agent.update_status(
                    AgentStatus.TIMED_OUT if status == TaskStatus.TIMED_OUT else AgentStatus.CANCELLED
                )
            self._record_result_status(task_manager, subtask, status, reason, agent)
            self._emit_event(
                event_callback,
                "agent_failed",
                task_manager.task_id,
                subtask,
                agent_id=getattr(agent, "agent_id", "scheduler"),
                status=getattr(status, "value", str(status)),
                error=reason,
            )

    @staticmethod
    def _record_result_status(task_manager, subtask, status, reason, agent=None) -> None:
        diagnostic = (
            f"Specialist execution timed out [subtask {subtask.id}]: {reason}"
            if status == TaskStatus.TIMED_OUT
            else f"Specialist execution cancelled [subtask {subtask.id}]: {reason}"
        )
        task_manager.record_result(
            TaskResult(
                subtask_id=subtask.id,
                agent_id=getattr(agent, "agent_id", "scheduler"),
                role=subtask.role,
                status=status,
                output="",
                error=diagnostic,
            )
        )

    def _mark_deadline_expired_pending(self, task_manager, agent_factory, event_callback=None) -> None:
        task_manager.get_ready_subtasks()
        for subtask in task_manager.subtasks.values():
            if subtask.status == TaskStatus.PENDING:
                self._record_result_status(
                    task_manager,
                    subtask,
                    TaskStatus.TIMED_OUT,
                    f"Execution deadline of {self.timeout_seconds}s expired before the specialist could start.",
                )
                self._emit_event(
                    event_callback,
                    "agent_failed",
                    task_manager.task_id,
                    subtask,
                    status=TaskStatus.TIMED_OUT.value,
                    error="Execution deadline expired before the specialist could start.",
                )

    async def _execute_single_subtask(
        self,
        subtask: SubTask,
        task_manager: TaskManager,
        agent_factory: AgentFactory,
        message_bus: MessageBus,
        shared_context: SharedContext,
        task_id: str,
        execution_policy: ExecutionPolicy,
        retriever: Optional[Any] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> TaskResult:
        """Run a single specialist agent within concurrency limits and error isolation."""
        async with self.semaphore:
            start_time = time.perf_counter()
            agent = agent_factory.create_from_subtask(subtask, task_id=task_id)
            self._emit_event(
                event_callback,
                "agent_started",
                task_id,
                subtask,
                agent_id=agent.agent_id,
                details={"objective": subtask.objective},
            )
            if execution_policy.route_messages:
                message_bus.register_agent(
                    agent.agent_id,
                    execution_id=task_id,
                    subtask_id=subtask.id,
                )

            try:
                # Gather upstream findings from dependency subtasks
                upstream_results = (
                    task_manager.get_upstream_results(subtask.id)
                    if execution_policy.inject_upstream_results
                    else []
                )

                # Fetch any messages specifically addressed to this agent
                pending_messages = (
                    await message_bus.drain_inbox(agent.agent_id)
                    if execution_policy.route_messages
                    else []
                )
                incoming_notes = "\n".join(f"[{m.sender_id}]: {m.content}" for m in pending_messages)

                retrieved_evidence = []
                retrieval_diagnostics: List[str] = []
                if retriever is not None:
                    query = "\n".join((
                        shared_context.task_description,
                        f"Role: {subtask.role}",
                        f"Objective: {subtask.objective}",
                        subtask.instructions,
                    ))
                    try:
                        retrieved_evidence = [
                            item.to_evidence_dict()
                            for item in await retriever.retrieve(query)
                        ]
                    except Exception as error:
                        retrieval_diagnostics.append(
                            f"Retrieval unavailable for subtask {subtask.id} ({type(error).__name__}); continued without retrieved sources."
                        )
                        logger.warning(
                            "Retrieval unavailable for subtask [%s] (%s); continuing without retrieved sources.",
                            subtask.id,
                            type(error).__name__,
                        )

                context: Dict[str, Any] = {
                    "upstream_results": upstream_results,
                    "shared_notes": incoming_notes,
                    "task_description": shared_context.task_description,
                    "retrieved_evidence": retrieved_evidence,
                    "retrieval_attempted": retriever is not None,
                    "retrieval_error": retrieval_diagnostics[0] if retrieval_diagnostics else None,
                }

                # Execute specialist agent
                client = getattr(agent, "client", None)
                tracker = getattr(client, "token_tracker", None)
                call_context = (
                    tracker.call_context(
                        execution_id=task_id,
                        agent_id=agent.agent_id,
                        agent_role=agent.role,
                    )
                    if isinstance(tracker, TokenTracker)
                    else nullcontext()
                )
                with call_context:
                    response = await agent.execute(context=context)

                if execution_policy.route_messages:
                    # Broadcast findings to collaborators via message bus
                    dependent_subtask_ids = [
                        candidate.id
                        for candidate in task_manager.plan.subtasks
                        if subtask.id in candidate.dependencies
                    ]
                    for finding in response.findings:
                        finding_message = Message(
                            sender_id=agent.agent_id,
                            recipient_id="ALL",
                            task_id=task_id,
                            execution_id=task_id,
                            subtask_id=subtask.id,
                            message_type=MessageType.FINDING,
                            content=finding,
                            metadata={"target_subtask_ids": dependent_subtask_ids},
                            )
                        await message_bus.publish(finding_message)
                        await shared_context.add_communication(finding_message.model_dump(mode="json"))
                        await shared_context.add_finding(agent.agent_id, agent.role, finding)

                    # Share evidence references if any
                    if response.evidence_references:
                        evidence_message = Message(
                            sender_id=agent.agent_id,
                            recipient_id="ALL",
                            task_id=task_id,
                            execution_id=task_id,
                            subtask_id=subtask.id,
                            message_type=MessageType.EVIDENCE,
                            content=f"Evidence provided by {agent.role} for subtask {subtask.id}",
                            evidence_references=response.evidence_references,
                            metadata={"target_subtask_ids": dependent_subtask_ids},
                            )
                        await message_bus.publish(evidence_message)
                        await shared_context.add_communication(evidence_message.model_dump(mode="json"))

                duration = round(time.perf_counter() - start_time, 3)
                cited_refs = {str(reference).strip() for reference in response.evidence_references}
                cited_retrieval = [
                    {
                        **item,
                        "reference": item["source_reference"],
                        "source": "retrieved_source",
                    }
                    for item in retrieved_evidence
                    if item["chunk_id"] in cited_refs or item["source_id"] in cited_refs
                ]

                result = TaskResult(
                    subtask_id=subtask.id,
                    agent_id=agent.agent_id,
                    role=agent.role,
                    status=TaskStatus.COMPLETED,
                    output=response.content,
                    findings=response.findings,
                    claims=response.claims,
                    evidence_items=[
                        *[{
                            "reference": ref,
                            "source": "agent_reasoning",
                            "source_type": "REASONING_INFERENCE",
                        } for ref in response.evidence_references if ref not in cited_refs],
                        *cited_retrieval,
                    ],
                    retrieval_diagnostics=retrieval_diagnostics,
                    assumptions=response.assumptions,
                    unresolved_questions=response.unresolved_questions,
                    duration_seconds=duration,
                )
                return result

            except Exception as e:
                duration = round(time.perf_counter() - start_time, 3)
                logger.error(
                    "Subtask [%s] agent [%s] failed (%s).",
                    subtask.id,
                    agent.role,
                    type(e).__name__,
                )
                result = TaskResult(
                    subtask_id=subtask.id,
                    agent_id=agent.agent_id,
                    role=agent.role,
                    status=TaskStatus.FAILED,
                    output="",
                    error=_format_subtask_error(e, subtask.id),
                    duration_seconds=duration,
                )
                self._emit_event(
                    event_callback,
                    "agent_failed",
                    task_id,
                    subtask,
                    agent_id=agent.agent_id,
                    status=getattr(result.status, "value", str(result.status)),
                    error=result.error,
                    details={"duration_seconds": duration},
                )
                return result

