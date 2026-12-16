from enum import Enum
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from utils.helpers import utcnow_iso
from utils.logger import get_logger

logger = get_logger("workflow")


class WorkflowState(str, Enum):
    """Lifecycle stages of the MEDHA end-to-end multi-agent execution."""

    INITIALIZED = "INITIALIZED"
    PLANNING = "PLANNING"
    EXECUTING_SUBTASKS = "EXECUTING_SUBTASKS"
    DELIBERATING = "DELIBERATING"
    EXTRACTING_CLAIMS = "EXTRACTING_CLAIMS"
    AUDITING_CLAIMS = "AUDITING_CLAIMS"
    REPAIRING_CLAIMS = "REPAIRING_CLAIMS"
    SYNTHESIZING = "SYNTHESIZING"
    COMPLETED = "COMPLETED"
    SUCCESS = "SUCCESS"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StageRecord(BaseModel):
    """Record of an individual workflow stage transition."""

    stage: WorkflowState
    start_time: str = Field(default_factory=utcnow_iso)
    end_time: Optional[str] = None
    duration_seconds: Optional[float] = None
    status: str = "IN_PROGRESS"
    details: Dict[str, Any] = Field(default_factory=dict)


class WorkflowTracker:
    """Tracks and validates transitions through the MEDHA lifecycle stages."""

    _TRANSITIONS = {
        WorkflowState.INITIALIZED: {WorkflowState.PLANNING},
        WorkflowState.PLANNING: {WorkflowState.EXECUTING_SUBTASKS},
        WorkflowState.EXECUTING_SUBTASKS: {
            WorkflowState.DELIBERATING,
            WorkflowState.EXTRACTING_CLAIMS,
        },
        WorkflowState.DELIBERATING: {WorkflowState.EXTRACTING_CLAIMS},
        WorkflowState.EXTRACTING_CLAIMS: {
            WorkflowState.AUDITING_CLAIMS,
            WorkflowState.SYNTHESIZING,
        },
        WorkflowState.AUDITING_CLAIMS: {
            WorkflowState.REPAIRING_CLAIMS,
            WorkflowState.SYNTHESIZING,
        },
        WorkflowState.REPAIRING_CLAIMS: {WorkflowState.SYNTHESIZING},
        WorkflowState.SYNTHESIZING: {
            WorkflowState.COMPLETED,
            WorkflowState.SUCCESS,
            WorkflowState.PARTIAL_FAILURE,
        },
    }
    _TERMINAL_STATES = {
        WorkflowState.COMPLETED,
        WorkflowState.SUCCESS,
        WorkflowState.PARTIAL_FAILURE,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    }

    def __init__(self, execution_id: str):
        self.execution_id = execution_id
        self.current_state = WorkflowState.INITIALIZED
        self.stage_history: List[StageRecord] = []
        self._current_stage_record: Optional[StageRecord] = None
        self._stage_start_perf: float = time.perf_counter()

    @property
    def is_terminal(self) -> bool:
        return self.current_state in self._TERMINAL_STATES

    def transition_to(self, new_state: WorkflowState, details: Optional[Dict[str, Any]] = None) -> None:
        """Mark completion of previous stage and transition to new stage."""
        new_state = WorkflowState(new_state)
        if new_state not in self._TRANSITIONS.get(self.current_state, set()):
            raise RuntimeError(
                f"Invalid workflow transition for {self.execution_id}: "
                f"{self.current_state.value} -> {new_state.value}."
            )
        now_perf = time.perf_counter()

        if self._current_stage_record:
            self._current_stage_record.end_time = utcnow_iso()
            self._current_stage_record.duration_seconds = round(now_perf - self._stage_start_perf, 3)
            self._current_stage_record.status = "COMPLETED"

        self.current_state = new_state
        self._stage_start_perf = now_perf

        self._current_stage_record = StageRecord(
            stage=new_state,
            details=details or {},
        )
        self.stage_history.append(self._current_stage_record)
        if new_state in self._TERMINAL_STATES:
            self._close_current_stage("COMPLETED")
        logger.info(f"Workflow [{self.execution_id}] -> {new_state}")

    def fail(self, error_message: str) -> None:
        """Mark workflow as failed."""
        if self.current_state in self._TERMINAL_STATES:
            raise RuntimeError(
                f"Cannot fail terminal workflow {self.execution_id} in {self.current_state.value}."
            )
        self._close_current_stage("FAILED", {"error": error_message})
        self.current_state = WorkflowState.FAILED
        logger.error(f"Workflow [{self.execution_id}] FAILED: {error_message}")

    def cancel(self, reason: str) -> None:
        """Mark the active workflow stage cancelled without reporting it as a failure."""
        if self.current_state == WorkflowState.CANCELLED:
            return
        if self.current_state in self._TERMINAL_STATES:
            raise RuntimeError(
                f"Cannot cancel terminal workflow {self.execution_id} in {self.current_state.value}."
            )
        self._close_current_stage("CANCELLED", {"cancellation_reason": reason})
        self.current_state = WorkflowState.CANCELLED
        logger.warning(f"Workflow [{self.execution_id}] CANCELLED: {reason}")

    def _close_current_stage(self, status: str, details: Optional[Dict[str, Any]] = None) -> None:
        now_perf = time.perf_counter()
        if self._current_stage_record:
            self._current_stage_record.end_time = utcnow_iso()
            self._current_stage_record.duration_seconds = round(now_perf - self._stage_start_perf, 3)
            self._current_stage_record.status = status
            self._current_stage_record.details.update(details or {})

    def get_summary(self) -> List[Dict[str, Any]]:
        """Return history of all completed stages."""
        return [record.model_dump() for record in self.stage_history]

