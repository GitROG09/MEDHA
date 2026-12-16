import pytest

from core.workflow import WorkflowState, WorkflowTracker
from utils.logger import ExecutionRecord


def test_workflow_accepts_mode_specific_happy_paths_and_closes_terminal_stage():
    tracker = WorkflowTracker("exec_lite")
    tracker.transition_to(WorkflowState.PLANNING)
    tracker.transition_to(WorkflowState.EXECUTING_SUBTASKS)
    tracker.transition_to(WorkflowState.EXTRACTING_CLAIMS)
    tracker.transition_to(WorkflowState.AUDITING_CLAIMS)
    tracker.transition_to(WorkflowState.SYNTHESIZING)
    tracker.transition_to(WorkflowState.SUCCESS)

    assert tracker.current_state == WorkflowState.SUCCESS
    assert tracker.is_terminal
    assert tracker.stage_history[-1].status == "COMPLETED"
    assert tracker.stage_history[-1].end_time is not None

    advanced = WorkflowTracker("exec_advanced")
    advanced.transition_to(WorkflowState.PLANNING)
    advanced.transition_to(WorkflowState.EXECUTING_SUBTASKS)
    advanced.transition_to(WorkflowState.DELIBERATING)
    advanced.transition_to(WorkflowState.EXTRACTING_CLAIMS)
    advanced.transition_to(WorkflowState.AUDITING_CLAIMS)
    advanced.transition_to(WorkflowState.REPAIRING_CLAIMS)
    advanced.transition_to(WorkflowState.SYNTHESIZING)
    advanced.transition_to(WorkflowState.PARTIAL_FAILURE)
    assert advanced.current_state == WorkflowState.PARTIAL_FAILURE


@pytest.mark.parametrize(
    ("initial_transitions", "target"),
    [
        ([], WorkflowState.SUCCESS),
        ([WorkflowState.PLANNING], WorkflowState.SYNTHESIZING),
        (
            [WorkflowState.PLANNING, WorkflowState.EXECUTING_SUBTASKS],
            WorkflowState.REPAIRING_CLAIMS,
        ),
    ],
)
def test_workflow_rejects_invalid_transitions(initial_transitions, target):
    tracker = WorkflowTracker("exec_invalid")
    for state in initial_transitions:
        tracker.transition_to(state)

    with pytest.raises(RuntimeError, match="Invalid workflow transition"):
        tracker.transition_to(target)


def test_workflow_cancellation_is_idempotent_and_terminal_states_cannot_be_overwritten():
    tracker = WorkflowTracker("exec_cancelled")
    tracker.transition_to(WorkflowState.PLANNING)
    tracker.cancel("User requested cancellation.")
    tracker.cancel("Repeated cancellation.")

    assert tracker.current_state == WorkflowState.CANCELLED
    assert len(tracker.stage_history) == 1
    assert tracker.stage_history[0].status == "CANCELLED"
    assert tracker.stage_history[0].end_time is not None
    with pytest.raises(RuntimeError, match="Cannot fail terminal workflow"):
        tracker.fail("Late failure.")

    completed = WorkflowTracker("exec_success")
    for state in (
        WorkflowState.PLANNING,
        WorkflowState.EXECUTING_SUBTASKS,
        WorkflowState.EXTRACTING_CLAIMS,
        WorkflowState.SYNTHESIZING,
        WorkflowState.SUCCESS,
    ):
        completed.transition_to(state)
    with pytest.raises(RuntimeError, match="Cannot cancel terminal workflow"):
        completed.cancel("Late cancellation.")


def test_execution_record_terminal_status_cannot_be_replaced():
    record = ExecutionRecord("exec_record", "Terminal record test")
    record.finish("SUCCESS")
    finished_at = record.end_time
    record.finish("SUCCESS")

    with pytest.raises(RuntimeError, match="Cannot change terminal execution status"):
        record.finish("FAILED")

    assert record.status == "SUCCESS"
    assert record.end_time == finished_at
