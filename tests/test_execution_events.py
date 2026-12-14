import pytest
from pydantic import ValidationError

from models.execution_events import ExecutionEvent, ExecutionEventType


def test_execution_event_serializes_structured_identity_and_timestamp():
    event = ExecutionEvent(
        execution_id="exec_example",
        sequence=3,
        event_type=ExecutionEventType.AGENT_STARTED,
        entity_id="T1",
        agent_id="agent_example",
        subtask_id="T1",
        details={"role": "Analyst"},
    )

    payload = event.model_dump(mode="json")
    assert payload["execution_id"] == "exec_example"
    assert payload["sequence"] == 3
    assert payload["event_type"] == "agent_started"
    assert payload["timestamp"]
    assert payload["agent_id"] == "agent_example"
    assert payload["details"] == {"role": "Analyst"}


def test_execution_event_rejects_unknown_event_types():
    with pytest.raises(ValidationError):
        ExecutionEvent(execution_id="exec_example", event_type="invented_progress")
