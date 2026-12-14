from enum import Enum
from typing import Any, Dict, Optional

from pydantic import Field

from models.schemas import BaseSchema
from utils.helpers import generate_id, utcnow_iso


class ExecutionEventType(str, Enum):
    EXECUTION_QUEUED = "execution_queued"
    EXECUTION_STARTED = "execution_started"
    GENERATION_STARTED = "generation_started"
    GENERATION_COMPLETED = "generation_completed"
    PLANNING_STARTED = "planning_started"
    PLANNING_COMPLETED = "planning_completed"
    SUBTASK_QUEUED = "subtask_queued"
    SUBTASK_READY = "subtask_ready"
    SUBTASK_BLOCKED = "subtask_blocked"
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    AGENT_FAILED = "agent_failed"
    MESSAGE_SENT = "message_sent"
    CLAIM_EXTRACTION_STARTED = "claim_extraction_started"
    CLAIM_EXTRACTION_COMPLETED = "claim_extraction_completed"
    REVIEW_STARTED = "review_started"
    REVIEW_COMPLETED = "review_completed"
    REPAIR_STARTED = "repair_started"
    REPAIR_COMPLETED = "repair_completed"
    SYNTHESIS_STARTED = "synthesis_started"
    SYNTHESIS_COMPLETED = "synthesis_completed"
    EXECUTION_COMPLETED = "execution_completed"
    EXECUTION_FAILED = "execution_failed"
    EXECUTION_CANCELLED = "execution_cancelled"


class ExecutionEvent(BaseSchema):
    event_id: str = Field(default_factory=lambda: generate_id("event"))
    execution_id: str
    sequence: int = 0
    event_type: ExecutionEventType
    timestamp: str = Field(default_factory=utcnow_iso)
    entity_id: Optional[str] = None
    agent_id: Optional[str] = None
    subtask_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
