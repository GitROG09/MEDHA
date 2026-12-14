from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from models.schemas import BaseSchema
from utils.helpers import generate_id, utcnow_iso


class ProviderCallStatus(str, Enum):
    IN_PROGRESS = "IN_PROGRESS"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"
    CANCELLED = "CANCELLED"


class AccountingContext(BaseSchema):
    """Optional non-benchmark-specific attribution for a bounded accounting scope."""

    experiment_id: Optional[str] = None
    task_block_id: Optional[str] = None
    trial_id: Optional[str] = None
    treatment_id: Optional[str] = None
    execution_id: Optional[str] = None
    scope_kind: Optional[str] = None


class ProviderCallRecord(BaseSchema):
    """Auditable metadata for one provider transport attempt; excludes request/response content."""

    call_id: str = Field(default_factory=lambda: generate_id("call"))
    experiment_id: Optional[str] = None
    task_block_id: Optional[str] = None
    trial_id: Optional[str] = None
    treatment_id: Optional[str] = None
    execution_id: Optional[str] = None
    attempt_number: int
    retry_number: int = 0
    max_retry_attempts: Optional[int] = None
    is_fallback: bool = False
    operator_model_version: Optional[str] = None
    model_version_source: str = "unavailable"
    response_model: Optional[str] = None
    model_identifier_policy: str = "provider_may_resolve_mutable_alias"
    stage: Optional[str] = None
    agent_id: Optional[str] = None
    agent_role: Optional[str] = None
    provider: str
    model: Optional[str] = None
    model_version: Optional[str] = None
    temperature: Optional[float] = None
    timeout_seconds: Optional[float] = None
    timeout_source: str = "unavailable"
    request_timestamp: str = Field(default_factory=utcnow_iso)
    duration_seconds: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_usage_source: Literal["provider_reported", "estimated", "unavailable"] = "unavailable"
    status: ProviderCallStatus = ProviderCallStatus.IN_PROGRESS
    error_category: Optional[str] = None
    http_status_code: Optional[int] = None
    provider_error_code: Optional[str] = None
    retry_classification: Optional[Literal["RETRYABLE", "NON_RETRYABLE", "NOT_APPLICABLE"]] = None
    sanitized_error: Optional[str] = None


class AccountingSnapshot(BaseSchema):
    """Bounded provider request snapshot for one execution stage."""

    context: AccountingContext
    duration_seconds: float
    provider_calls: List[ProviderCallRecord] = Field(default_factory=list)
    dropped_provider_call_records: int = 0