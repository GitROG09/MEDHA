from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config import settings
from models.execution_policy import ExecutionMode
from models.execution_policy import get_execution_mode_profile


ProviderName = Literal["groq", "gemini", "groq_gemini"]


class ExecutionSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=20_000)
    provider: Optional[ProviderName] = None
    source_urls: List[str] = Field(default_factory=list, max_length=10)
    max_specialists: Optional[int] = Field(default=None, ge=1)
    execution_mode: Optional[ExecutionMode] = None

    @model_validator(mode="after")
    def validate_specialist_limit(self):
        if self.max_specialists is None:
            return self
        mode = self.execution_mode or settings.MEDHA_EXECUTION_MODE
        limit = get_execution_mode_profile(mode).max_specialists
        if self.max_specialists > limit:
            raise ValueError(
                "max_specialists exceeds the selected execution mode limit"
            )
        return self

    @field_validator("task")
    @classmethod
    def normalize_task(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("task cannot be blank")
        return value

    @field_validator("source_urls")
    @classmethod
    def validate_source_urls(cls, values: List[str]) -> List[str]:
        normalized = []
        for value in values:
            value = value.strip()
            parsed = urlsplit(value)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("source URLs must be credential-free HTTPS URLs without query strings")
            if value not in normalized:
                normalized.append(value)
        return normalized

class ExecutionAccepted(BaseModel):
    execution_id: str
    status: str
    created_at: str
    task: str
    status_url: str
    events_url: str


class ExecutionSummary(BaseModel):
    execution_id: str
    task: str
    status: str
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    specialist_count: Optional[int] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    execution_mode: Optional[str] = None
    request_count: Optional[int] = None
    retry_count: Optional[int] = None
    claim_support_rate: Optional[float] = None
    token_usage: Optional[int] = None
    token_usage_source: Literal[
        "provider_reported", "partially_reported", "estimated", "unavailable"
    ] = "unavailable"
    source: Literal["live", "persisted"] = "live"
    execution_kind: Literal["single_pass", "multi_agent", "baseline"] = "single_pass"
    unavailable_fields: List[str] = Field(default_factory=list)


class ExecutionStatusResponse(BaseModel):
    execution_id: str
    status: str
    duration_seconds: Optional[float] = None
    source: Literal["live", "persisted"] = "live"
    error: Optional[str] = None


class ExecutionDetailResponse(ExecutionSummary):
    final_answer: Optional[str] = None
    synthesis_audit: Optional[Dict[str, Any]] = None
    task_plan: Optional[Dict[str, Any]] = None
    task_results: Optional[List[Dict[str, Any]]] = None
    generated_agents: Optional[List[Dict[str, Any]]] = None
    message_history: Optional[List[Dict[str, Any]]] = None
    claims: Optional[List[Dict[str, Any]]] = None
    evidence: Optional[List[Dict[str, Any]]] = None
    review_decisions: Optional[List[Dict[str, Any]]] = None
    repair_history: Optional[List[Dict[str, Any]]] = None
    verification_report: Optional[Dict[str, Any]] = None
    workflow_stages: Optional[List[Dict[str, Any]]] = None
    unresolved_questions: Optional[List[str]] = None
    error: Optional[str] = None
    events: List[Dict[str, Any]] = Field(default_factory=list)


class ExecutionPage(BaseModel):
    items: List[ExecutionSummary]
    total: int
    limit: int
    offset: int


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    providers: List[Dict[str, Any]]


class SettingsResponse(BaseModel):
    version: str
    default_provider: str
    execution_mode: ExecutionMode
    max_specialists_per_execution: int
    max_concurrency: int
    max_repair_iterations: int
    effective_repair_iterations: int
    execution_timeout_seconds: float
    max_input_tokens_per_task: int
    max_output_tokens_per_call: int
    max_total_tokens_per_task: int
    zero_cost_policy_enabled: bool
    storage_mode: str
    logging_level: str
    providers: List[Dict[str, Any]]
    token_usage_available: bool = True


class VerificationResponse(BaseModel):
    execution_id: str
    available: bool
    unavailable_fields: List[str] = Field(default_factory=list)
    claims: Optional[List[Dict[str, Any]]] = None
    evidence: Optional[List[Dict[str, Any]]] = None
    review_decisions: Optional[List[Dict[str, Any]]] = None
    repair_history: Optional[List[Dict[str, Any]]] = None
    verification_report: Optional[Dict[str, Any]] = None


class BenchmarkReportItem(BaseModel):
    name: str
    report: Dict[str, Any]


class BenchmarkReportsResponse(BaseModel):
    available: bool
    reports: List[BenchmarkReportItem] = Field(default_factory=list)
    message: Optional[str] = None
