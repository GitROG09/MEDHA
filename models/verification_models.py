import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import Field, computed_field, field_validator, model_validator

from models.schemas import BaseSchema, ClaimKind, ClaimStatus, EvidenceSourceType, VerificationDecision
from models.execution_policy import VerificationStrategy
from utils.helpers import generate_id, utcnow_iso

_RECORD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class Evidence(BaseSchema):
    """An individual piece of supporting evidence stored in the Evidence Ledger."""

    evidence_id: str = Field(default_factory=lambda: generate_id("ev"))
    source_type: EvidenceSourceType = EvidenceSourceType.DOMAIN_KNOWLEDGE
    source_reference: str = Field(description="User prompt snippet, retrieval citation, or standard reference")
    supporting_content: str = Field(description="Content of the evidence")
    originating_agent: str = Field(description="ID or role of agent providing evidence")
    associated_claim_ids: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utcnow_iso)
    provenance_verified: bool = Field(
        default=False,
        description="Set only by a trusted ingestion path after validating source provenance.",
    )

    # Provenance and artifact metadata
    artifact_type: Optional[str] = Field(
        default=None,
        description="Type of artifact: benchmark_report, log_file, api_response, doc, code_file, etc.",
    )
    source_identifier: Optional[str] = Field(
        default=None,
        description="Inspectable URI, file path, tool execution ID, or external source ID",
    )
    retrieval_timestamp: Optional[str] = Field(
        default=None,
        description="ISO timestamp when the artifact was retrieved or uploaded",
    )
    evidence_location: Optional[str] = Field(
        default=None,
        description="Location within evidence: line range, section, JSON path, or offset",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured provenance metadata",
    )

    @field_validator("evidence_id")
    @classmethod
    def validate_evidence_id(cls, value: str) -> str:
        if not _RECORD_ID.fullmatch(value):
            raise ValueError("Evidence IDs must be non-empty stable identifiers.")
        return value

    @field_validator("associated_claim_ids")
    @classmethod
    def validate_associated_claim_ids(cls, values: List[str]) -> List[str]:
        if any(not _RECORD_ID.fullmatch(value) for value in values):
            raise ValueError("Associated claim IDs must be valid claim identifiers.")
        return list(dict.fromkeys(values))

    @property
    def is_user_assertion(self) -> bool:
        """Indicate whether this is an unverified user statement or prompt assertion."""
        return self.source_type in (
            EvidenceSourceType.USER_INPUT,
            EvidenceSourceType.USER_ASSERTION,
        )

    @property
    def is_external(self) -> bool:
        """Indicate whether this evidence is a verifiable external artifact rather than an assertion or model reasoning.

        Strict Provenance Rules (including a trusted ingestion-path provenance marker):
        - USER_PROVIDED_ARTIFACT: Qualifies IF it has supporting content AND an inspectable source reference,
          source identifier, or artifact type (e.g. uploaded benchmark report, schema, log file).
        - TOOL_RETRIEVED: Qualifies IF it has supporting content AND a traceable source reference or identifier.
        - BENCHMARK_DATA: Qualifies IF it has supporting content AND a benchmark source reference or identifier.

        Plain user statements (USER_INPUT, USER_ASSERTION) and model inferences
        (REASONING_INFERENCE, DOMAIN_KNOWLEDGE) do NOT qualify as external evidence.
        """
        if not self.provenance_verified:
            return False

        if self.source_type in (
            EvidenceSourceType.USER_INPUT,
            EvidenceSourceType.USER_ASSERTION,
            EvidenceSourceType.REASONING_INFERENCE,
            EvidenceSourceType.DOMAIN_KNOWLEDGE,
        ):
            return False

        if not self.supporting_content or not self.supporting_content.strip():
            return False

        if self.source_type == EvidenceSourceType.USER_PROVIDED_ARTIFACT:
            return bool(
                (self.source_reference and self.source_reference.strip())
                or (self.source_identifier and self.source_identifier.strip())
            )

        if self.source_type in (
            EvidenceSourceType.TOOL_RETRIEVED,
            EvidenceSourceType.BENCHMARK_DATA,
        ):
            return bool(
                (self.source_reference and self.source_reference.strip())
                or (self.source_identifier and self.source_identifier.strip())
            )

        return False

    @computed_field
    @property
    def externally_verifiable(self) -> bool:
        """Whether the evidence has traceable, non-agent provenance."""
        return self.is_external


class Claim(BaseSchema):
    """A factual or analytical assertion extracted from agent outputs for verification."""

    claim_id: str = Field(default_factory=lambda: generate_id("claim"))
    claim_text: str = Field(description="The concrete assertion being evaluated")
    originating_agent: str = Field(description="Agent ID that made the claim")
    originating_role: str = Field(default="", description="Role of the agent that made the claim")
    task_id: str = Field(default="")
    subtask_id: str = Field(default="")
    claim_kind: ClaimKind = ClaimKind.FACTUAL_ASSERTION
    source_provenance: List[Dict[str, str]] = Field(default_factory=list)
    is_deliberation_proposal: bool = Field(
        default=False,
        description="Introduced during deliberation; review status determines whether it is supported.",
    )
    superseded_by_claim_id: Optional[str] = None
    withdrawn: bool = False
    evidence_references: List[str] = Field(default_factory=list, description="IDs of evidence supporting this claim")
    unverified_evidence_references: List[str] = Field(
        default_factory=list,
        description="References mentioned by agents that are not registered or validated evidence.",
    )
    supporting_reasoning: str = Field(default="", description="Logical rationale provided by the agent")
    assumptions: List[str] = Field(default_factory=list, description="Assumptions this claim relies on")
    uncertainty_notes: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    status: ClaimStatus = Field(default=ClaimStatus.PENDING)
    reviewer_feedback: Optional[str] = None
    verification_history: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)

    @field_validator("claim_id")
    @classmethod
    def validate_claim_id(cls, value: str) -> str:
        if not _RECORD_ID.fullmatch(value):
            raise ValueError("Claim IDs must be non-empty stable identifiers.")
        return value

    @field_validator("superseded_by_claim_id")
    @classmethod
    def validate_superseded_claim_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _RECORD_ID.fullmatch(value):
            raise ValueError("Superseding claim IDs must be valid claim identifiers.")
        return value

    @field_validator("evidence_references")
    @classmethod
    def validate_evidence_references(cls, values: List[str]) -> List[str]:
        if any(not _RECORD_ID.fullmatch(value) for value in values):
            raise ValueError("Evidence references must be stable evidence identifiers.")
        return list(dict.fromkeys(values))

    @field_validator("unverified_evidence_references")
    @classmethod
    def normalize_unverified_references(cls, values: List[str]) -> List[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class ClaimEvaluationSchema(BaseSchema):
    """Pydantic schema for individual claim evaluation by Reviewer."""

    claim_id: str
    decision: VerificationDecision
    reasoning: str = Field(min_length=1, description="Adversarial scrutiny of the claim and supporting rationale")
    critique: str = Field(default="", description="Specific flaws, fallacies, or unsubstantiated extrapolations")
    suggested_fix: Optional[str] = Field(default=None, description="Actionable instructions for targeted repair")
    uncertainty_notes: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_supported_by_evidence: bool = Field(default=False, description="Is the claim directly backed by valid evidence or logic?")
    is_evidence_relevant: bool = Field(default=False, description="Is the cited evidence directly applicable?")
    has_contradictions: bool = Field(default=False, description="Does this claim conflict with known facts or other verified claims?")
    assumptions_presented_as_facts: bool = Field(default=False, description="Are unverified assumptions framed as certain truth?")
    logically_valid: bool = Field(default=False, description="Is the internal deduction logically sound?")


class BatchReviewSchema(BaseSchema):
    """Pydantic schema for batched claim reviews."""

    reviews: List[ClaimEvaluationSchema] = Field(
        default_factory=list,
        description="List containing exactly one evaluation for each requested claim ID",
    )


class ReviewFeedback(BaseSchema):
    """Structured evaluation returned by the Adversarial Reviewer for a claim."""

    review_id: str = Field(default_factory=lambda: generate_id("rev"))
    claim_id: str
    decision: VerificationDecision
    reasoning: str = Field(description="Adversarial evaluation rationale")
    critique: str = Field(default="", description="Specific flaws, fallacies, or unsubstantiated points identified")
    suggested_fix: Optional[str] = Field(default=None, description="Guidance for targeted repair")
    uncertainty_notes: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_supported_by_evidence: bool = Field(default=False)
    is_evidence_relevant: bool = Field(default=False)
    has_contradictions: bool = Field(default=False)
    assumptions_presented_as_facts: bool = Field(default=False)
    logically_valid: bool = Field(default=False)
    llm_decision: Optional[VerificationDecision] = None
    deterministic_check_ids: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utcnow_iso)


class DeterministicCheckResult(BaseSchema):
    """Rule-based check recorded separately from an LLM review verdict."""

    check_id: str = Field(default_factory=lambda: generate_id("check"))
    claim_id: str
    checker: str
    outcome: Literal["PASS", "FLAG", "NOT_APPLICABLE"]
    findings: List[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utcnow_iso)


class RepairAttempt(BaseSchema):
    """Auditable record of one targeted repair request and its outcome."""

    repair_id: str = Field(default_factory=lambda: generate_id("rep"))
    attempt_number: int = Field(gt=0)
    max_attempts: int = Field(default=1, gt=0)
    claim_id: str
    agent_id: str
    role: str
    original_claim_text: str
    rejection_reason: str
    original_decision: VerificationDecision = VerificationDecision.REQUEST_REVISION
    evidence_references: List[str] = Field(default_factory=list)
    revised_claim_text: Optional[str] = None
    additional_reasoning: str = ""
    new_evidence_references: List[str] = Field(default_factory=list)
    introduced_claim_ids: List[str] = Field(default_factory=list)
    outcome: Literal["IN_PROGRESS", "REVIEW_PENDING", "REVIEWED", "REJECTED_OUTPUT", "FAILED"] = "IN_PROGRESS"
    failure_reason: Optional[str] = None
    rereview_decisions: List[ReviewFeedback] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.NEEDS_REVISION
    timestamp: str = Field(default_factory=utcnow_iso)

    @field_validator("repair_id", "claim_id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not _RECORD_ID.fullmatch(value):
            raise ValueError("Repair and claim IDs must be stable identifiers.")
        return value

    @field_validator("evidence_references", "new_evidence_references", "introduced_claim_ids")
    @classmethod
    def validate_references(cls, values: List[str]) -> List[str]:
        if any(not _RECORD_ID.fullmatch(value) for value in values):
            raise ValueError("Repair references must be stable identifiers.")
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def validate_attempt_limit(self):
        if self.attempt_number > self.max_attempts:
            raise ValueError("Repair attempt cannot exceed its configured limit.")
        return self


class RepairSummary(BaseSchema):
    eligible_claims: int = 0
    attempts: int = 0
    successful_corrections: int = 0
    rejected_outputs: int = 0
    needs_revision: int = 0
    unrepaired_claims: int = 0
    provider_requests: Optional[int] = 0
    reported_tokens: Optional[int] = None
    token_usage_source: str = "unavailable"


class VerificationReport(BaseSchema):
    """Comprehensive summary of the claim verification and repair lifecycle."""

    total_claims: int = 0
    accepted_claims: List[Claim] = Field(default_factory=list)
    rejected_claims: List[Claim] = Field(default_factory=list)
    needs_revision_claims: List[Claim] = Field(default_factory=list)
    unverifiable_claims: List[Claim] = Field(default_factory=list)
    unreviewed_claims: List[Claim] = Field(default_factory=list)  # Claims never audited due to interruption
    review_decisions: List[ReviewFeedback] = Field(default_factory=list)
    deterministic_checks: List[DeterministicCheckResult] = Field(default_factory=list)
    repair_history: List[RepairAttempt] = Field(default_factory=list)
    repair_summary: Optional[RepairSummary] = None
    support_rate: Optional[float] = None  # Percentage over reviewed claims; None when no claims were reviewed
    unsupported_rate: Optional[float] = None  # Percentage over reviewed claims; None when no claims were reviewed
    repair_success_rate: float = 0.0  # Percentage: 0.0 to 100.0
    summary_message: Optional[str] = None
    verification_strategy: Optional[VerificationStrategy] = None

    @computed_field
    @property
    def accepted_count(self) -> int:
        return len(self.accepted_claims)

    @computed_field
    @property
    def rejected_count(self) -> int:
        return len(self.rejected_claims)

    @computed_field
    @property
    def needs_revision_count(self) -> int:
        return len(self.needs_revision_claims)

    @computed_field
    @property
    def unverifiable_count(self) -> int:
        return len(self.unverifiable_claims)

    @computed_field
    @property
    def unreviewed_count(self) -> int:
        return len(self.unreviewed_claims)

    @computed_field
    @property
    def reviewed_claim_count(self) -> int:
        return (
            self.accepted_count
            + self.rejected_count
            + self.needs_revision_count
            + self.unverifiable_count
        )
