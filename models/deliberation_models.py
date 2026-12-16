from enum import Enum
import re
from typing import Dict, List, Literal, Optional

from pydantic import Field, field_validator, model_validator

from models.schemas import BaseSchema
from models.provider_call import ProviderCallStatus
from utils.helpers import generate_id, utcnow_iso


class DeliberationTriggerType(str, Enum):
    """Deterministic reasons for opening a bounded agent exchange."""

    CONFLICTING_CLAIMS = "CONFLICTING_CLAIMS"
    UNSUPPORTED_EMPIRICAL_CLAIM = "UNSUPPORTED_EMPIRICAL_CLAIM"
    UNSUPPORTED_ASSUMPTION = "UNSUPPORTED_ASSUMPTION"
    CRITICAL_UNRESOLVED_QUESTION = "CRITICAL_UNRESOLVED_QUESTION"
    DEPENDENCY_INFORMATION_GAP = "DEPENDENCY_INFORMATION_GAP"
    DEPENDENCY_INCONSISTENCY = "DEPENDENCY_INCONSISTENCY"
    EVIDENCE_INTERPRETATION_CONFLICT = "EVIDENCE_INTERPRETATION_CONFLICT"
    UNSUPPORTED_MATERIAL_CLAIM = "UNSUPPORTED_MATERIAL_CLAIM"
    MATERIAL_UNCERTAINTY = "MATERIAL_UNCERTAINTY"
    REVIEWER_DISAGREEMENT = "REVIEWER_DISAGREEMENT"


class DeliberationPriority(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DeliberationResponseType(str, Enum):
    """Allowed response intents; none changes claim verification status."""

    CLARIFICATION = "CLARIFICATION"
    EVIDENCE_RESPONSE = "EVIDENCE_RESPONSE"
    AGREEMENT = "AGREEMENT"
    DISAGREEMENT = "DISAGREEMENT"
    HANDOFF = "HANDOFF"


class DeliberationMessageType(str, Enum):
    CLAIM_PRESENTATION = "CLAIM_PRESENTATION"
    CHALLENGE = "CHALLENGE"
    RESPONSE = "RESPONSE"
    COUNTERARGUMENT = "COUNTERARGUMENT"
    CLARIFICATION = "CLARIFICATION"
    CONCESSION = "CONCESSION"
    CLAIM_WITHDRAWAL = "CLAIM_WITHDRAWAL"
    UNRESOLVED_OBJECTION = "UNRESOLVED_OBJECTION"
    DISCUSSION_SUMMARY = "DISCUSSION_SUMMARY"


class ChallengeCategory(str, Enum):
    UNSUPPORTED_CLAIM = "UNSUPPORTED_CLAIM"
    CONTRADICTORY_EVIDENCE = "CONTRADICTORY_EVIDENCE"
    LOGICAL_INCONSISTENCY = "LOGICAL_INCONSISTENCY"
    MISSING_ASSUMPTIONS = "MISSING_ASSUMPTIONS"
    OVERSTATED_CONCLUSION = "OVERSTATED_CONCLUSION"
    DEPENDENCY_INCONSISTENCY = "DEPENDENCY_INCONSISTENCY"
    UNCERTAINTY_NOT_ACKNOWLEDGED = "UNCERTAINTY_NOT_ACKNOWLEDGED"
    ALTERNATIVE_INTERPRETATION = "ALTERNATIVE_INTERPRETATION"


class DeliberationResponseOutcome(str, Enum):
    DEFENDED = "DEFENDED"
    QUALIFIED = "QUALIFIED"
    CORRECTED = "CORRECTED"
    CONCEDED = "CONCEDED"
    WITHDRAWN = "WITHDRAWN"
    UNRESOLVED = "UNRESOLVED"


class DeliberationMessageOrigin(str, Enum):
    SPECIALIST_OUTPUT = "SPECIALIST_OUTPUT"
    DETERMINISTIC_COORDINATOR = "DETERMINISTIC_COORDINATOR"
    PROVIDER_RESPONSE = "PROVIDER_RESPONSE"


class DiscussionOutcomeStatus(str, Enum):
    RESOLVED = "RESOLVED"
    PARTIALLY_RESOLVED = "PARTIALLY_RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    WITHDRAWN = "WITHDRAWN"
    INTERRUPTED = "INTERRUPTED"


_RECORD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
def is_specific_challenge(reason: str) -> bool:
    """Check only that a message has text; semantic assessment occurs separately."""
    return bool(reason.strip()) and any(character.isalnum() for character in reason)


class DeliberationMessage(BaseSchema):
    """A bus message's structured discussion record, not evidence."""

    message_id: str
    execution_id: str
    deliberation_id: str
    round_number: int = Field(ge=1)
    sequence: int = Field(ge=1)
    sender_agent_id: str
    recipient_agent_id: str
    message_type: DeliberationMessageType
    origin: DeliberationMessageOrigin = DeliberationMessageOrigin.PROVIDER_RESPONSE
    related_claim_ids: List[str] = Field(default_factory=list)
    registered_claim_ids: List[str] = Field(default_factory=list)
    related_evidence_ids: List[str] = Field(default_factory=list)
    unverified_evidence_references: List[str] = Field(default_factory=list)
    content: str = Field(min_length=1)
    response_to_message_id: Optional[str] = None
    challenge_category: Optional[ChallengeCategory] = None
    specific_issue: Optional[str] = None
    response_outcome: Optional[DeliberationResponseOutcome] = None
    peer_objection_attempt_id: Optional[str] = None
    peer_objection: Optional[str] = None
    assessment_decision: Optional[Literal["VALID", "INVALID", "UNCERTAIN"]] = None
    assessor_agent_id: Optional[str] = None
    assessment_reason: Optional[str] = None
    assessment_duplicate_of: Optional[str] = None
    assessment_context_omissions: List[str] = Field(default_factory=list)
    challenge_context_omissions: List[str] = Field(default_factory=list)
    evidence_selection_decisions: List[Dict[str, str]] = Field(default_factory=list)
    challenge_diagnostic: Optional[str] = None
    timestamp: str = Field(default_factory=utcnow_iso)

    @field_validator(
        "message_id", "execution_id", "deliberation_id", "sender_agent_id",
        "recipient_agent_id", "response_to_message_id",
    )
    @classmethod
    def valid_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _RECORD_ID.fullmatch(value):
            raise ValueError("Invalid deliberation identifier.")
        return value

    @field_validator("related_claim_ids", "registered_claim_ids", "related_evidence_ids")
    @classmethod
    def valid_references(cls, values: List[str]) -> List[str]:
        if any(not _RECORD_ID.fullmatch(value) for value in values):
            raise ValueError("Invalid deliberation reference.")
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def validate_protocol(self):
        if self.sender_agent_id == self.recipient_agent_id or not self.content.strip():
            raise ValueError("A discussion needs distinct participants and nonempty content.")
        if self.message_type == DeliberationMessageType.CHALLENGE:
            if (not self.related_claim_ids or self.challenge_category is None
                    or not is_specific_challenge(self.specific_issue or "")
                    or not is_specific_challenge(self.content)):
                raise ValueError("A challenge needs a claim, category, and specific issue.")
        if self.message_type == DeliberationMessageType.CLAIM_PRESENTATION and not self.related_claim_ids:
            raise ValueError("A claim presentation needs a claim reference.")
        if self.message_type in {
            DeliberationMessageType.RESPONSE, DeliberationMessageType.COUNTERARGUMENT,
            DeliberationMessageType.CONCESSION, DeliberationMessageType.CLAIM_WITHDRAWAL,
            DeliberationMessageType.UNRESOLVED_OBJECTION,
        } and (not self.response_to_message_id or self.response_outcome is None):
            raise ValueError("A response must identify the message and state its outcome.")
        return self


class ProposedClaimChange(BaseSchema):
    original_claim_id: str
    registered_claim_id: Optional[str] = None
    revised_claim_id: Optional[str] = None
    original_text: str
    proposed_text: str = Field(min_length=1)

    @field_validator("original_claim_id", "registered_claim_id")
    @classmethod
    def valid_claim_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _RECORD_ID.fullmatch(value):
            raise ValueError("Invalid proposed-claim identifier.")
        return value

    @field_validator("revised_claim_id")
    @classmethod
    def valid_revised_claim_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _RECORD_ID.fullmatch(value):
            raise ValueError("Invalid revised-claim identifier.")
        return value


class DiscussionOutcome(BaseSchema):
    deliberation_id: str
    trigger_ids: List[str] = Field(default_factory=list)
    participant_ids: List[str] = Field(default_factory=list)
    claim_ids: List[str] = Field(default_factory=list)
    registered_claim_ids: List[str] = Field(default_factory=list)
    challenge_ids: List[str] = Field(default_factory=list)
    response_ids: List[str] = Field(default_factory=list)
    status: DiscussionOutcomeStatus = DiscussionOutcomeStatus.INTERRUPTED
    summary: str = ""
    outstanding_objections: List[str] = Field(default_factory=list)
    proposed_claim_changes: List[ProposedClaimChange] = Field(default_factory=list)
    new_claims: List[str] = Field(default_factory=list)
    new_claim_ids: List[str] = Field(default_factory=list)
    new_registered_claim_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    termination_reason: str = ""

    @field_validator(
        "trigger_ids", "participant_ids", "claim_ids", "registered_claim_ids",
        "challenge_ids", "response_ids", "new_claim_ids", "new_registered_claim_ids", "evidence_ids",
    )
    @classmethod
    def valid_identifiers(cls, values: List[str]) -> List[str]:
        if any(not _RECORD_ID.fullmatch(value) for value in values):
            raise ValueError("Invalid discussion outcome identifier.")
        return list(dict.fromkeys(values))


class DeliberationTerminationReason(str, Enum):
    """Reasons a future deliberation coordinator may stop an exchange loop."""

    NO_RELEVANT_TRIGGER = "NO_RELEVANT_TRIGGER"
    RESOLVED = "RESOLVED"
    MAX_ROUNDS_REACHED = "MAX_ROUNDS_REACHED"
    MAX_EXCHANGES_REACHED = "MAX_EXCHANGES_REACHED"
    MESSAGE_BUDGET_EXHAUSTED = "MESSAGE_BUDGET_EXHAUSTED"
    CALL_BUDGET_EXHAUSTED = "CALL_BUDGET_EXHAUSTED"
    TIMEOUT = "TIMEOUT"
    PROVIDER_FAILURE = "PROVIDER_FAILURE"
    AGENT_FAILURE = "AGENT_FAILURE"
    TASK_CANCELLED = "TASK_CANCELLED"
    UNRESOLVED_DISAGREEMENT = "UNRESOLVED_DISAGREEMENT"
    UNRESOLVED_QUESTIONS = "UNRESOLVED_QUESTIONS"


class DeliberationTrigger(BaseSchema):
    """A policy decision to request one targeted exchange.

    ``claim_reference`` is temporary before ledger extraction and maps to the
    later claim using ``claim:{execution_id}:{subtask_id}:{index}``.
    """

    trigger_id: str = Field(default_factory=lambda: generate_id("trigger"))
    execution_id: str
    exchange_id: str = Field(default_factory=lambda: generate_id("exchange"))
    correlation_id: str = Field(default_factory=lambda: generate_id("corr"))
    trigger_type: DeliberationTriggerType
    challenge_category: Optional[ChallengeCategory] = None
    claim_reference: Optional[str] = None
    source_agent_id: str
    target_agent_id: str
    source_subtask_id: str
    target_subtask_id: Optional[str] = None
    related_claim_references: List[str] = Field(default_factory=list)
    source_references: List[str] = Field(default_factory=list)
    related_claim_ids: List[str] = Field(default_factory=list)
    related_evidence_ids: List[str] = Field(default_factory=list)
    relevant_agent_ids: List[str] = Field(default_factory=list)
    priority: DeliberationPriority = DeliberationPriority.MEDIUM
    deliberation_warranted: bool = True
    reason: str
    target_selection_rationale: str = ""
    originating_response_message_id: Optional[str] = None
    related_claim_text: Optional[str] = None
    reply_to_message_id: Optional[str] = None
    round_number: int = 1
    created_at: str = Field(default_factory=utcnow_iso)


class DeliberationDiscussion(BaseSchema):
    trigger_id: str
    trigger_ids: List[str] = Field(default_factory=list)
    participant_ids: List[str] = Field(default_factory=list)
    claim_references: List[str] = Field(default_factory=list)
    claim_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    objective: str
    objectives: List[str] = Field(default_factory=list)
    priority: DeliberationPriority


class DeliberationPlan(BaseSchema):
    execution_id: str
    discussions: List[DeliberationDiscussion] = Field(default_factory=list)
    trigger_ids: List[str] = Field(default_factory=list)
    participant_ids: List[str] = Field(default_factory=list)
    claim_references: List[str] = Field(default_factory=list)
    claim_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    max_rounds: int = Field(ge=0)
    max_exchanges: int = Field(ge=0)
    max_exchanges_per_claim: int = Field(ge=0)
    max_messages: int = Field(ge=0)
    max_messages_per_agent: int = Field(ge=0)
    token_budget: int = Field(ge=0)
    timeout_seconds: float = Field(ge=0)


class DeliberationChallengePayload(BaseSchema):
    """A peer's proposed objection; references are checked against the discussion."""

    content: str = Field(min_length=1)
    challenge_category: ChallengeCategory
    related_claim_ids: List[str] = Field(min_length=1)
    related_evidence_ids: List[str] = Field(default_factory=list)


class ChallengeAssessment(BaseSchema):
    """A fallible model assessment, not evidence or a verification decision."""

    decision: Literal["VALID", "INVALID", "UNCERTAIN"]
    reason: str = Field(min_length=1, max_length=500)
    duplicate_of: Optional[str] = None


class DeliberationResponsePayload(BaseSchema):
    """Structured response payload for a future coordinator.

    This intentionally has no verification-status field. Responses are context,
    not reviewer decisions or evidence by themselves.
    """

    execution_id: str
    exchange_id: str
    correlation_id: str
    sender_agent_id: str
    recipient_agent_id: str
    response_type: DeliberationResponseType
    content: str
    claim_reference: Optional[str] = None
    new_claims: List[str] = Field(default_factory=list)
    clarifications: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    reply_to_message_id: Optional[str] = None
    response_outcome: Optional[DeliberationResponseOutcome] = None
    proposed_claim_text: Optional[str] = None
    related_evidence_ids: List[str] = Field(default_factory=list)
    useful_new_information: bool = False
    disagreement: bool = False


class DeliberationProviderAttempt(BaseSchema):
    """One provider wire attempt's status and failure metadata, without request content."""

    call_id: str
    attempt_number: int
    retry_number: int = 0
    max_retry_attempts: Optional[int] = None
    status: ProviderCallStatus
    error_category: Optional[str] = None
    http_status_code: Optional[int] = None
    provider_error_code: Optional[str] = None
    retry_classification: Optional[str] = None


class DeliberationExchange(BaseSchema):
    """Audit record for one trigger and its optional response."""

    exchange_id: str
    execution_id: str
    correlation_id: str
    claim_reference: Optional[str] = None
    related_claim_references: List[str] = Field(default_factory=list)
    source_references: List[str] = Field(default_factory=list)
    trigger_type: DeliberationTriggerType
    round_number: int = 1
    initiator_agent_id: str
    target_agent_id: str
    provider_attempts: List[DeliberationProviderAttempt] = Field(default_factory=list)
    challenge_content: Optional[str] = None
    challenge_validation: Optional[ChallengeAssessment] = None
    assessor_agent_id: Optional[str] = None
    assessment_context_omissions: List[str] = Field(default_factory=list)
    challenge_context_omissions: List[str] = Field(default_factory=list)
    evidence_selection_decisions: List[Dict[str, str]] = Field(default_factory=list)
    request_message_id: Optional[str] = None
    response_message_id: Optional[str] = None
    response_type: Optional[DeliberationResponseType] = None
    response_content: Optional[str] = None
    useful_new_information: bool = False
    introduced_claims: List[str] = Field(default_factory=list)
    introduced_claim_references: List[str] = Field(default_factory=list)
    introduced_claim_ids: List[Optional[str]] = Field(default_factory=list)
    clarifications: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    evidence_references_verified: bool = False
    unresolved_questions: List[str] = Field(default_factory=list)
    disagreement: bool = False
    diagnostic: Optional[str] = None


class DeliberationRound(BaseSchema):
    """Bounded round summary for a future deliberation coordinator."""

    execution_id: str
    round_number: int
    exchange_ids: List[str] = Field(default_factory=list)
    message_count: int = 0
    completed: bool = False
    termination_reason: Optional[DeliberationTerminationReason] = None


class SuppressedDeliberationTrigger(BaseSchema):
    """Audit record for an incremental trigger not scheduled for exchange."""

    execution_id: str
    originating_response_message_id: str
    trigger_type: DeliberationTriggerType
    claim_reference: Optional[str] = None
    source_agent_id: str
    target_agent_id: str
    reason: str
    target_selection_rationale: str = ""


class DeliberationReport(BaseSchema):
    """Serializable deliberation audit report, independent of verification status."""

    execution_id: str
    triggered: bool = False
    triggers: List[DeliberationTrigger] = Field(default_factory=list)
    plan: Optional[DeliberationPlan] = None
    reviewer_plan: Optional[DeliberationPlan] = None
    reviewer_triggers: List[DeliberationTrigger] = Field(default_factory=list)
    transcript: List[DeliberationMessage] = Field(default_factory=list)
    discussion_outcomes: List[DiscussionOutcome] = Field(default_factory=list)
    messages_by_type: Dict[str, int] = Field(default_factory=dict)
    participant_ids: List[str] = Field(default_factory=list)
    challenges_addressed: int = 0
    resolved_disagreements: int = 0
    deliberation_requests: int = 0
    deliberation_tokens: Optional[int] = None
    token_usage_incomplete: bool = False
    request_accounting_incomplete: bool = False
    outstanding_objection_count: int = 0
    proposed_change_count: int = 0
    new_claim_count: int = 0
    suppressed_triggers: List[SuppressedDeliberationTrigger] = Field(default_factory=list)
    exchanges: List[DeliberationExchange] = Field(default_factory=list)
    rounds: List[DeliberationRound] = Field(default_factory=list)
    unresolved_disagreements: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    diagnostics: List[str] = Field(default_factory=list)
    termination_reason: Optional[DeliberationTerminationReason] = None
    claims_considered: int = 0
    trigger_count: int = 0
    suppressed_trigger_count: int = 0
    coalesced_duplicate_trigger_count: int = 0
    exchange_count: int = 0
    completed_exchange_count: int = 0
    challenge_count: int = 0
    completed_round_count: int = 0
    total_messages: int = 0


__all__ = [
    "DeliberationExchange",
    "DeliberationReport",
    "DeliberationResponsePayload",
    "DeliberationResponseType",
    "DeliberationRound",
    "DeliberationTerminationReason",
    "DeliberationTrigger",
    "DeliberationTriggerType",
    "SuppressedDeliberationTrigger",
]
