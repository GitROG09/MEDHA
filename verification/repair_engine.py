import asyncio
import hashlib
import json
from typing import List, Optional

from pydantic import BaseModel, Field

from config.settings import MAX_REPAIR_CLAIMS_PER_ITERATION, MAX_REPAIR_ITERATIONS
from core.agent_factory import AgentFactory
from core.llm_client import BaseLLMClient, LLMClient
from models.schemas import ClaimStatus
from models.verification_models import Claim, RepairAttempt, ReviewFeedback
from utils.retry import LLMClientError, LLMError, LLMStructuredOutputError, user_safe_error_message
from verification.adversarial_reviewer import AdversarialReviewer
from verification.claim_extractor import classify_claim_kind
from verification.evidence_ledger import EvidenceLedger


class ClaimRevisionOutput(BaseModel):
    claim_id: str = Field(min_length=1)
    revised_claim_text: str = Field(default="")
    additional_reasoning: str = Field(default="")
    new_evidence_references: List[str] = Field(default_factory=list)
    introduced_claims: List[str] = Field(default_factory=list)
    converted_to_assumption: bool = False
    no_defensible_correction: bool = False


class RepairEngine:
    """Bounded repairs of revision-requested claims followed by independent review."""

    def __init__(
        self,
        max_repair_iterations: int = MAX_REPAIR_ITERATIONS,
        max_repair_claims_per_iteration: int = MAX_REPAIR_CLAIMS_PER_ITERATION,
        llm_client: Optional[BaseLLMClient] = None,
    ):
        if max_repair_iterations < 0 or max_repair_claims_per_iteration < 1:
            raise ValueError("Repair limits must be nonnegative and claim capacity positive.")
        self.max_repair_iterations = max_repair_iterations
        self.max_repair_claims_per_iteration = max_repair_claims_per_iteration
        self.client = llm_client or LLMClient.get_instance()
        self.attempts: List[RepairAttempt] = []
        self.rereview_decisions: List[ReviewFeedback] = []
        self.eligible_claim_ids: set[str] = set()

    async def execute_repair_loop(
        self,
        ledger: EvidenceLedger,
        reviewer: AdversarialReviewer,
        agent_factory: AgentFactory,
        task_context: str = "",
        deliberation_context: str = "",
    ) -> List[RepairAttempt]:
        eligible = await ledger.get_all_claims(status=ClaimStatus.NEEDS_REVISION)
        self.eligible_claim_ids = {claim.claim_id for claim in eligible}
        blocked: set[str] = set()
        attempts_by_claim: dict[str, int] = {}
        for _ in range(self.max_repair_iterations):
            candidates = [
                claim for claim in await ledger.get_all_claims(status=ClaimStatus.NEEDS_REVISION)
                if claim.claim_id in self.eligible_claim_ids
                and claim.claim_id not in blocked
                and attempts_by_claim.get(claim.claim_id, 0) < self.max_repair_iterations
            ][:self.max_repair_claims_per_iteration]
            if not candidates:
                break
            for claim in candidates:
                number = attempts_by_claim.get(claim.claim_id, 0) + 1
                attempts_by_claim[claim.claim_id] = number
                evidence = await ledger.get_evidence_for_claim(claim.claim_id)
                attempt = RepairAttempt(
                    attempt_number=number,
                    max_attempts=self.max_repair_iterations,
                    claim_id=claim.claim_id,
                    agent_id=claim.originating_agent,
                    role=claim.originating_role or "Domain Specialist",
                    original_claim_text=claim.claim_text,
                    rejection_reason=claim.reviewer_feedback or "Revision requested.",
                    evidence_references=[item.evidence_id for item in evidence],
                )
                self.attempts.append(attempt)
                agent = agent_factory.get_agent(claim.originating_agent)
                if agent is None or reviewer.reviewer_agent.agent_id == claim.originating_agent:
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = "The original specialist or an independent reviewer is unavailable."
                    blocked.add(claim.claim_id)
                    continue
                prompt = (
                    f"Repair only claim [{claim.claim_id}]: {claim.claim_text}\n"
                    f"Reviewer feedback: {claim.reviewer_feedback or 'Revision requested.'}\n"
                    f"Specialist reasoning: {claim.supporting_reasoning}\n"
                    f"Available evidence, including any contradictory evidence: "
                    f"{json.dumps([item.model_dump(mode='json') for item in evidence])}\n"
                    "Return the original claim_id, revised_claim_text, additional_reasoning, "
                    "new_evidence_references containing only supplied evidence IDs, introduced_claims, "
                    "converted_to_assumption, and no_defensible_correction. Preserve valid parts; narrow "
                    "overstatements, clarify uncertainty, and remove unsupported details. Do not invent "
                    "sources, citations, checked URLs, measurements, or evidence; consensus is not evidence. "
                    "Report any new claim separately. Do not approve your own correction."
                )
                try:
                    with self.client.get_token_tracker().call_context(
                        agent_id=claim.originating_agent,
                        agent_role=attempt.role,
                        stage="repair",
                    ):
                        revision = await self.client.generate_structured(
                            prompt=prompt,
                            response_schema=ClaimRevisionOutput,
                            system_instruction=f"You are the {attempt.role}. Correct only the specified claim.",
                            temperature=0.2,
                        )
                    if revision.claim_id != claim.claim_id:
                        raise ValueError("Repair output did not identify the requested claim.")
                    if revision.no_defensible_correction:
                        raise ValueError("The specialist could not provide a defensible correction.")
                    revised_text = revision.revised_claim_text.strip()
                    if not revised_text:
                        raise ValueError("Repair output did not contain a revised claim.")
                    new_claims = []
                    for text in revision.introduced_claims:
                        text = text.strip()
                        digest = hashlib.sha256(
                            f"{claim.claim_id}|{' '.join(text.split()).casefold()}".encode("utf-8")
                        ).hexdigest()[:24]
                        new_claims.append(Claim(
                            claim_id=f"claim_{digest}",
                            claim_text=text,
                            originating_agent=claim.originating_agent,
                            originating_role=claim.originating_role,
                            task_id=claim.task_id,
                            subtask_id=claim.subtask_id,
                            claim_kind=classify_claim_kind(text, []),
                            source_provenance=[{
                                "agent_id": claim.originating_agent,
                                "role": claim.originating_role,
                                "subtask_id": claim.subtask_id,
                                "source_kind": "REPAIR",
                                "parent_claim_id": claim.claim_id,
                            }],
                        ))
                    kind = classify_claim_kind(
                        revised_text, [revised_text] if revision.converted_to_assumption else []
                    )
                    await ledger.apply_repair(
                        claim.claim_id, revised_text, revision.additional_reasoning, kind,
                        new_claims, revision.new_evidence_references,
                    )
                    refreshed_claim = await ledger.get_claim(claim.claim_id)
                    if refreshed_claim is None:
                        raise ValueError("Repaired claim is no longer registered.")
                    claim = refreshed_claim
                    attempt.revised_claim_text = revised_text
                    attempt.additional_reasoning = revision.additional_reasoning
                    attempt.new_evidence_references = revision.new_evidence_references
                    attempt.introduced_claim_ids = [item.claim_id for item in new_claims]
                    attempt.status = ClaimStatus.PENDING
                    attempt.outcome = "REVIEW_PENDING"
                except asyncio.CancelledError:
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = "Repair was cancelled."
                    raise
                except LLMStructuredOutputError:
                    attempt.outcome = "REJECTED_OUTPUT"
                    attempt.failure_reason = "Repair output was invalid or incomplete."
                    blocked.add(claim.claim_id)
                    continue
                except LLMError as error:
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = user_safe_error_message(error)
                    raise
                except ValueError:
                    attempt.outcome = "REJECTED_OUTPUT"
                    attempt.failure_reason = "Repair output or evidence references were invalid."
                    blocked.add(claim.claim_id)
                    continue
                except Exception as error:
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = "The repair agent failed."
                    raise LLMClientError("The repair agent failed.") from error

                try:
                    decisions = await reviewer.review_claims(
                        ledger=ledger,
                        task_context=task_context,
                        deliberation_context=deliberation_context,
                        target_claims=[claim, *new_claims],
                        stage="repair_review",
                    )
                except (LLMError, asyncio.CancelledError) as error:
                    decisions = list(reviewer.completed_feedbacks)
                    attempt.rereview_decisions = decisions
                    self.rereview_decisions.extend(decisions)
                    for item in [claim, *new_claims]:
                        await ledger.update_claim_status(
                            item.claim_id, ClaimStatus.UNREVIEWED,
                            reviewer_feedback="Independent re-review was interrupted.",
                            expected_status=ClaimStatus.PENDING,
                        )
                    refreshed_claim = await ledger.get_claim(claim.claim_id)
                    attempt.status = refreshed_claim.status if refreshed_claim else claim.status
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = (
                        "Independent re-review was cancelled."
                        if isinstance(error, asyncio.CancelledError)
                        else user_safe_error_message(error)
                    )
                    raise
                except Exception as error:
                    decisions = list(reviewer.completed_feedbacks)
                    attempt.rereview_decisions = decisions
                    self.rereview_decisions.extend(decisions)
                    for item in [claim, *new_claims]:
                        await ledger.update_claim_status(
                            item.claim_id, ClaimStatus.UNREVIEWED,
                            reviewer_feedback="Independent re-review failed.",
                            expected_status=ClaimStatus.PENDING,
                        )
                    refreshed_claim = await ledger.get_claim(claim.claim_id)
                    attempt.status = refreshed_claim.status if refreshed_claim else claim.status
                    attempt.outcome = "FAILED"
                    attempt.failure_reason = "Independent re-review failed."
                    raise LLMClientError("Independent re-review failed.") from error
                attempt.rereview_decisions = decisions
                self.rereview_decisions.extend(decisions)
                refreshed_claim = await ledger.get_claim(claim.claim_id)
                attempt.status = refreshed_claim.status if refreshed_claim else claim.status
                attempt.outcome = "REVIEWED"
        return self.attempts
