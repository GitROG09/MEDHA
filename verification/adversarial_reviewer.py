import asyncio
import re
from typing import Any, Dict, List, Optional

from agents.reviewer_agent import GENERAL_KNOWLEDGE_PREFIX, ReviewerAgent
from config import settings
from config.settings import REVIEW_BATCH_SIZE
from core.llm_client import BaseLLMClient, LLMClient
from models.execution_policy import VerificationStrategy
from models.schemas import ClaimKind, ClaimStatus, VerificationDecision
from models.verification_models import Claim, DeterministicCheckResult, ReviewFeedback
from agents.reviewer_agent import ReviewerOutputError
from utils.logger import get_logger
from verification.claim_validator import ClaimValidator
from verification.evidence_ledger import EvidenceLedger

logger = get_logger("adversarial_reviewer")

NUMERIC_CLAIM_PATTERN = re.compile(r"\d")


class AdversarialReviewer:
    """Orchestrates rigorous, independent adversarial auditing across all claims in the Evidence Ledger."""

    def __init__(
        self,
        reviewer_agent: Optional[ReviewerAgent] = None,
        llm_client: Optional[BaseLLMClient] = None,
        batch_size: int = REVIEW_BATCH_SIZE,
        verification_strategy: VerificationStrategy = VerificationStrategy.ADVERSARIAL,
    ):
        self.client = llm_client or LLMClient.get_instance()
        self.verification_strategy = VerificationStrategy(verification_strategy)
        self.reviewer_agent = reviewer_agent or ReviewerAgent(
            llm_client=self.client,
            verification_strategy=self.verification_strategy,
        )
        if reviewer_agent is not None and hasattr(reviewer_agent, "verification_strategy"):
            reviewer_agent.verification_strategy = self.verification_strategy
        self.validator = ClaimValidator()
        self.batch_size = max(1, batch_size)
        self.deterministic_checks: List[DeterministicCheckResult] = []
        self.completed_feedbacks: List[ReviewFeedback] = []

    async def review_claims(
        self,
        ledger: EvidenceLedger,
        task_context: str = "",
        target_claims: Optional[List[Claim]] = None,
        deliberation_context: str = "",
        stage: str = "verification",
    ) -> List[ReviewFeedback]:
        """Perform adversarial auditing on pending or target claims in the ledger in configurable batches."""
        self.completed_feedbacks = []
        claims_to_review = (
            target_claims
            if target_claims is not None
            else await ledger.get_all_claims(status=ClaimStatus.PENDING)
        )

        logger.info(
            f"AdversarialReviewer auditing {len(claims_to_review)} claim(s) "
            f"in batches of up to {self.batch_size}..."
        )
        feedback_results: List[ReviewFeedback] = []

        for i in range(0, len(claims_to_review), self.batch_size):
            batch = claims_to_review[i : i + self.batch_size]

            # Gather associated evidence for the claims in this batch
            evidence_by_claim: Dict[str, List[Any]] = {}
            for claim in batch:
                evidence_by_claim[claim.claim_id] = await ledger.get_evidence_for_claim(claim.claim_id)

            # Audit batch in one bounded structured request, with completed decisions retained on interruption.
            with self.client.get_token_tracker().call_context(
                agent_id=self.reviewer_agent.agent_id,
                agent_role=self.reviewer_agent.role,
                stage=stage,
            ):
                outcome = await self.reviewer_agent.evaluate_claims_batch_outcome(
                    claims=batch,
                    evidence_by_claim=evidence_by_claim,
                    task_context=task_context,
                    deliberation_context=deliberation_context,
                )

            feedbacks_map: Dict[str, ReviewFeedback] = {}
            duplicate_feedback_ids = set()
            expected_ids = {claim.claim_id for claim in batch}
            for feedback in outcome.feedbacks:
                if feedback.claim_id not in expected_ids:
                    continue
                if feedback.claim_id in feedbacks_map:
                    duplicate_feedback_ids.add(feedback.claim_id)
                feedbacks_map[feedback.claim_id] = feedback

            for claim in batch:
                feedback = feedbacks_map.get(claim.claim_id)
                if not feedback or claim.claim_id in duplicate_feedback_ids:
                    continue
                feedback.llm_decision = feedback.decision

                # Heuristic validation: flag superlatives or ungrounded absolutes
                ev_items = evidence_by_claim.get(claim.claim_id, [])
                is_structurally_valid, issues = self.validator.validate_claim_structure(claim, evidence_items=ev_items)
                structural_check = DeterministicCheckResult(
                    claim_id=claim.claim_id,
                    checker="claim_structure_and_provenance",
                    outcome="PASS" if is_structurally_valid else "FLAG",
                    findings=issues,
                )
                self.deterministic_checks.append(structural_check)
                feedback.deterministic_check_ids.append(structural_check.check_id)
                if not is_structurally_valid and feedback.decision == VerificationDecision.ACCEPT:
                    feedback.decision = VerificationDecision.REQUEST_REVISION
                    feedback.reasoning += f" [Heuristic Flag: {'; '.join(issues)}]"
                    feedback.suggested_fix = (
                        (feedback.suggested_fix or "")
                        + " Remove absolute unverified superlatives or provide empirical proof."
                    )

                if feedback.decision == VerificationDecision.ACCEPT and claim.claim_kind in (
                    ClaimKind.PROPOSED_TARGET,
                    ClaimKind.ASSUMPTION,
                    ClaimKind.RECOMMENDATION,
                ):
                    category_check = DeterministicCheckResult(
                        claim_id=claim.claim_id,
                        checker="claim_kind_policy",
                        outcome="FLAG",
                        findings=[f"{claim.claim_kind} cannot be accepted as an established factual result."],
                    )
                    self.deterministic_checks.append(category_check)
                    feedback.deterministic_check_ids.append(category_check.check_id)
                    feedback.decision = VerificationDecision.REQUEST_REVISION
                    feedback.reasoning += (
                        f" [Heuristic Flag: {claim.claim_kind} cannot be accepted as an established factual result.]"
                    )
                    feedback.suggested_fix = (
                        (feedback.suggested_fix or "")
                        + " Keep this explicitly labeled as a target, assumption, or recommendation."
                    )

                has_external_evidence = any(item.externally_verifiable for item in ev_items)
                numeric_claim_needs_source = (
                    bool(NUMERIC_CLAIM_PATTERN.search(claim.claim_text))
                    and not has_external_evidence
                )
                if NUMERIC_CLAIM_PATTERN.search(claim.claim_text):
                    numeric_check = DeterministicCheckResult(
                        claim_id=claim.claim_id,
                        checker="unsourced_numeric_claim",
                        outcome="FLAG" if numeric_claim_needs_source else "NOT_APPLICABLE",
                        findings=(
                            ["Numeric or quantitative claim lacks registered evidence in general mode."]
                            if numeric_claim_needs_source else []
                        ),
                    )
                    self.deterministic_checks.append(numeric_check)
                    feedback.deterministic_check_ids.append(numeric_check.check_id)
                if feedback.decision == VerificationDecision.ACCEPT and numeric_claim_needs_source:
                    feedback.decision = VerificationDecision.REQUEST_REVISION
                    feedback.reasoning += (
                        " [Heuristic Flag: numeric or quantitative claims need externally verifiable evidence.]"
                    )
                    feedback.suggested_fix = (
                        (feedback.suggested_fix or "")
                        + " Remove unsupported figures or provide a source for them."
                    )

                general_knowledge_acceptance = (
                    feedback.decision == VerificationDecision.ACCEPT
                    and settings.VERIFICATION_MODE == "general"
                    and not has_external_evidence
                    and not numeric_claim_needs_source
                    and claim.claim_kind == ClaimKind.FACTUAL_ASSERTION
                )
                acceptance_issues = []
                if feedback.decision == VerificationDecision.ACCEPT and not general_knowledge_acceptance:
                    if not has_external_evidence:
                        acceptance_issues.append("no externally verifiable evidence is registered")
                    if not feedback.is_supported_by_evidence:
                        acceptance_issues.append("reviewer did not establish evidentiary support")
                    if not feedback.is_evidence_relevant and ev_items:
                        acceptance_issues.append("registered evidence was not found relevant")
                    if not feedback.logically_valid:
                        acceptance_issues.append("reviewer did not establish logical validity")
                    if feedback.has_contradictions:
                        acceptance_issues.append("contradictory evidence or claims remain unresolved")
                    if feedback.assumptions_presented_as_facts:
                        acceptance_issues.append("an assumption is presented as an established fact")
                    if claim.unverified_evidence_references:
                        acceptance_issues.append("agent-supplied evidence references remain unverified")
                if acceptance_issues:
                    feedback.decision = VerificationDecision.REQUEST_REVISION
                    feedback.reasoning += " [Verification gate: " + "; ".join(acceptance_issues) + ".]"
                    feedback.suggested_fix = (
                        (feedback.suggested_fix or "")
                        + " Resolve the listed evidence or reasoning limitations before claiming support."
                    )

                if (
                    feedback.decision == VerificationDecision.ACCEPT
                    and settings.VERIFICATION_MODE == "general"
                    and not has_external_evidence
                    and GENERAL_KNOWLEDGE_PREFIX not in feedback.reasoning
                ):
                    feedback.reasoning = f"{GENERAL_KNOWLEDGE_PREFIX} {feedback.reasoning}"

                # Map decision to ClaimStatus
                if feedback.decision == VerificationDecision.ACCEPT:
                    status = ClaimStatus.SUPPORTED
                elif feedback.decision == VerificationDecision.REJECT:
                    status = ClaimStatus.REJECTED
                elif feedback.decision == VerificationDecision.REQUEST_REVISION:
                    status = ClaimStatus.NEEDS_REVISION
                else:
                    status = ClaimStatus.UNVERIFIABLE

                reviewer_feedback = f"[{feedback.decision}] {feedback.reasoning}"
                uncertainty_notes = list(dict.fromkeys(
                    [*claim.uncertainty_notes, *feedback.uncertainty_notes]
                ))
                limitations = list(dict.fromkeys(
                    [*claim.limitations, *feedback.limitations]
                ))

                # Update ledger state
                await ledger._record_independent_review(
                    feedback=feedback, status=status,
                    reviewer_feedback=reviewer_feedback,
                    uncertainty_notes=uncertainty_notes,
                    limitations=limitations,
                    reviewed_claim=claim,
                )

                feedback_results.append(feedback)
                self.completed_feedbacks = list(feedback_results)

            missing_feedback = [
                claim.claim_id
                for claim in batch
                if claim.claim_id not in feedbacks_map
                or claim.claim_id in duplicate_feedback_ids
            ]
            if outcome.error is not None:
                raise outcome.error
            if missing_feedback:
                raise ReviewerOutputError()

        accepted_count = sum(1 for f in feedback_results if f.decision == VerificationDecision.ACCEPT)
        rejected_count = sum(1 for f in feedback_results if f.decision == VerificationDecision.REJECT)
        revision_count = sum(1 for f in feedback_results if f.decision == VerificationDecision.REQUEST_REVISION)
        unverifiable_count = sum(1 for f in feedback_results if f.decision == VerificationDecision.UNVERIFIABLE)

        logger.info(
            f"Adversarial audit completed: "
            f"Accepted: {accepted_count}, Rejected: {rejected_count}, "
            f"Needs Revision: {revision_count}, Unverifiable: {unverifiable_count}"
        )

        return feedback_results

    async def review_single_claim(
        self,
        claim: Claim,
        ledger: EvidenceLedger,
        task_context: str = "",
        deliberation_context: str = "",
    ) -> ReviewFeedback:
        """Audit an individual claim against its registered evidence (backward compatibility)."""
        results = await self.review_claims(
            ledger=ledger,
            task_context=task_context,
            target_claims=[claim],
            deliberation_context=deliberation_context,
        )
        if results:
            return results[0]

        raise ReviewerOutputError()
