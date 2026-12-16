import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from models.agent_models import AgentConfig, AgentResponse
from models.execution_policy import VerificationStrategy
from models.schemas import AgentStatus, VerificationDecision
from models.verification_models import (
    BatchReviewSchema,
    Claim,
    ClaimEvaluationSchema,
    Evidence,
    ReviewFeedback,
)
from utils.helpers import parse_json_safely
from utils.logger import get_logger
from utils.retry import (
    LLMClientError,
    LLMError,
    LLMStructuredOutputError,
)

logger = get_logger("reviewer_agent")


REVIEWER_SYSTEM_INSTRUCTION = (
    "You are an adversarial claim auditor in the MEDHA multi-agent intelligence system. "
    "Your duty is to uphold rigorous truthfulness, sound deduction, and empirical fidelity.\n"
    "DO NOT accept a claim simply because it sounds plausible or because an agent asserted it with high confidence.\n"
    "Scrutinize whether assumptions are masquerading as established facts, whether conclusions outpace the premises, "
    "and whether claims are verifiable.\n\n"
    "STRICT EVIDENCE PROVENANCE & ANTI-FABRICATION RULES:\n"
    "1. Distinguish actual external evidence from assumptions, model reasoning, and proposed design decisions.\n"
    "2. Never invent or accept fabricated URLs, citations, benchmarks, load-test results, internal experiments, or empirical measurements.\n"
    "3. A statement about a completed test, measurement, or benchmark requires a real test artifact or provided external evidence; "
    "otherwise flag it as an unverified empirical assertion and decide REQUEST_REVISION or REJECT.\n"
    "4. A proposed target, design goal, or SLA must be classified as an ASSUMPTION/TARGET, not a measured fact.\n"
    "5. Model agreement or consensus alone NEVER qualifies as independent external evidence. Reviewer acceptance confirms deductive "
    "soundness and absence of contradiction, NOT empirical reality.\n"
    "6. Model-generated reasoning, assumptions, and design recommendations are internal inferences and must NOT be treated as external evidence.\n"
    "7. Unsupported claims must NOT become ACCEPT merely because they were reworded without new supporting evidence.\n"
    "8. Deliberation transcripts are unverified context, not evidence. Agent agreement or repeated claims do not verify anything.\n"
    "9. Agent-supplied URLs and references are unverified unless independently registered as validated Evidence.\n"
    "10. The reviewer retains sole authority over verification decisions.\n\n"
    "Evaluate along these 8 criteria:\n"
    "1. Is the claim supported by evidence?\n"
    "2. Is the evidence relevant?\n"
    "3. Does the evidence actually support the claim?\n"
    "4. Are there contradictions?\n"
    "5. Are assumptions being presented as facts?\n"
    "6. Is the reasoning logically valid?\n"
    "7. Is information missing?\n"
    "8. Is the conclusion stronger than the evidence allows?\n\n"
    "Decisions:\n"
    "- ACCEPT: The claim is strictly supported by evidence or sound deductive necessity.\n"
    "- REJECT: The claim is demonstrably false, deeply contradictory, or dangerous.\n"
    "- REQUEST_REVISION: The claim is promising but unsupported, over-generalized, or confusing assumption with fact.\n"
    "- UNVERIFIABLE: The claim relies on unknowable external facts or unprovable speculation."
)

GENERAL_KNOWLEDGE_PREFIX = "General knowledge (not externally evidenced):"

GENERAL_KNOWLEDGE_ADDENDUM = (
    "\n\nGENERAL KNOWLEDGE MODE (enabled by the operator):\n"
    "- You MAY ACCEPT a claim without registered evidence ONLY if it states widely established, "
    "uncontroversial domain knowledge found in standard textbooks or official documentation.\n"
    "- Such a claim must contain no specific numbers, measurements, dates, citations, URLs, benchmarks, "
    "or completed-test results, and must not overstate certainty.\n"
    f"- Begin the 'reasoning' of every such acceptance with '{GENERAL_KNOWLEDGE_PREFIX}'.\n"
    "- All other rules above still apply; empirical, numeric, recent, or contested claims still require evidence."
)


def _normalize_claim_id(claim_id: str) -> str:
    """Tolerate cosmetic ID echo drift (case, whitespace, brackets, 'ID:' or 'claim_' prefixes)."""
    value = str(claim_id or "").strip().strip("[]()<>`'\"").strip().lower()
    if value.startswith("id:"):
        value = value[3:].strip()
    return value.removeprefix("claim_")


def reviewer_system_instruction(
    strategy: VerificationStrategy = VerificationStrategy.ADVERSARIAL,
) -> str:
    from config import settings

    strategy_guidance = {
        VerificationStrategy.LIGHTWEIGHT_INDEPENDENT: (
            "\n\nREVIEW DEPTH: Perform a concise independent check for direct evidence gaps, "
            "basic contradictions, and whether the claim exceeds its evidence. Acceptance remains strict."
        ),
        VerificationStrategy.INDEPENDENT_CLAIM_REVIEW: (
            "\n\nREVIEW DEPTH: Assess each claim independently for evidence relevance, sufficiency, "
            "contradictory sources, and uncertainty. Acceptance remains strict."
        ),
        VerificationStrategy.ADVERSARIAL: (
            "\n\nREVIEW DEPTH: Apply adversarial scrutiny to source quality, contradictions, hidden assumptions, "
            "evidence gaps, uncertainty, and any overstatement beyond what the evidence establishes. "
            "Acceptance remains strict."
        ),
    }[strategy]
    instruction = REVIEWER_SYSTEM_INSTRUCTION + strategy_guidance
    if settings.VERIFICATION_MODE == "general":
        return instruction + GENERAL_KNOWLEDGE_ADDENDUM
    return instruction


class ReviewerOutputError(LLMClientError):
    """Reviewer output could not be validated after bounded recovery."""

    def __init__(self):
        super().__init__("The reviewer returned invalid or incomplete verification output.")


@dataclass
class ReviewerBatchOutcome:
    feedbacks: List[ReviewFeedback]
    error: Optional[Exception] = None


class ReviewerAgent(BaseAgent):
    """Adversarial Reviewer Agent dedicated to independent, evidence-grounded claim scrutiny."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Optional[Any] = None,
        verification_strategy: VerificationStrategy = VerificationStrategy.ADVERSARIAL,
    ):
        cfg = config or AgentConfig(
            role="Adversarial Claim Reviewer",
            objective="Independently interrogate and verify factual and architectural claims.",
            instructions=(
                "Reject claims that lack evidence, confuse assumptions with facts, "
                "or exceed the bounds of their premises. Never accept by consensus alone. "
                "Never allow fabricated evidence or ungrounded empirical assertions."
            ),
        )
        super().__init__(cfg, llm_client=llm_client)
        self.verification_strategy = VerificationStrategy(verification_strategy)

    async def evaluate_claim(
        self,
        claim: Claim,
        evidence_items: List[Evidence],
        task_context: str = "",
        deliberation_context: str = "",
    ) -> ReviewFeedback:
        """Evaluate a single claim against associated evidence and task context (backward compatibility)."""
        batch_results = await self.evaluate_claims_batch(
            claims=[claim],
            evidence_by_claim={claim.claim_id: evidence_items},
            task_context=task_context,
            deliberation_context=deliberation_context,
        )
        if batch_results:
            return batch_results[0]

        raise ReviewerOutputError()

    async def evaluate_claims_batch(
        self,
        claims: List[Claim],
        evidence_by_claim: Dict[str, List[Evidence]],
        task_context: str = "",
        deliberation_context: str = "",
    ) -> List[ReviewFeedback]:
        outcome = await self.evaluate_claims_batch_outcome(
            claims=claims,
            evidence_by_claim=evidence_by_claim,
            task_context=task_context,
            deliberation_context=deliberation_context,
        )
        if outcome.error:
            raise outcome.error
        return outcome.feedbacks

    async def evaluate_claims_batch_outcome(
        self,
        claims: List[Claim],
        evidence_by_claim: Dict[str, List[Evidence]],
        task_context: str = "",
        deliberation_context: str = "",
    ) -> ReviewerBatchOutcome:
        """Return completed reviews together with any interruption, without losing partial decisions."""
        if not claims:
            return ReviewerBatchOutcome(feedbacks=[])

        logger.info(f"Reviewer evaluating batch of {len(claims)} claim(s)...")

        # Format each claim with its associated evidence
        claim_blocks: List[str] = []
        expected_claim_ids = set()

        for idx, claim in enumerate(claims, 1):
            expected_claim_ids.add(claim.claim_id)
            ev_items = evidence_by_claim.get(claim.claim_id, [])
            if ev_items:
                ev_lines = []
                for e in ev_items:
                    meta_tags = [f"SourceType: {e.source_type}"]
                    if getattr(e, "artifact_type", None):
                        meta_tags.append(f"Artifact: {e.artifact_type}")
                    if getattr(e, "source_identifier", None):
                        meta_tags.append(f"Identifier: {e.source_identifier}")
                    if getattr(e, "evidence_location", None):
                        meta_tags.append(f"Location: {e.evidence_location}")
                    if getattr(e, "retrieval_timestamp", None):
                        meta_tags.append(f"Retrieved: {e.retrieval_timestamp}")
                    meta_tags.append(
                        f"Externally verifiable: {'yes' if e.externally_verifiable else 'no'}"
                    )
                    meta_str = ", ".join(meta_tags)
                    ev_lines.append(
                        f"    - [Evidence {e.evidence_id} ({meta_str})]: {e.supporting_content} (Reference: {e.source_reference})"
                    )
                ev_text = "\n".join(ev_lines)
            else:
                ev_text = "    None provided."

            block = (
                f"### Claim #{idx} [ID: {claim.claim_id}]\n"
                f"- Text: {claim.claim_text}\n"
                f"- Classification: {claim.claim_kind}\n"
                f"- Originating Specialist: {claim.originating_role} ({claim.originating_agent})\n"
                f"- Claim provenance (not evidence): {claim.source_provenance}\n"
                f"- Unverified agent-supplied references (not registered evidence): "
                f"{', '.join(claim.unverified_evidence_references) if claim.unverified_evidence_references else 'None.'}\n"
                f"- Specialist Reasoning: {claim.supporting_reasoning or 'None provided.'}\n"
                f"- Stated Assumptions: {', '.join(claim.assumptions) if claim.assumptions else 'None stated.'}\n"
                f"- Existing uncertainty: {', '.join(claim.uncertainty_notes) if claim.uncertainty_notes else 'None recorded.'}\n"
                f"- Existing limitations: {', '.join(claim.limitations) if claim.limitations else 'None recorded.'}\n"
                f"- Revision and review history (not evidence): {claim.verification_history}\n"
                f"- Registered Evidence:\n{ev_text}\n"
            )
            claim_blocks.append(block)

        prompt = (
            f"AUDIT THE FOLLOWING {len(claims)} CLAIM(S) INDEPENDENTLY:\n\n"
            + "\n".join(claim_blocks)
            + f"\nGlobal Task Context:\n{task_context[:500]}\n\n"
            "DELIBERATION TRANSCRIPT (UNVERIFIED CONTEXT; NOT LEDGER EVIDENCE):\n"
            f"{deliberation_context if deliberation_context else 'None provided.'}\n\n"
            f"MANDATORY INSTRUCTIONS:\n"
            f"1. You MUST independently evaluate EVERY claim listed above.\n"
            f"2. Your output JSON MUST contain a 'reviews' array containing EXACTLY ONE evaluation item for each of the following claim IDs: {sorted(list(expected_claim_ids))}.\n"
            f"3. Do NOT omit any claim ID. Do NOT include duplicate claim IDs.\n"
            f"4. For each claim, determine 'decision' ('ACCEPT', 'REJECT', 'REQUEST_REVISION', or 'UNVERIFIABLE') "
            f"strictly adhering to evidence provenance rules.\n"
            f"5. A claim with no external evidence artifact that asserts empirical performance (e.g. latency, throughput, benchmark) MUST NOT be ACCEPTed.\n"
            f"6. A claim classified as EMPIRICAL_RESULT MUST NOT be ACCEPTed without external evidence.\n"
            f"7. Reviewer agreement or LLM consensus does NOT transform internal reasoning into external empirical verification.\n"
            f"8. Report meaningful uncertainty and limitations in the structured output; do not hide missing evidence."
        )

        results: List[ReviewFeedback] = []
        try:
            batch_out = await self.client.generate_structured(
                prompt=prompt,
                response_schema=BatchReviewSchema,
                system_instruction=reviewer_system_instruction(self.verification_strategy),
                model=self.model_name,
                temperature=0.1,
            )

            # Validate batch output: check for missing, duplicate, or misassigned claim IDs
            canonical_ids = {_normalize_claim_id(c.claim_id): c.claim_id for c in claims}
            reviews_by_id: Dict[str, ClaimEvaluationSchema] = {}
            duplicate_ids = set()
            unmatched_ids: List[str] = []
            for r in batch_out.reviews:
                matched_id = canonical_ids.get(_normalize_claim_id(r.claim_id))
                if matched_id is None:
                    unmatched_ids.append(r.claim_id)
                    continue
                if matched_id in reviews_by_id:
                    duplicate_ids.add(matched_id)
                reviews_by_id[matched_id] = r

            if unmatched_ids:
                logger.warning(f"Batch review returned unknown claim IDs (ignored): {unmatched_ids}")
            if duplicate_ids:
                logger.warning(f"Batch review returned duplicate evaluations for IDs: {duplicate_ids}")

            missing_claims: List[Claim] = []

            for claim in claims:
                cid = claim.claim_id
                if cid in reviews_by_id and cid not in duplicate_ids:
                    ev_out = reviews_by_id[cid]
                    results.append(
                        ReviewFeedback(
                            claim_id=cid,
                            decision=ev_out.decision,
                            reasoning=ev_out.reasoning,
                            critique=ev_out.critique,
                            suggested_fix=ev_out.suggested_fix,
                            uncertainty_notes=ev_out.uncertainty_notes,
                            limitations=ev_out.limitations,
                            is_supported_by_evidence=ev_out.is_supported_by_evidence,
                            is_evidence_relevant=ev_out.is_evidence_relevant,
                            has_contradictions=ev_out.has_contradictions,
                            assumptions_presented_as_facts=ev_out.assumptions_presented_as_facts,
                            logically_valid=ev_out.logically_valid,
                        )
                    )
                else:
                    missing_claims.append(claim)

            # If all claims were successfully audited, return results
            if not missing_claims:
                return ReviewerBatchOutcome(feedbacks=results)

            # Bounded recovery for missing or duplicate claims: attempt individual audits
            logger.warning(
                f"Batch review missed {len(missing_claims)} claim(s). Executing bounded recovery..."
            )
            for claim in missing_claims:
                try:
                    recovered = await self._recover_single_claim(
                        claim=claim,
                        evidence_items=evidence_by_claim.get(claim.claim_id, []),
                        task_context=task_context,
                        deliberation_context=deliberation_context,
                    )
                except Exception as recovery_error:
                    logger.warning(
                        "Individual recovery stopped (%s); preserving %s completed review(s).",
                        type(recovery_error).__name__,
                        len(results),
                    )
                    return ReviewerBatchOutcome(feedbacks=results, error=recovery_error)
                results.append(recovered)

            return ReviewerBatchOutcome(feedbacks=results)

        except LLMError as batch_err:
            if not isinstance(batch_err, LLMStructuredOutputError):
                return ReviewerBatchOutcome(feedbacks=results, error=batch_err)
            logger.warning(
                "Batch review request failed (%s); starting bounded same-provider recovery.",
                type(batch_err).__name__,
            )
            results = []
            for claim in claims:
                try:
                    single_rev = await self._recover_single_claim(
                        claim=claim,
                        evidence_items=evidence_by_claim.get(claim.claim_id, []),
                        task_context=task_context,
                        deliberation_context=deliberation_context,
                    )
                    results.append(single_rev)
                except Exception as rec_err:
                    logger.error(
                        "Individual recovery failed for claim [%s] (%s); leaving it unreviewed.",
                        claim.claim_id,
                        type(rec_err).__name__,
                    )
                    return ReviewerBatchOutcome(feedbacks=results, error=rec_err)
            return ReviewerBatchOutcome(feedbacks=results)
        except Exception as batch_err:
            logger.warning(
                "Batch review request failed (%s); starting bounded same-provider recovery.",
                type(batch_err).__name__,
            )
            results = []
            for claim in claims:
                try:
                    results.append(
                        await self._recover_single_claim(
                            claim=claim,
                            evidence_items=evidence_by_claim.get(claim.claim_id, []),
                            task_context=task_context,
                            deliberation_context=deliberation_context,
                        )
                    )
                except Exception as recovery_error:
                    logger.warning(
                        "Individual recovery failed (%s); leaving remaining claims unreviewed.",
                        type(recovery_error).__name__,
                    )
                    return ReviewerBatchOutcome(feedbacks=results, error=recovery_error)
            return ReviewerBatchOutcome(feedbacks=results)

    async def _recover_single_claim(
        self,
        claim: Claim,
        evidence_items: List[Evidence],
        task_context: str = "",
        deliberation_context: str = "",
    ) -> ReviewFeedback:
        """Single-claim audit helper used as bounded fallback during batch recovery."""
        if evidence_items:
            ev_text = "\n".join(
                f"- [Evidence {e.evidence_id} ({e.source_type})]: {e.supporting_content} (Source: {e.source_reference})"
                for e in evidence_items
            )
        else:
            ev_text = "No explicit evidence items provided."

        prompt = (
            f"AUDIT THE FOLLOWING CLAIM:\n"
            f"Claim ID: {claim.claim_id}\n"
            f"Claim Text: {claim.claim_text}\n"
            f"Originating Agent: {claim.originating_role} ({claim.originating_agent})\n"
            f"Agent's Supporting Reasoning: {claim.supporting_reasoning or 'None provided.'}\n"
            f"Assumptions Stated: {', '.join(claim.assumptions) if claim.assumptions else 'None stated.'}\n"
            f"Agent-supplied references (not evidence): "
            f"{', '.join(claim.unverified_evidence_references) if claim.unverified_evidence_references else 'None.'}\n"
            f"Available Evidence:\n{ev_text}\n\n"
            f"Global Task Context: {task_context[:500]}\n\n"
            "DELIBERATION TRANSCRIPT (UNVERIFIED CONTEXT; NOT LEDGER EVIDENCE):\n"
            f"{deliberation_context[:6000] if deliberation_context else 'None provided.'}\n\n"
            f"Return a structured evaluation JSON for Claim ID '{claim.claim_id}'."
        )

        try:
            eval_out = await self.client.generate_structured(
                prompt=prompt,
                response_schema=ClaimEvaluationSchema,
                system_instruction=reviewer_system_instruction(self.verification_strategy),
                model=self.model_name,
                temperature=0.1,
            )
            if _normalize_claim_id(eval_out.claim_id) != _normalize_claim_id(claim.claim_id):
                raise ReviewerOutputError()
            return ReviewFeedback(
                claim_id=claim.claim_id,
                decision=eval_out.decision,
                reasoning=eval_out.reasoning,
                critique=eval_out.critique,
                suggested_fix=eval_out.suggested_fix,
                uncertainty_notes=eval_out.uncertainty_notes,
                limitations=eval_out.limitations,
                is_supported_by_evidence=eval_out.is_supported_by_evidence,
                is_evidence_relevant=eval_out.is_evidence_relevant,
                has_contradictions=eval_out.has_contradictions,
                assumptions_presented_as_facts=eval_out.assumptions_presented_as_facts,
                logically_valid=eval_out.logically_valid,
            )
        except LLMStructuredOutputError as structured_error:
            logger.warning(
                "Structured review output was invalid (%s); attempting one bounded same-provider text recovery.",
                type(structured_error).__name__,
            )
            try:
                raw_text = await self.client.generate_text(
                    prompt=prompt + "\nReturn ONLY valid JSON.",
                    system_instruction=reviewer_system_instruction(self.verification_strategy),
                    model=self.model_name,
                    temperature=0.1,
                )
                parsed = parse_json_safely(raw_text)
                evaluation = ClaimEvaluationSchema.model_validate(parsed)
                if _normalize_claim_id(evaluation.claim_id) != _normalize_claim_id(claim.claim_id):
                    raise ReviewerOutputError()
                return ReviewFeedback(
                    claim_id=claim.claim_id,
                    decision=evaluation.decision,
                    reasoning=evaluation.reasoning,
                    critique=evaluation.critique,
                    suggested_fix=evaluation.suggested_fix,
                    uncertainty_notes=evaluation.uncertainty_notes,
                    limitations=evaluation.limitations,
                    is_supported_by_evidence=evaluation.is_supported_by_evidence,
                    is_evidence_relevant=evaluation.is_evidence_relevant,
                    has_contradictions=evaluation.has_contradictions,
                    assumptions_presented_as_facts=evaluation.assumptions_presented_as_facts,
                    logically_valid=evaluation.logically_valid,
                )
            except ReviewerOutputError:
                raise
            except LLMError:
                raise
            except Exception as final_error:
                logger.warning(
                    "Text review recovery was invalid (%s).",
                    type(final_error).__name__,
                )
                raise ReviewerOutputError() from final_error
        except LLMError:
            raise

    async def execute(self, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Generic execution implementation to satisfy BaseAgent contract."""
        self.update_status(AgentStatus.COMPLETED)
        return AgentResponse(
            agent_id=self.agent_id,
            role=self.role,
            task_id=self.assigned_task_id,
            subtask_id=self.assigned_subtask_id,
            content="Adversarial Reviewer initialized and ready for claim audit.",
            status=self.status,
        )
