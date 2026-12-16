import json
import re
import time
from typing import Any, Dict, List, Optional

from agents.base_agent import BaseAgent
from agents.reviewer_agent import GENERAL_KNOWLEDGE_PREFIX
from models.agent_models import AgentConfig, AgentResponse
from models.deliberation_models import DeliberationReport
from models.schemas import AgentStatus, ClaimKind, ClaimStatus
from models.verification_models import Claim, RepairAttempt, VerificationReport
from utils.logger import get_logger
from utils.retry import user_safe_error_message
from verification.claim_extractor import classify_claim_kind

logger = get_logger("synthesizer_agent")


class SynthesizerAgent(BaseAgent):
    """Synthesizer agent responsible for combining accepted specialist findings into a transparent final answer."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Optional[Any] = None,
    ):
        cfg = config or AgentConfig(
            role="Final Synthesizer",
            objective="Synthesize verified specialist outputs into a rigorous, transparent solution.",
            instructions=(
                "Synthesize accepted claims, explicitly exclude rejected claims, "
                "disclose assumptions, and preserve unresolved questions and uncertainties. "
                "Maintain strict evidence provenance: never present ungrounded targets as measured facts."
            ),
        )
        super().__init__(cfg, llm_client=llm_client)
        self.last_error: Optional[Exception] = None

    @staticmethod
    def enforce_verification(
        synthesis: str,
        verification_report: VerificationReport,
        specialist_results: List[Dict[str, Any]],
        *,
        stopped: bool = False,
        failed: bool = False,
        partial: bool = False,
        stop_reason: Optional[str] = None,
        unresolved_questions: Optional[List[str]] = None,
    ) -> tuple[str, Dict[str, Any]]:
        """Render ledger statuses rather than trusting free-form model assertions."""
        claims = (
            verification_report.accepted_claims + verification_report.rejected_claims
            + verification_report.needs_revision_claims + verification_report.unverifiable_claims
            + verification_report.unreviewed_claims
        )
        by_text: Dict[str, List[Claim]] = {}
        for claim in claims:
            by_text.setdefault(" ".join(claim.claim_text.split()).casefold(), []).append(claim)
        status_pattern = re.compile(
            r"\b(?:verified|supported|accepted|rejected|unreviewed|unverifiable|"
            r"needs[_ -]revision)\b", re.IGNORECASE,
        )
        findings = []
        for line in synthesis.splitlines():
            text = line.strip()
            if not text:
                continue
            normalized = " ".join(text.lstrip("-* ").split()).casefold()
            matches = [
                claim for claim_text, group in by_text.items()
                if claim_text and claim_text in normalized
                for claim in group
            ]
            labels = status_pattern.findall(text)
            findings.append({
                "text": text,
                "classification": (
                    "contains_rejected_wording" if any(
                        claim.status == ClaimStatus.REJECTED for claim in matches
                    )
                    else "unverified_status_label" if labels
                    else "exact_supported_claim" if normalized in by_text and all(
                        claim.status == ClaimStatus.SUPPORTED for claim in matches
                    )
                    else "exact_unverified_claim" if normalized in by_text
                    else "contains_ledger_wording" if matches
                    else "unmapped"
                ),
                "matched_claim_ids": [claim.claim_id for claim in matches],
                "matched_statuses": [claim.status for claim in matches],
                "status_labels": labels,
            })

        def display(text: str) -> str:
            return json.dumps(text, ensure_ascii=False)

        def render(items: List[Claim]) -> str:
            return "\n".join(
                f"- [{claim.claim_id}; {claim.status}] {display(claim.claim_text)}"
                + "".join(
                    f"\n  - [UNVERIFIED limitation] {display(note)}"
                    for note in dict.fromkeys([*claim.uncertainty_notes, *claim.limitations])
                )
                for claim in items
            ) or "- None."

        inactive = [
            claim for claim in claims
            if claim.withdrawn or claim.superseded_by_claim_id
        ]
        verified = [
            claim for claim in claims if claim.status == ClaimStatus.SUPPORTED
            and not claim.withdrawn and not claim.superseded_by_claim_id
            and claim.claim_kind not in (ClaimKind.RECOMMENDATION, ClaimKind.ASSUMPTION)
        ]
        rejected = [
            claim for claim in claims
            if claim.status == ClaimStatus.REJECTED
            and not claim.withdrawn and not claim.superseded_by_claim_id
        ]
        unverified = [
            claim for claim in claims
            if claim.status not in (ClaimStatus.SUPPORTED, ClaimStatus.REJECTED)
            and not claim.withdrawn and not claim.superseded_by_claim_id
        ]
        proposals = [
            claim.claim_text for claim in claims
            if claim.status != ClaimStatus.REJECTED
            and not claim.withdrawn and not claim.superseded_by_claim_id
            and claim.claim_kind in (ClaimKind.RECOMMENDATION, ClaimKind.ASSUMPTION)
        ]
        inactive_text = "\n".join(
            f"- [{'WITHDRAWN' if claim.withdrawn else 'SUPERSEDED'}; {claim.claim_id}] "
            f"{display(claim.claim_text)}"
            + (
                f" | replaced by {claim.superseded_by_claim_id}"
                if claim.superseded_by_claim_id else ""
            )
            for claim in inactive
        )
        inactive_claim_text = {
            " ".join(claim.claim_text.split()).casefold()
            for claim in inactive
        }
        rejected_text = {
            *(" ".join(claim.claim_text.split()).casefold() for claim in rejected),
            *inactive_claim_text,
        }
        for result in specialist_results:
            for value in [*(result.get("assumptions") or []), *(result.get("findings") or [])]:
                if not isinstance(value, str) or not value.strip():
                    continue
                if value in (result.get("assumptions") or []) or classify_claim_kind(value) in (
                    ClaimKind.RECOMMENDATION, ClaimKind.ASSUMPTION,
                ):
                    if " ".join(value.split()).casefold() not in rejected_text:
                        proposals.append(value)
        model_proposals = [
            item["text"] for item in findings
            if not item["status_labels"]
            and item["classification"] != "contains_rejected_wording"
            and classify_claim_kind(item["text"]) in (ClaimKind.RECOMMENDATION, ClaimKind.ASSUMPTION)
            and " ".join(item["text"].split()).casefold() not in inactive_claim_text
        ]
        unverified_model_text = [
            item["text"] for item in findings
            if not item["status_labels"]
            and item["classification"] in {"unmapped", "contains_ledger_wording"}
            and item["text"] not in model_proposals
        ]
        proposal_text = "\n".join(
            f"- [UNVERIFIED proposal] {display(text)}" for text in dict.fromkeys(proposals)
        )
        model_proposal_text = "\n".join(
            f"- [UNVERIFIED model text; may contain unsupported assertions] {display(text)}"
            for text in dict.fromkeys(model_proposals) if text not in proposals
        )
        proposal_text = "\n".join(filter(None, (proposal_text, model_proposal_text))) or "- None recorded."
        uncertainties = "\n".join(
            f"- [UNVERIFIED model text; may contain unsupported assertions] {display(text)}"
            for text in dict.fromkeys(unverified_model_text)
        )
        questions = "\n".join(
            f"- [UNVERIFIED question] {display(question)}"
            for question in dict.fromkeys(unresolved_questions or [])
        )
        heading = ""
        if failed:
            heading = "# Execution Failure Report\n\n### Status: FAILED\n\n"
        elif stopped:
            heading = "# Execution Stopped Safely\n\n"
        elif partial:
            heading = "# Partial Execution\n\n"
        if stop_reason:
            if stop_reason not in synthesis:
                heading += f"Execution notice: {display(stop_reason)}\n\n"
        answer = heading + (
            "## Verified findings\n"
            "The following claims were supported by MEDHA's review; support is not proof of truth.\n"
            f"{render(verified)}\n\n"
            "## Unverified assertions\n"
            "These claims and model text are not established; status-labelled or rejected wording "
            "that could not be safely presented was withheld.\n"
            f"{render(unverified)}"
            + (f"\n{uncertainties}" if uncertainties else "")
            + "\n\n"
            "## Rejected claims\n"
            f"{render(rejected)}\n\n"
            + (
                "## Withdrawn or superseded claims\n"
                "These are retained for audit history and are not active findings.\n"
                f"{inactive_text}\n\n"
                if inactive_text else ""
            )
            + "## Recommendations and assumptions\n"
            "These are proposals, not verified facts.\n"
            f"{proposal_text}\n\n"
            "## Unresolved questions\n"
            f"{questions or '- None recorded.'}"
        )
        return answer, {
            "method": "ledger_only_fail_closed",
            "original_synthesis_unverified": synthesis,
            "findings": findings,
            "limitation": "Exact text matching does not establish semantic equivalence; retained model text is unverified.",
        }

    async def synthesize(
        self,
        task_description: str,
        specialist_results: List[Dict[str, Any]],
        verification_report: VerificationReport,
        unresolved_questions: List[str],
        partial_execution_notice: Optional[str] = None,
        deliberation_report: Optional[DeliberationReport] = None,
        review_performed: bool = True,
    ) -> str:
        """Produce the final transparent synthesized answer."""
        self.update_status(AgentStatus.EXECUTING)
        start_time = time.perf_counter()
        self.last_error = None

        logger.info(f"Synthesizer synthesizing {len(specialist_results)} specialist results...")

        support_rate_text = (
            f"{verification_report.support_rate:.1f}%"
            if verification_report.support_rate is not None
            else "N/A (no claims reviewed)"
        )

        # Format accepted claims
        accepted_text = "\n".join(
            self._format_claim(c)
            + (
                " | basis: GENERAL KNOWLEDGE (not externally evidenced)"
                if GENERAL_KNOWLEDGE_PREFIX in (c.reviewer_feedback or "")
                else ""
            )
            for c in verification_report.accepted_claims
        ) or "None explicitly accepted."

        # Format rejected / excluded claims
        rejected_text = "\n".join(
            f"- [REJECTED] {self._format_claim(c)} | Reason: {c.reviewer_feedback or 'Unsupported'}"
            for c in verification_report.rejected_claims
        ) or "None rejected."

        # Format needs revision / unverifiable claims
        needs_rev_text = "\n".join(
            f"- [NEEDS REVISION] {self._format_claim(c)}"
            for c in verification_report.needs_revision_claims
        ) or "None pending revision."

        unverifiable_text = "\n".join(
            f"- [UNVERIFIABLE] {self._format_claim(c)} | Note: {c.reviewer_feedback or 'Unverifiable'}"
            for c in verification_report.unverifiable_claims
            if not c.withdrawn and not c.superseded_by_claim_id
        ) or "None unverifiable."

        # Format unreviewed claims (interrupted before review)
        unreviewed_text = "\n".join(
            f"- [UNREVIEWED] {self._format_claim(c)} | Note: {c.reviewer_feedback or 'Not audited due to audit interruption'}"
            for c in verification_report.unreviewed_claims
            if not c.withdrawn and not c.superseded_by_claim_id
        ) or "None unreviewed."
        inactive_lifecycle_text = "\n".join(
            f"- [{'WITHDRAWN' if claim.withdrawn else 'SUPERSEDED'}; {claim.claim_id}] "
            f"{self._format_claim(claim)}"
            + (
                f" | replaced by {claim.superseded_by_claim_id}"
                if claim.superseded_by_claim_id else ""
            )
            for claim in (
                verification_report.accepted_claims
                + verification_report.rejected_claims
                + verification_report.needs_revision_claims
                + verification_report.unverifiable_claims
                + verification_report.unreviewed_claims
            )
            if claim.withdrawn or claim.superseded_by_claim_id
        ) or "None."

        deterministic_checks_text = "\n".join(
            f"- [{check.outcome}] {check.checker} for claim {check.claim_id}: "
            f"{'; '.join(check.findings) or 'No deterministic issue found.'}"
            for check in verification_report.deterministic_checks
        ) or "None recorded."

        # Format repairs
        repairs_text = "\n".join(
            f"- [Repaired Claim {r.claim_id}]: Original '{r.original_claim_text}' -> Revised: '{r.revised_claim_text}'"
            for r in verification_report.repair_history if r.revised_claim_text
        ) or "No repairs performed."
        repair_summary = verification_report.repair_summary
        if repair_summary is not None:
            repairs_text += (
                f"\nRepair summary: eligible={repair_summary.eligible_claims}, "
                f"attempts={repair_summary.attempts}, successful={repair_summary.successful_corrections}, "
                f"rejected outputs={repair_summary.rejected_outputs}, "
                f"still needing revision={repair_summary.needs_revision}, "
                f"unrepaired={repair_summary.unrepaired_claims}, "
                f"provider requests={repair_summary.provider_requests}, "
                f"reported tokens={repair_summary.reported_tokens if repair_summary.reported_tokens is not None else 'unavailable'}."
            )

        # Format specialist deliverables
        def build_specialist_text(deliverable_cap: Optional[int]) -> str:
            text = ""
            for s in specialist_results:
                if review_performed:
                    text += (
                        f"\n\n### Specialist: {s.get('role')} (Subtask: {s.get('subtask_id')})\n"
                        f"Status: {s.get('status', 'UNKNOWN')}\n"
                        "Unreviewed source narrative omitted. Specialist constraint assessments below are "
                        "unverified comparison aids, not evidence:\n"
                        + "\n".join(
                            f"- [UNVERIFIED] {finding}"
                            for finding in s.get("findings", [])
                            if isinstance(finding, str)
                            and finding.startswith("Hard-constraint assessment:")
                        )
                        + "\nUse only claim-level verification results below for factual conclusions.\n"
                    )
                    continue
                output = s.get("output", "") or ""
                if deliverable_cap is not None and len(output) > deliverable_cap:
                    output = output[:deliverable_cap].rstrip() + "\n...[deliverable truncated to fit the model context]"
                text += (
                    f"\n\n### Specialist: {s.get('role')} (Subtask: {s.get('subtask_id')})\n"
                    f"Status: {s.get('status', 'UNKNOWN')}\n"
                    "All content below is unreviewed and must not be presented as verified.\n"
                    f"Findings: {json.dumps(s.get('findings', []))}\n"
                    f"Assumptions: {json.dumps(s.get('assumptions', []))}\n"
                    f"Deliverable Details:\n{output}\n"
                )
            return text

        questions_text = "\n".join(f"- {q}" for q in unresolved_questions) or "None recorded."

        partial_notice_str = f"\n\n### NOTICE:\n{partial_execution_notice}\n" if partial_execution_notice else ""
        deliberation_text = self._format_deliberation_report(deliberation_report, verification_report)
        if review_performed:
            review_status_text = (
                f"Official support rate: {support_rate_text}. "
                f"Reviewed: {verification_report.reviewed_claim_count} of {verification_report.total_claims}; "
                f"accepted: {verification_report.accepted_count}, "
                f"rejected: {verification_report.rejected_count}, "
                f"needs revision: {verification_report.needs_revision_count}, "
                f"unverifiable: {verification_report.unverifiable_count}, "
                f"unreviewed: {verification_report.unreviewed_count}. "
                "Support rate measures reviewed-claim evidence support, not factual accuracy. "
                f"{verification_report.summary_message or 'No audit status available.'}"
            )
            claim_guidance = (
                "For external factual conclusions, use ACCEPTED claims and reference claim IDs where helpful. "
                "Facts and constraints explicitly stated in the original task may be used only as scenario premises, "
                "attributed to the task and not described as independently verified. Do NOT include rejected claims "
                "as facts; disclose what was rejected or unverified and why."
            )
            audit_guidance = (
                f"Under Evidence & Verification Audit, report the official Claim Support Rate "
                f"({support_rate_text}) and exact claim counts. Explain any verification unavailability."
            )
            audit_heading = "Evidence & Verification Audit"
            final_request = "synthesize the final, comprehensive, and evidence-traceable response"
        else:
            review_status_text = (
                "Adversarial claim review and repair were disabled. "
                "All extracted claims remain unreviewed; no support rate was calculated."
            )
            claim_guidance = (
                "Use specialist outputs as unreviewed contributions, not verified facts. "
                "Clearly label assumptions, recommendations, and unresolved points."
            )
            audit_guidance = (
                "State that adversarial review was not performed. Do not claim independent verification, "
                "cite a support rate, or call specialist-generated specifications provided facts."
            )
            audit_heading = "Unreviewed Claims & Limitations"
            final_request = "synthesize a practical response while clearly labeling it unreviewed"

        system_instruction = (
            "You are the Lead Synthesizer for MEDHA (Multi-Agent Evidence-Driven Architecture).\n"
            "Your objective is to craft a transparent final answer to the user's task.\n\n"
            "SYNTHESIS GUIDELINES:\n"
            "1. Coherent Integration: Harmonize specialist contributions into an actionable, comprehensive solution.\n"
            f"2. Claim treatment: {claim_guidance}\n"
            "4. Transparent Uncertainty: Do not paper over disagreements or unknowns. Emphasize unresolved questions.\n"
            f"5. Review status: {audit_guidance} {review_status_text}\n"
            "6. Strict Evidence Provenance: Distinguish actual external evidence from assumptions and proposed design targets. "
            "Model agreement or reviewer acceptance alone confirms logical soundness, not empirical reality. "
            "Never present assumptions or proposed metrics as verified experimental measurements.\n"
            "7. Constraint check: before any recommendation, enumerate every explicit hard constraint in the original "
            "task and assess every option as SATISFIED, VIOLATED, or UNKNOWN using only supplied facts and accepted "
            "claims. Check specialist constraint assessments against the original task; they are not evidence. "
            "UNKNOWN is not satisfied. If any mandatory constraint cannot be established, say feasibility is unknown "
            "and do not present an unconditional recommendation.\n"
            "8. Deliberation context is not evidence. Use the independent VerificationReport status for each claim; "
            "present unresolved disagreements separately and never promote consensus.\n"
            f"9. Structure: Start with a '## Direct Answer' section that answers the ORIGINAL USER TASK exactly in the "
            f"format and length it requests (e.g. 'one sentence each', a list, a number); keep it short. Then use clean "
            f"Markdown headers ({audit_heading}, Operating Assumptions, Unresolved Edge Cases) and add "
            "Architecture/Solution Design only if the task asks for a design.\n"
            "10. Accepted claims marked 'basis: GENERAL KNOWLEDGE' were accepted as well-established knowledge without "
            "external evidence. Describe them as 'accepted as general knowledge', never as evidence-backed, "
            "evidence-grounded, or independently verified."
        )

        if review_performed:
            review_details = (
                f"VERIFICATION STATUS:\n"
                f"- Official Support Rate: {support_rate_text}\n"
                "- Support rate measures evidence support among reviewed claims; it is not factual accuracy.\n"
                f"- Total extracted claims: {verification_report.total_claims}; "
                f"reviewed: {verification_report.reviewed_claim_count}\n"
                f"- Verification Availability: {verification_report.summary_message or 'No audit status available.'}\n"
                f"- Accepted Claims ({len(verification_report.accepted_claims)}):\n{accepted_text}\n\n"
                f"- Rejected Claims ({len(verification_report.rejected_claims)}):\n{rejected_text}\n\n"
                f"- Needs Revision Claims ({len(verification_report.needs_revision_claims)}):\n{needs_rev_text}\n\n"
                f"- Unverifiable Claims ({len(verification_report.unverifiable_claims)}):\n{unverifiable_text}\n\n"
                f"- Unreviewed Claims ({len(verification_report.unreviewed_claims)}):\n{unreviewed_text}\n\n"
                f"- Withdrawn or superseded claims (inactive; retained for audit):\n"
                f"{inactive_lifecycle_text}\n\n"
                f"- Deterministic Checks (separate from LLM verdicts):\n{deterministic_checks_text}\n\n"
                f"- Repaired Claims ({len(verification_report.repair_history)}):\n{repairs_text}\n\n"
            )
        else:
            review_details = (
                "CLAIM REVIEW STATUS:\n"
                "- Adversarial review and repair: not performed\n"
                "- All extracted claims are unreviewed and must not be presented as verified\n"
                f"- Unreviewed claims ({len(verification_report.unreviewed_claims)}):\n{unreviewed_text}\n\n"
                f"- Withdrawn or superseded claims (inactive; retained for audit):\n"
                f"{inactive_lifecycle_text}\n\n"
            )
        prompt_head = (
            f"ORIGINAL USER TASK:\n{task_description}\n"
            f"{partial_notice_str}\n"
            f"{review_details}"
        )

        def build_prompt(deliverable_cap: Optional[int], deliberation_cap: Optional[int]) -> str:
            deliberation = deliberation_text
            if deliberation_cap is not None and len(deliberation) > deliberation_cap:
                deliberation = deliberation[:deliberation_cap].rstrip() + "\n...[transcript truncated]"
            return (
                prompt_head
                + f"DELIBERATION TRANSCRIPT (UNVERIFIED CONTEXT, NOT EVIDENCE):\n{deliberation}\n\n"
                f"SPECIALIST CONTRIBUTIONS:\n{build_specialist_text(deliverable_cap)}\n\n"
                f"UNRESOLVED QUESTIONS & RISKS:\n{questions_text}\n\n"
                f"Please {final_request} for the user."
            )

        prompt = build_prompt(3000, 3000)

        try:
            with self.client.get_token_tracker().call_context(
                agent_id=self.agent_id,
                agent_role=self.role,
                stage="synthesis",
            ):
                final_answer = await self.client.generate_text(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    model=self.model_name,
                    temperature=self.temperature,
                )
        except Exception as e:
            self.last_error = e
            logger.error("Synthesizer failed to generate final text (%s).", type(e).__name__)
            final_answer = self._build_deterministic_fallback(
                specialist_results=specialist_results,
                verification_report=verification_report,
                unresolved_questions=unresolved_questions,
                partial_execution_notice=partial_execution_notice,
                synthesis_error=e,
                deliberation_report=deliberation_report,
            )

        duration = round(time.perf_counter() - start_time, 3)
        self.last_execution_duration = duration
        self.update_status(AgentStatus.COMPLETED)

        logger.info(f"Synthesizer completed final answer in {duration}s ({len(final_answer)} chars).")
        return final_answer

    @staticmethod
    def _build_deterministic_fallback(
        specialist_results: List[Dict[str, Any]],
        verification_report: VerificationReport,
        unresolved_questions: List[str],
        partial_execution_notice: Optional[str],
        synthesis_error: Exception,
        deliberation_report: Optional[DeliberationReport] = None,
    ) -> str:
        def claim_list(claims: List[Claim]) -> str:
            formatted = []
            for claim in claims:
                provenance = claim.source_provenance or [{
                    "agent_id": claim.originating_agent,
                    "role": claim.originating_role,
                    "subtask_id": claim.subtask_id,
                }]
                sources = "; ".join(
                    f"{source.get('role', '')} ({source.get('agent_id', '')}, "
                    f"{source.get('subtask_id', '')})"
                    for source in provenance
                )
                evidence = ", ".join(claim.evidence_references) or "none"
                formatted.append(
                    f"- [{claim.claim_id}] status={claim.status}; sources=[{sources}]; "
                    f"evidence_references=[{evidence}]: {claim.claim_text}"
                )
            return "\n".join(formatted) or "- None."

        all_claims = (
            verification_report.accepted_claims
            + verification_report.rejected_claims
            + verification_report.needs_revision_claims
            + verification_report.unverifiable_claims
            + verification_report.unreviewed_claims
        )
        targets = [claim for claim in all_claims if claim.claim_kind == ClaimKind.PROPOSED_TARGET]
        measurements = [claim for claim in all_claims if claim.claim_kind == ClaimKind.EMPIRICAL_RESULT]
        target_texts = [claim.claim_text for claim in targets]
        measurement_texts = [claim.claim_text for claim in measurements]
        recommendations: List[str] = []
        assumptions: List[str] = []
        specialist_sections: List[str] = []

        for specialist in specialist_results:
            findings = specialist.get("findings", [])
            specialist_sections.append(
                f"### {specialist.get('role', 'Unknown specialist')} "
                f"({specialist.get('subtask_id', 'unknown')})\n"
                f"Status: {specialist.get('status', 'UNKNOWN')}\n\n"
                "Unverified findings:\n"
                + ("\n".join(f"- {finding}" for finding in findings) or "- None.")
                + "\n\nUnverified pre-identified claims:\n"
                + ("\n".join(f"- {text}" for text in specialist.get("claims", [])) or "- None.")
                + "\n\nUnverified deliverable:\n"
                + (specialist.get("output") or "None.")
            )
            assumptions.extend(specialist.get("assumptions", []))
            for text in list(findings) + list(specialist.get("claims", [])):
                kind = classify_claim_kind(text, specialist.get("assumptions", []))
                if kind == ClaimKind.PROPOSED_TARGET:
                    target_texts.append(text)
                elif kind == ClaimKind.EMPIRICAL_RESULT:
                    measurement_texts.append(text)
                elif kind == ClaimKind.RECOMMENDATION:
                    recommendations.append(text)
                elif kind == ClaimKind.ASSUMPTION:
                    assumptions.append(text)

        recommendations.extend(
            claim.claim_text for claim in all_claims if claim.claim_kind == ClaimKind.RECOMMENDATION
        )
        assumptions.extend(
            claim.claim_text for claim in all_claims if claim.claim_kind == ClaimKind.ASSUMPTION
        )

        support_rate = (
            f"{verification_report.support_rate:.1f}%"
            if verification_report.support_rate is not None
            else "N/A (no claims reviewed)"
        )
        notice = partial_execution_notice or "No separate interruption notice was recorded."
        questions = "\n".join(f"- {question}" for question in unresolved_questions) or "- None recorded."
        deliberation_text = SynthesizerAgent._format_deliberation_report(
            deliberation_report,
            verification_report,
        )

        return (
            "# Deterministic Synthesis Report\n\n"
            "**UNVERIFIED COMPILATION:** All specialist-generated content below is unverified unless explicitly "
            "listed in the review status section. Reviewer acceptance does not establish empirical results or "
            "replace missing external evidence.\n\n"
            + SynthesizerAgent._fallback_direct_answer(specialist_results)
            + "### Interruption\n"
            f"- Synthesis generation failed: {type(synthesis_error).__name__}: "
            f"{user_safe_error_message(synthesis_error)}\n"
            f"- Verification / execution status: {verification_report.summary_message or 'Unavailable.'}\n"
            f"- Execution notice: {notice}\n\n"
            "### Specialist Contributions (Unverified)\n"
            + ("\n\n".join(specialist_sections) or "No specialist output was available.")
            + "\n\n### Assumptions (Unverified)\n"
            + ("\n".join(f"- {item}" for item in dict.fromkeys(assumptions)) or "- None recorded.")
            + "\n\n### Recommendations (Unverified)\n"
            + ("\n".join(f"- {item}" for item in dict.fromkeys(recommendations)) or "- None recorded.")
            + "\n\n### Proposed Performance Targets (Not Measurements)\n"
            + ("\n".join(f"- {text}" for text in dict.fromkeys(target_texts)) or "- None.")
            + "\n\n### Specialist-Reported Empirical Results (Unverified)\n"
            + ("\n".join(f"- {text}" for text in dict.fromkeys(measurement_texts)) or "- None.")
            + "\n\n### Verification Audit\n"
            + f"- Support rate: {support_rate}\n"
            + f"- Reviewed / supported: {claim_list(verification_report.accepted_claims)}\n"
            + f"- Rejected: {claim_list(verification_report.rejected_claims)}\n"
            + f"- Unverifiable: {claim_list(verification_report.unverifiable_claims)}\n"
            + f"- Unreviewed: {claim_list(verification_report.unreviewed_claims)}\n"
            + "- Deterministic checks (separate from the LLM reviewer):\n"
            + ("\n".join(
                f"  - [{check.outcome}] {check.checker} for {check.claim_id}: "
                f"{'; '.join(check.findings) or 'No issue found.'}"
                for check in verification_report.deterministic_checks
            ) or "  - None.")
            + "\n"
            + f"- Needs revision: {claim_list(verification_report.needs_revision_claims)}\n\n"
            "### Deliberation Transcript (Unverified Context; Not Evidence)\n"
            + deliberation_text
            + "\n\n"
            "### Unresolved Questions\n"
            + questions
        )

    @staticmethod
    def _fallback_direct_answer(specialist_results: List[Dict[str, Any]]) -> str:
        """Use the last completed specialist deliverable (usually the integrating step) as an unverified answer."""
        for specialist in reversed(specialist_results):
            output = (specialist.get("output") or "").strip()
            if not output or not str(specialist.get("status", "")).endswith("COMPLETED") or specialist.get("error"):
                continue
            body_lines = []
            for line in output.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    line = f"**{stripped.lstrip('#').strip()}**"
                elif stripped == "---":
                    line = ""
                body_lines.append(line.rstrip())
            return (
                "## Direct Answer\n"
                f"_Unverified: final synthesis failed, so this is the deliverable of "
                f"{specialist.get('role', 'a specialist')} ({specialist.get('subtask_id', 'unknown')})._\n\n"
                + "\n".join(body_lines).strip()
                + "\n\n---\n\n"
            )
        return ""

    @staticmethod
    def _format_claim(claim: Claim) -> str:
        provenance = claim.source_provenance or [{
            "agent_id": claim.originating_agent,
            "role": claim.originating_role,
            "subtask_id": claim.subtask_id,
        }]
        sources = "; ".join(
            f"{item.get('role', '')} ({item.get('agent_id', '')}, {item.get('subtask_id', '')})"
            for item in provenance
        )
        unverified_refs = ", ".join(claim.unverified_evidence_references) or "none"
        uncertainty = "; ".join(claim.uncertainty_notes) or "none recorded"
        limitations = "; ".join(claim.limitations) or "none recorded"
        return (
            f"[Claim {claim.claim_id}] ({claim.originating_role}; sources: {sources}) "
            f"{claim.claim_text} | unverified agent references: {unverified_refs} | "
            f"uncertainty: {uncertainty} | limitations: {limitations}"
        )

    @staticmethod
    def _format_deliberation_report(
        deliberation_report: Optional[DeliberationReport],
        verification_report: VerificationReport,
    ) -> str:
        if deliberation_report is None:
            return "No deliberation report was produced."

        claim_statuses = {
            claim.claim_id: claim.status
            for claim in (
                verification_report.accepted_claims
                + verification_report.rejected_claims
                + verification_report.needs_revision_claims
                + verification_report.unverifiable_claims
                + verification_report.unreviewed_claims
            )
        }
        lines = [f"Termination reason: {deliberation_report.termination_reason}"]
        for exchange in deliberation_report.exchanges:
            lines.append(
                f"- Exchange {exchange.exchange_id}; response message {exchange.response_message_id}; "
                f"trigger={exchange.trigger_type}; claim_reference={exchange.claim_reference or 'none'}"
            )
            if exchange.response_content:
                lines.append(f"  Response (unverified): {exchange.response_content}")
            for index, text in enumerate(exchange.introduced_claims):
                claim_id = exchange.introduced_claim_ids[index] if index < len(exchange.introduced_claim_ids) else None
                status = claim_statuses.get(claim_id) if claim_id else None
                label = str(status) if status is not None else "UNREGISTERED / UNREVIEWED"
                lines.append(f"  Deliberation-introduced claim [{claim_id or 'no ledger ID'}; {label}]: {text}")
            lines.extend(f"  Clarification (unverified): {text}" for text in exchange.clarifications)
            if exchange.evidence_references:
                lines.append(
                    "  Agent-supplied evidence references (UNVERIFIED, not ledger evidence): "
                    + ", ".join(exchange.evidence_references)
                )
            lines.extend(f"  Unresolved question: {item}" for item in exchange.unresolved_questions)
            if exchange.disagreement:
                lines.append("  Unresolved disagreement: specialist disagreement is not a factual conclusion.")
            if exchange.diagnostic:
                lines.append(f"  Diagnostic: {exchange.diagnostic}")
        lines.extend(
            f"- Suppressed {item.trigger_type} trigger for {item.claim_reference or 'unreferenced claim'}: {item.reason}"
            for item in deliberation_report.suppressed_triggers
        )
        lines.extend(f"- Unresolved disagreement: {item}" for item in deliberation_report.unresolved_disagreements)
        lines.extend(f"- Unresolved deliberation question: {item}" for item in deliberation_report.unresolved_questions)
        lines.extend(f"- Deliberation diagnostic: {item}" for item in deliberation_report.diagnostics)
        return "\n".join(lines)

    async def execute(self, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Generic execution implementation to satisfy BaseAgent contract."""
        self.update_status(AgentStatus.COMPLETED)
        return AgentResponse(
            agent_id=self.agent_id,
            role=self.role,
            task_id=self.assigned_task_id,
            subtask_id=self.assigned_subtask_id,
            content="Synthesizer initialized.",
            status=self.status,
        )
