import hashlib
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from config.settings import (
    MAX_DELIBERATION_MESSAGES,
    MAX_DELIBERATION_MESSAGES_PER_AGENT,
    MAX_DELIBERATION_ROUNDS,
    MAX_EXCHANGES_PER_CLAIM,
)
from models.deliberation_models import (
    DeliberationDiscussion,
    DeliberationPlan,
    DeliberationPriority,
    DeliberationReport,
    DeliberationTerminationReason,
    DeliberationTrigger,
    DeliberationTriggerType,
)
from models.execution_policy import ExecutionModeContract
from models.schemas import ClaimKind, TaskStatus
from models.task_models import TaskPlan, TaskResult
from models.verification_models import Claim, Evidence, ReviewFeedback
from utils.logger import get_logger
from verification.claim_extractor import classify_claim_kind

logger = get_logger("deliberation_policy")

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?", re.IGNORECASE)
_NEGATION_TERMS = {"not", "no", "never", "without", "cannot", "can't", "isn't", "doesn't", "fails"}
_STOP_WORDS = {
    "a", "an", "and", "are", "be", "by", "for", "from", "in", "is", "of", "on",
    "or", "that", "the", "to", "with", "this", "will", "would", "should", "can",
}


def temporary_claim_reference(execution_id: str, subtask_id: str, index: int) -> str:
    """Return the stable pre-ledger reference used by deliberation triggers."""
    return f"claim:{execution_id}:{subtask_id}:{index}"


class DeliberationPolicy:
    """Deterministically identify relevant, bounded deliberation triggers.

    This class does not publish messages, invoke agents, call an LLM, or change
    verification state. Temporary claim references map to ledger claims later by
    execution ID, subtask ID, and original claim index.
    """

    def __init__(
        self,
        max_rounds: int = MAX_DELIBERATION_ROUNDS,
        max_exchanges_per_claim: int = MAX_EXCHANGES_PER_CLAIM,
        max_messages_per_execution: int = MAX_DELIBERATION_MESSAGES,
        max_messages_per_agent: int = MAX_DELIBERATION_MESSAGES_PER_AGENT,
    ):
        if min(
            max_rounds,
            max_exchanges_per_claim,
            max_messages_per_execution,
            max_messages_per_agent,
        ) < 1:
            raise ValueError("Deliberation limits must be positive.")
        self.max_rounds = max_rounds
        self.max_exchanges_per_claim = max_exchanges_per_claim
        self.max_messages_per_execution = max_messages_per_execution
        self.max_messages_per_agent = max_messages_per_agent

    def evaluate(
        self,
        execution_id: str,
        plan: TaskPlan,
        task_results: Sequence[TaskResult],
        *,
        claims: Optional[Sequence[Claim]] = None,
        evidence: Optional[Sequence[Evidence]] = None,
        reviews: Optional[Sequence[ReviewFeedback]] = None,
        round_number: int = 1,
        existing_triggers: Optional[Sequence[DeliberationTrigger]] = None,
        current_message_count: int = 0,
        exchanges_by_claim: Optional[Dict[str, int]] = None,
    ) -> DeliberationReport:
        """Evaluate one bounded policy pass and return serializable triggers."""
        triggers = self.evaluate_triggers(
            execution_id,
            plan,
            task_results,
            claims=claims,
            evidence=evidence,
            reviews=reviews,
            round_number=round_number,
            existing_triggers=existing_triggers,
            current_message_count=current_message_count,
            exchanges_by_claim=exchanges_by_claim,
        )
        warranted = [trigger for trigger in triggers if trigger.deliberation_warranted]
        termination = (
            DeliberationTerminationReason.NO_RELEVANT_TRIGGER
            if not warranted
            else None
        )
        return DeliberationReport(
            execution_id=execution_id,
            triggered=bool(warranted),
            triggers=triggers,
            termination_reason=termination,
            total_messages=current_message_count + len(warranted),
        )

    def evaluate_triggers(
        self,
        execution_id: str,
        plan: TaskPlan,
        task_results: Sequence[TaskResult],
        *,
        claims: Optional[Sequence[Claim]] = None,
        evidence: Optional[Sequence[Evidence]] = None,
        reviews: Optional[Sequence[ReviewFeedback]] = None,
        round_number: int = 1,
        existing_triggers: Optional[Sequence[DeliberationTrigger]] = None,
        current_message_count: int = 0,
        exchanges_by_claim: Optional[Dict[str, int]] = None,
    ) -> List[DeliberationTrigger]:
        if round_number > self.max_rounds or current_message_count >= self.max_messages_per_execution:
            return []

        completed = [
            result for result in task_results
            if result.status == TaskStatus.COMPLETED and not result.error
        ]
        if len(completed) < 1:
            return []

        result_by_subtask = {result.subtask_id: result for result in completed}
        subtask_by_id = {subtask.id: subtask for subtask in plan.subtasks}
        existing_keys = {
            self._trigger_key(trigger.trigger_type, trigger.claim_reference, trigger.source_agent_id, trigger.target_agent_id)
            for trigger in (existing_triggers or [])
        }
        exchanges_by_claim = exchanges_by_claim or {}
        triggers: List[DeliberationTrigger] = []
        agent_counts: Counter[str] = Counter()

        def add_trigger(
            trigger_type: DeliberationTriggerType,
            source: TaskResult,
            target: TaskResult,
            claim_reference: Optional[str],
            reason: str,
            claim_text: Optional[str] = None,
            related_reference: Optional[str] = None,
            evidence_ids: Optional[List[str]] = None,
            priority: DeliberationPriority = DeliberationPriority.MEDIUM,
        ) -> None:
            if len(triggers) + current_message_count >= self.max_messages_per_execution:
                return
            if agent_counts[source.agent_id] >= self.max_messages_per_agent:
                return
            if claim_reference and exchanges_by_claim.get(claim_reference, 0) >= self.max_exchanges_per_claim:
                return
            if trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM:
                normalized_text = self._normalize_exact_text(claim_text or reason)
                source_references = self._source_reference_identifiers(source, target)
                duplicate = next((
                    existing for existing in triggers
                    if existing.trigger_type == trigger_type
                    and existing.source_agent_id == source.agent_id
                    and existing.target_agent_id == target.agent_id
                    and self._normalize_exact_text(existing.related_claim_text or existing.reason) == normalized_text
                ), None)
                if duplicate is not None:
                    if (
                        claim_reference
                        and claim_reference != duplicate.claim_reference
                        and claim_reference not in duplicate.related_claim_references
                    ):
                        duplicate.related_claim_references.append(claim_reference)
                    for reference in source_references:
                        if reference not in duplicate.source_references:
                            duplicate.source_references.append(reference)
                    return
            key = self._trigger_key(trigger_type, claim_reference, source.agent_id, target.agent_id)
            if key in existing_keys or any(
                self._trigger_key(item.trigger_type, item.claim_reference, item.source_agent_id, item.target_agent_id) == key
                for item in triggers
            ):
                return
            source_subtask = subtask_by_id.get(source.subtask_id)
            target_subtask = subtask_by_id.get(target.subtask_id)
            if source_subtask and target.subtask_id in source_subtask.dependencies:
                target_rationale = f"Target is a declared dependency ({target.subtask_id}) of the source subtask."
            elif target_subtask and source.subtask_id in target_subtask.dependencies:
                target_rationale = f"Target subtask ({target.subtask_id}) declares the source as a dependency."
            else:
                overlap = self._overlap(
                    claim_text or reason,
                    target.role + " " + (target_subtask.objective if target_subtask else "")
                    + " " + " ".join(target.findings),
                )
                target_rationale = f"Target selected by relevant scope overlap ({overlap} shared terms)."
            triggers.append(
                DeliberationTrigger(
                    trigger_id="trigger_" + hashlib.sha256(
                        "\0".join((execution_id, trigger_type.value, claim_reference or "",
                                   source.agent_id, target.agent_id,
                                   self._normalize_exact_text(claim_text or reason))).encode("utf-8")
                    ).hexdigest()[:24],
                    execution_id=execution_id,
                    trigger_type=trigger_type,
                    claim_reference=claim_reference,
                    source_agent_id=source.agent_id,
                    target_agent_id=target.agent_id,
                    source_subtask_id=source.subtask_id,
                    target_subtask_id=target.subtask_id,
                    source_references=self._source_reference_identifiers(source, target),
                    related_claim_references=[related_reference] if related_reference else [],
                    related_claim_ids=[
                        reference for reference in (claim_reference, related_reference)
                        if reference and not reference.startswith("claim:")
                    ],
                    related_evidence_ids=list(dict.fromkeys(evidence_ids or [])),
                    relevant_agent_ids=list(dict.fromkeys([source.agent_id, target.agent_id])),
                    deliberation_warranted=source.agent_id != target.agent_id,
                    priority=priority,
                    reason=reason,
                    target_selection_rationale=target_rationale,
                    related_claim_text=claim_text,
                    round_number=round_number,
                )
            )
            agent_counts[source.agent_id] += 1

        claim_entries = self._claim_entries(execution_id, completed, claims)

        # Related contradictory claims only: overlap plus numeric or polarity conflict.
        for left_index, left in enumerate(claim_entries):
            for right in claim_entries[left_index + 1:]:
                if left["result"].agent_id == right["result"].agent_id:
                    continue
                if not self._related(left["text"], right["text"]):
                    continue
                if not self._contradictory(left["text"], right["text"]):
                    continue
                add_trigger(
                    DeliberationTriggerType.CONFLICTING_CLAIMS,
                    left["result"],
                    right["result"],
                    left["reference"],
                    "Related claims have conflicting numeric or polarity assertions.",
                    left["text"],
                    related_reference=right["reference"],
                    priority=DeliberationPriority.HIGH,
                )
                left_task = subtask_by_id.get(left["result"].subtask_id)
                right_task = subtask_by_id.get(right["result"].subtask_id)
                if ((left_task and right["result"].subtask_id in left_task.dependencies)
                        or (right_task and left["result"].subtask_id in right_task.dependencies)):
                    add_trigger(
                        DeliberationTriggerType.DEPENDENCY_INCONSISTENCY,
                        left["result"], right["result"], left["reference"],
                        "A dependent finding conflicts with its upstream specialist's claim.",
                        left["text"], related_reference=right["reference"],
                        priority=DeliberationPriority.HIGH,
                    )

        evidence_by_id = {item.evidence_id: item for item in (evidence or [])}
        claims_by_id = {claim.claim_id: claim for claim in (claims or [])}
        results_by_agent = {result.agent_id: result for result in completed}
        for left_index, left in enumerate(claims or []):
            for right in (claims or [])[left_index + 1:]:
                left_evidence = [evidence_by_id[ref] for ref in left.evidence_references if ref in evidence_by_id]
                right_evidence = [evidence_by_id[ref] for ref in right.evidence_references if ref in evidence_by_id]
                shared = set(left.evidence_references) & set(right.evidence_references) & evidence_by_id.keys()
                for left_item in left_evidence:
                    for right_item in right_evidence:
                        chunk_id = left_item.metadata.get("chunk_id")
                        if (left_item.is_external and right_item.is_external and chunk_id
                                and chunk_id == right_item.metadata.get("chunk_id")
                                and left_item.metadata.get("source_id")
                                and left_item.metadata.get("source_id") == right_item.metadata.get("source_id")
                                and left_item.supporting_content == right_item.supporting_content):
                            shared.update((left_item.evidence_id, right_item.evidence_id))
                source = results_by_agent.get(left.originating_agent)
                target = results_by_agent.get(right.originating_agent)
                if (shared and source and target and source.agent_id != target.agent_id
                        and self._contradictory(left.claim_text, right.claim_text)):
                    add_trigger(
                        DeliberationTriggerType.EVIDENCE_INTERPRETATION_CONFLICT,
                        source, target, left.claim_id,
                        "Claims give conflicting interpretations of the same registered evidence.",
                        left.claim_text, related_reference=right.claim_id,
                        evidence_ids=sorted(shared), priority=DeliberationPriority.HIGH,
                    )

        for review in reviews or []:
            claim = claims_by_id.get(review.claim_id)
            source = results_by_agent.get(claim.originating_agent) if claim else None
            if claim is None or source is None:
                continue
            target = self._relevant_target(source, completed, plan, claim.claim_text) or source
            valid_evidence = [ref for ref in claim.evidence_references if ref in evidence_by_id]
            if review.has_contradictions:
                add_trigger(
                    DeliberationTriggerType.REVIEWER_DISAGREEMENT, source, target, claim.claim_id,
                    "Independent review identified a contradiction requiring clarification.",
                    claim.claim_text, evidence_ids=valid_evidence, priority=DeliberationPriority.HIGH,
                )
            if not review.is_supported_by_evidence:
                add_trigger(
                    DeliberationTriggerType.UNSUPPORTED_MATERIAL_CLAIM, source, target, claim.claim_id,
                    "Independent review did not establish support for this claim.",
                    claim.claim_text, evidence_ids=valid_evidence,
                )
            if review.uncertainty_notes or claim.uncertainty_notes:
                add_trigger(
                    DeliberationTriggerType.MATERIAL_UNCERTAINTY, source, target, claim.claim_id,
                    "The claim has unresolved uncertainty identified in its review or provenance.",
                    claim.claim_text, evidence_ids=valid_evidence,
                )

        # A clarification can contradict a claim without itself becoming a claim.
        response_results = [
            result for result in completed if ":response:" in result.subtask_id
        ]
        for response_result in response_results:
            for clarification in response_result.findings:
                for entry in claim_entries:
                    other_result = entry["result"]
                    if other_result.agent_id == response_result.agent_id:
                        continue
                    if self._related(clarification, entry["text"]) and self._contradictory(
                        clarification, entry["text"]
                    ):
                        add_trigger(
                            DeliberationTriggerType.CONFLICTING_CLAIMS,
                            response_result,
                            other_result,
                            entry["reference"],
                            "A deliberation clarification conflicts with an existing claim.",
                            clarification,
                        )

        # Evidence and assumption triggers are targeted to a relevant dependent peer.
        for entry in claim_entries:
            result = entry["result"]
            kind = entry["kind"]
            target = self._relevant_target(result, completed, plan, entry["text"])
            if target is None:
                continue
            ledger_claim = claims_by_id.get(entry["reference"])
            if ledger_claim is not None:
                has_verified_external_evidence = any(
                    evidence_by_id[ref].is_external
                    for ref in ledger_claim.evidence_references if ref in evidence_by_id
                )
            else:
                has_verified_external_evidence = any(
                    isinstance(item, dict) and item.get("source") == "retrieved_source"
                    and item.get("source_id") and item.get("chunk_id")
                    and item.get("supporting_content")
                    and item.get("source_type") in {"TOOL_RETRIEVED", "BENCHMARK_DATA", "USER_PROVIDED_ARTIFACT"}
                    for item in result.evidence_items
                )
            if kind == ClaimKind.EMPIRICAL_RESULT and not has_verified_external_evidence:
                add_trigger(
                    DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM,
                    result,
                    target,
                    entry["reference"],
                    "Empirical-looking claim has no specialist evidence item available for inspection.",
                    entry["text"],
                )

        for result in completed:
            target = self._relevant_target(result, completed, plan, " ".join(result.assumptions))
            if target is not None:
                target_subtask = subtask_by_id.get(target.subtask_id)
                target_scope = (
                    f"{target_subtask.objective} {target_subtask.instructions}"
                    if target_subtask is not None
                    else target.role
                )
                for assumption in result.assumptions:
                    if self._related(assumption, target_scope + " " + target.role):
                        add_trigger(
                            DeliberationTriggerType.UNSUPPORTED_ASSUMPTION,
                            result,
                            target,
                            None,
                            "Material assumption overlaps a related specialist objective without independent support.",
                            assumption,
                        )

            for question in result.unresolved_questions:
                question_target = self._relevant_target(result, completed, plan, question)
                if question_target is not None:
                    add_trigger(
                        DeliberationTriggerType.CRITICAL_UNRESOLVED_QUESTION,
                        result,
                        question_target,
                        None,
                        "Unresolved question is relevant to another completed specialist's scope.",
                        question,
                    )

        # A dependency gap is only emitted when both sides completed but the upstream output is empty.
        for subtask in plan.subtasks:
            dependent = result_by_subtask.get(subtask.id)
            if dependent is None:
                continue
            for dependency_id in subtask.dependencies:
                upstream = result_by_subtask.get(dependency_id)
                if upstream is not None and not (upstream.output.strip() or upstream.findings or upstream.claims):
                    add_trigger(
                        DeliberationTriggerType.DEPENDENCY_INFORMATION_GAP,
                        dependent,
                        upstream,
                        None,
                        f"Dependency {dependency_id} completed without a usable deliverable.",
                        None,
                    )

        return triggers

    @staticmethod
    def _normalize_exact_text(text: str) -> str:
        """Normalize only case and whitespace; this is not fuzzy claim matching."""
        return " ".join((text or "").split()).casefold()

    @staticmethod
    def _source_reference_identifiers(*results: TaskResult) -> List[str]:
        references: List[str] = []
        for result in results:
            for item in result.evidence_items:
                if not isinstance(item, dict):
                    continue
                for key in ("reference", "evidence_id", "chunk_id", "source_reference", "source_identifier"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip() and value not in references:
                        references.append(value)
        return references

    @staticmethod
    def _trigger_key(
        trigger_type: DeliberationTriggerType,
        claim_reference: Optional[str],
        source_agent_id: str,
        target_agent_id: str,
    ) -> Tuple[str, Optional[str], str, str]:
        return (str(trigger_type), claim_reference, source_agent_id, target_agent_id)

    @classmethod
    def _claim_entries(
        cls,
        execution_id: str,
        results: Sequence[TaskResult],
        claims: Optional[Sequence[Claim]],
    ) -> List[Dict[str, object]]:
        entries: List[Dict[str, object]] = []
        if claims:
            for index, claim in enumerate(claims):
                result = next((item for item in results if item.subtask_id == claim.subtask_id), None)
                if result is None:
                    continue
                entries.append({
                    "result": result,
                    "text": claim.claim_text,
                    "kind": claim.claim_kind,
                    "reference": claim.claim_id,
                })
            return entries

        for result in results:
            for index, text in enumerate(result.claims):
                entries.append({
                    "result": result,
                    "text": text,
                    "kind": classify_claim_kind(text, result.assumptions),
                    "reference": temporary_claim_reference(execution_id, result.subtask_id, index),
                })
        return entries

    @classmethod
    def _relevant_target(
        cls,
        source: TaskResult,
        results: Sequence[TaskResult],
        plan: TaskPlan,
        text: str,
    ) -> Optional[TaskResult]:
        source_subtask = next((item for item in plan.subtasks if item.id == source.subtask_id), None)
        dependencies = set(source_subtask.dependencies if source_subtask else [])
        candidates = [result for result in results if result.agent_id != source.agent_id]
        subtasks = {item.id: item for item in plan.subtasks}
        def rank(result: TaskResult) -> tuple[int, int, str]:
            subtask = subtasks.get(result.subtask_id)
            scope = result.output + " " + " ".join(result.findings) + " " + result.role
            if subtask:
                scope += " " + subtask.objective + " " + subtask.instructions
            overlap = cls._overlap(text, scope)
            dependent = result.subtask_id in dependencies or bool(
                subtask and source.subtask_id in subtask.dependencies
            )
            return (-overlap, -int(dependent), result.subtask_id)
        ranked = [result for result in candidates if rank(result)[0] < 0]
        ranked.sort(key=rank)
        if not ranked:
            return None
        return ranked[0]

    @classmethod
    def _related(cls, left: str, right: str) -> bool:
        return cls._overlap(left, right) >= 2

    @classmethod
    def _overlap(cls, left: str, right: str) -> int:
        left_tokens = cls._tokens(left)
        right_tokens = cls._tokens(right)
        return len(left_tokens & right_tokens)

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return {
            token.casefold()
            for token in _TOKEN_PATTERN.findall(text)
            if token.casefold() not in _STOP_WORDS and len(token) > 2
        }

    @classmethod
    def _contradictory(cls, left: str, right: str) -> bool:
        # Only compare the same wording and qualifiers; overlapping topics alone
        # do not establish that different numbers or negations are incompatible.
        def parts(text: str) -> tuple[list[str], list[str], bool]:
            words = re.findall(r"\d+(?:\.\d+)?|[a-z]+|%", text.casefold())
            numbers = [word for word in words if re.fullmatch(r"\d+(?:\.\d+)?", word)]
            negative = any(word in _NEGATION_TERMS for word in words)
            comparable = [
                word for word in words
                if not re.fullmatch(r"\d+(?:\.\d+)?", word)
                and word not in _NEGATION_TERMS
                and word not in {"a", "an", "the"}
            ]
            return comparable, numbers, negative

        left_words, left_numbers, left_negative = parts(left)
        right_words, right_numbers, right_negative = parts(right)
        if left_words != right_words or len(left_words) < 2:
            return False
        qualifiers = {"under", "below", "above", "over", "less", "more", "least", "most",
                      "minimum", "maximum", "approximately", "around", "about", "roughly",
                      "nearly", "estimated", "between", "up"}
        numeric_conflict = (
            len(left_numbers) == len(right_numbers) == 1
            and left_numbers != right_numbers
            and not qualifiers.intersection(left_words)
            and not re.search(r"[<>]", left + right)
        )
        return numeric_conflict or (
            left_numbers == right_numbers and left_negative != right_negative
        )

    @classmethod
    def build_plan(
        cls,
        execution_id: str,
        task_plan: TaskPlan,
        results: Sequence[TaskResult],
        triggers: Sequence[DeliberationTrigger],
        contract: ExecutionModeContract,
        *,
        remaining_tokens: int,
        remaining_requests: int,
        evidence: Optional[Sequence[Evidence]] = None,
        max_discussions: Optional[int] = None,
        max_messages: Optional[int] = None,
    ) -> DeliberationPlan:
        """Create a provider-free plan; its snapshot never reserves resources."""
        enabled = contract.deliberation_enabled
        results_by_subtask = {item.subtask_id: item for item in results if item.status == TaskStatus.COMPLETED and not item.error}
        subtasks = {item.id: item for item in task_plan.subtasks}
        evidence_by_id = {item.evidence_id: item for item in (evidence or [])}
        discussions: List[DeliberationDiscussion] = []
        grouped: Dict[tuple[tuple[str, ...], tuple[str, ...]], DeliberationDiscussion] = {}
        planned_messages = 0
        planned_requests = 0
        if enabled and remaining_tokens > 0 and remaining_requests > 0:
            for trigger in triggers:
                if not trigger.deliberation_warranted:
                    continue
                participants = list(dict.fromkeys([trigger.source_agent_id, trigger.target_agent_id]))
                if len(participants) < 2 or len(participants) > contract.max_specialists:
                    continue
                for evidence_id in trigger.related_evidence_ids:
                    item = evidence_by_id.get(evidence_id)
                    if item and item.originating_agent and item.originating_agent not in participants:
                        if any(result.agent_id == item.originating_agent for result in results_by_subtask.values()):
                            participants.append(item.originating_agent)
                for subtask_id in (trigger.source_subtask_id, trigger.target_subtask_id):
                    subtask = subtasks.get(subtask_id or "")
                    for dependency in subtask.dependencies if subtask else []:
                        owner = results_by_subtask.get(dependency)
                        dependency_task = subtasks.get(dependency)
                        scope = (owner.output + " " + " ".join(owner.findings)) if owner else ""
                        if dependency_task:
                            scope += " " + dependency_task.objective
                        if (owner and owner.agent_id not in participants
                                and cls._overlap(trigger.related_claim_text or trigger.reason, scope) >= 2):
                            participants.append(owner.agent_id)
                participants = participants[:contract.max_specialists]
                trigger.relevant_agent_ids = participants
                references = list(dict.fromkeys(
                    ref for ref in [trigger.claim_reference, *trigger.related_claim_references] if ref
                ))
                key = (tuple(sorted(participants)), tuple(sorted(references)))
                existing = grouped.get(key) if references else None
                if existing is not None:
                    existing.trigger_ids.append(trigger.trigger_id)
                    for evidence_id in trigger.related_evidence_ids:
                        if evidence_id not in existing.evidence_ids:
                            existing.evidence_ids.append(evidence_id)
                    if trigger.reason not in existing.objective:
                        existing.objective += " " + trigger.reason
                    if trigger.reason not in existing.objectives:
                        existing.objectives.append(trigger.reason)
                    if trigger.priority == DeliberationPriority.HIGH:
                        existing.priority = DeliberationPriority.HIGH
                    continue
                discussion_limit = min(contract.max_deliberation_messages // 2, remaining_requests)
                if max_discussions is not None:
                    discussion_limit = min(discussion_limit, max(0, max_discussions))
                message_limit = min(
                    contract.max_deliberation_messages,
                    max_messages if max_messages is not None else contract.max_deliberation_messages,
                )
                message_cost = 3 if references else 2
                request_cost = 3 if references else 1
                if (len(discussions) >= discussion_limit or planned_messages + message_cost > message_limit
                        or planned_requests + request_cost > remaining_requests):
                    continue
                discussion = DeliberationDiscussion(
                    trigger_id=trigger.trigger_id,
                    trigger_ids=[trigger.trigger_id],
                    participant_ids=participants,
                    claim_references=references,
                    claim_ids=list(trigger.related_claim_ids),
                    evidence_ids=list(trigger.related_evidence_ids),
                    objective=trigger.reason,
                    objectives=[trigger.reason],
                    priority=trigger.priority,
                )
                discussions.append(discussion)
                planned_messages += message_cost
                planned_requests += request_cost
                if references:
                    grouped[key] = discussion
        def unique(values: Iterable[str]) -> List[str]:
            return list(dict.fromkeys(values))

        return DeliberationPlan(
            execution_id=execution_id,
            discussions=discussions,
            trigger_ids=unique(trigger_id for item in discussions for trigger_id in item.trigger_ids),
            participant_ids=unique(agent for item in discussions for agent in item.participant_ids),
            claim_references=unique(ref for item in discussions for ref in item.claim_references),
            claim_ids=unique(ref for item in discussions for ref in item.claim_ids),
            evidence_ids=unique(ref for item in discussions for ref in item.evidence_ids),
            max_rounds=contract.max_deliberation_rounds if enabled else 0,
            max_exchanges=min(contract.max_deliberation_messages // 2, remaining_requests) if enabled else 0,
            max_exchanges_per_claim=contract.max_deliberation_exchanges_per_claim if enabled else 0,
            max_messages=contract.max_deliberation_messages if enabled else 0,
            max_messages_per_agent=contract.max_deliberation_messages_per_agent if enabled else 0,
            token_budget=min(contract.deliberation_token_budget, max(0, remaining_tokens)) if enabled else 0,
            timeout_seconds=contract.deliberation_timeout_seconds if enabled else 0,
        )


__all__ = ["DeliberationPolicy", "temporary_claim_reference"]
