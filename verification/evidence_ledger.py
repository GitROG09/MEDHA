import asyncio
import hashlib
from typing import Any, Dict, List, Optional

from config.settings import MAX_CLAIMS_PER_TASK
from models.deliberation_models import DeliberationResponseOutcome
from models.execution_policy import VerificationStrategy
from models.schemas import ClaimKind, ClaimStatus, EvidenceSourceType, VerificationDecision
from models.verification_models import (
    Claim,
    DeterministicCheckResult,
    Evidence,
    RepairAttempt,
    ReviewFeedback,
    VerificationReport,
)
from utils.helpers import utcnow_iso
from utils.logger import get_logger
from utils.retry import LLMClientError

logger = get_logger("evidence_ledger")


class EvidenceLedger:
    """Centralized verifiable repository maintaining all claims, supporting evidence, and verification statuses."""

    def __init__(self, task_id: str = "", max_claims: int = MAX_CLAIMS_PER_TASK):
        self.task_id = task_id
        self.max_claims = max_claims
        self._claims: Dict[str, Claim] = {}
        self._claim_text_index: Dict[str, str] = {}
        self._evidence: Dict[str, Evidence] = {}
        self._claim_evidence_map: Dict[str, List[str]] = {}
        self._lock = asyncio.Lock()
        self._review_authority = object()

    def _validate_proposal_registration(self, claim: Claim) -> None:
        if claim.withdrawn or claim.superseded_by_claim_id:
            raise ValueError("Claim lifecycle markers can only be changed through the ledger.")
        is_proposal = claim.is_deliberation_proposal or any(
            source.get("source_kind") == "DELIBERATION_RESPONSE" for source in claim.source_provenance
        )
        if is_proposal and claim.status != ClaimStatus.PENDING:
            raise ValueError("A claim proposal must be pending independent review.")
        if is_proposal and self.task_id and claim.task_id != self.task_id:
            raise ValueError("A claim proposal must belong to this execution.")
        if is_proposal:
            claim.is_deliberation_proposal = True
        elif claim.status == ClaimStatus.SUPPORTED:
            raise ValueError("A supported claim requires an independent accepting review.")

    async def register_claim(self, claim: Claim) -> str:
        """Register a claim in the ledger up to max_claims limit."""
        self._validate_proposal_registration(claim)
        async with self._lock:
            key = self._normalize_claim_text(claim.claim_text)
            existing_claim = self._claims.get(claim.claim_id)
            if existing_claim and self._normalize_claim_text(existing_claim.claim_text) != key:
                raise ValueError(f"Claim ID collision for [{claim.claim_id}].")
            existing_id = self._claim_text_index.get(key)
            if existing_id:
                self._reconcile_claim_references(claim)
                self._merge_registered_claim(existing_id, claim)
                self._sync_claim_evidence_links(self._claims[existing_id])
                return existing_id
            if len(self._claims) >= self.max_claims and claim.claim_id not in self._claims:
                logger.warning(
                    f"Ledger claim budget ({self.max_claims}) reached. Claim [{claim.claim_id}] was not registered."
                )
                return claim.claim_id

            self._reconcile_claim_references(claim)
            claim = claim.model_copy(deep=True)
            self._claims[claim.claim_id] = claim
            self._claim_text_index[key] = claim.claim_id
            self._ensure_claim_provenance(claim)
            if claim.claim_id not in self._claim_evidence_map:
                self._claim_evidence_map[claim.claim_id] = []
            self._sync_claim_evidence_links(claim)
            logger.debug(f"Registered claim [{claim.claim_id}] from [{claim.originating_role}]")
            return claim.claim_id

    async def register_claims_batch(self, claims: List[Claim]) -> List[str]:
        """Register multiple claims up to max_claims limit."""
        async with self._lock:
            ids = []
            for claim in claims:
                self._validate_proposal_registration(claim)
                key = self._normalize_claim_text(claim.claim_text)
                existing_claim = self._claims.get(claim.claim_id)
                if existing_claim and self._normalize_claim_text(existing_claim.claim_text) != key:
                    raise ValueError(f"Claim ID collision for [{claim.claim_id}].")
                existing_id = self._claim_text_index.get(key)
                if existing_id:
                    self._reconcile_claim_references(claim)
                    self._merge_registered_claim(existing_id, claim)
                    self._sync_claim_evidence_links(self._claims[existing_id])
                    ids.append(existing_id)
                    continue
                if len(self._claims) >= self.max_claims and claim.claim_id not in self._claims:
                    logger.warning(
                        f"Ledger claim budget ({self.max_claims}) reached. Excess claim [{claim.claim_id}] was not registered."
                    )
                    continue
                self._reconcile_claim_references(claim)
                claim = claim.model_copy(deep=True)
                self._claims[claim.claim_id] = claim
                self._claim_text_index[key] = claim.claim_id
                self._ensure_claim_provenance(claim)
                if claim.claim_id not in self._claim_evidence_map:
                    self._claim_evidence_map[claim.claim_id] = []
                self._sync_claim_evidence_links(claim)
                ids.append(claim.claim_id)
            return ids

    async def register_claim_proposals_batch(self, claims: List[Claim]) -> List[str]:
        """Register deliberation proposals as pending independent review."""
        for claim in claims:
            if claim.status != ClaimStatus.PENDING:
                raise ValueError("A claim proposal must be pending independent review.")
            if self.task_id and claim.task_id != self.task_id:
                raise ValueError("A claim proposal must belong to this execution.")
            claim.is_deliberation_proposal = True
        return await self.register_claims_batch(claims)

    @staticmethod
    def _normalize_claim_text(claim_text: str) -> str:
        return " ".join(claim_text.split()).casefold()

    @staticmethod
    def _ensure_claim_provenance(claim: Claim) -> None:
        if not claim.source_provenance:
            claim.source_provenance.append({
                "agent_id": claim.originating_agent,
                "role": claim.originating_role,
                "subtask_id": claim.subtask_id,
            })

    def _reconcile_claim_references(self, claim: Claim) -> None:
        registered = [
            reference for reference in claim.evidence_references
            if reference in self._evidence
        ]
        unresolved = [
            reference for reference in claim.evidence_references
            if reference not in self._evidence
        ]
        claim.evidence_references = registered
        claim.unverified_evidence_references = list(dict.fromkeys(
            [*claim.unverified_evidence_references, *unresolved]
        ))
    def _sync_claim_evidence_links(self, claim: Claim) -> None:
        linked = self._claim_evidence_map.setdefault(claim.claim_id, [])
        for evidence_id in claim.evidence_references:
            if evidence_id in self._evidence and evidence_id not in linked:
                linked.append(evidence_id)
            if evidence_id in self._evidence and claim.claim_id not in self._evidence[evidence_id].associated_claim_ids:
                self._evidence[evidence_id].associated_claim_ids.append(claim.claim_id)

    @staticmethod
    def _invalidate_review(claim: Claim, reason: str) -> None:
        if claim.withdrawn or claim.superseded_by_claim_id:
            old_status = claim.status
            claim.status = ClaimStatus.UNVERIFIABLE
            claim.reviewer_feedback = (
                "Claim withdrawn by its owner."
                if claim.withdrawn
                else f"Claim superseded by {claim.superseded_by_claim_id}."
            )
            claim.updated_at = utcnow_iso()
            claim.verification_history.append({
                "from_status": old_status,
                "to_status": ClaimStatus.UNVERIFIABLE,
                "feedback": claim.reviewer_feedback,
                "notes": reason,
                "timestamp": claim.updated_at,
            })
            return
        if claim.status == ClaimStatus.PENDING:
            return
        claim.verification_history.append({
            "from_status": claim.status,
            "to_status": ClaimStatus.PENDING,
            "feedback": claim.reviewer_feedback,
            "notes": reason,
            "timestamp": utcnow_iso(),
        })
        claim.status = ClaimStatus.PENDING
        claim.reviewer_feedback = None
        claim.updated_at = utcnow_iso()

    @staticmethod
    def _review_material(claim: Claim) -> tuple:
        provenance = frozenset(
            tuple(sorted(
                (key, value) for key, value in source.items()
                if key not in {"created_at", "updated_at", "timestamp"}
            ))
            for source in claim.source_provenance
        )
        return (
            claim.claim_text, claim.claim_kind, claim.supporting_reasoning,
            tuple(claim.assumptions), tuple(claim.uncertainty_notes), tuple(claim.limitations),
            provenance,
            tuple(claim.evidence_references), tuple(claim.unverified_evidence_references),
            claim.is_deliberation_proposal,
            claim.superseded_by_claim_id, claim.withdrawn,
        )

    def _merge_registered_claim(self, claim_id: str, incoming: Claim) -> None:
        existing = self._claims[claim_id]
        self._ensure_claim_provenance(incoming)
        if existing.is_deliberation_proposal and not incoming.is_deliberation_proposal:
            if incoming.status != ClaimStatus.PENDING:
                raise ValueError("An ordinary claim cannot transfer a review status to a proposal.")
        before = self._review_material(existing)
        if incoming.is_deliberation_proposal:
            existing.is_deliberation_proposal = True
        self._merge_claim(existing, incoming)
        if self._review_material(existing) != before:
            self._invalidate_review(existing, "Claim review context changed; independent review is required.")

    @classmethod
    def _merge_claim(cls, existing: Claim, incoming: Claim) -> None:
        cls._ensure_claim_provenance(existing)
        cls._ensure_claim_provenance(incoming)
        for source in incoming.source_provenance:
            if source not in existing.source_provenance:
                existing.source_provenance.append(source)
        for assumption in incoming.assumptions:
            if assumption not in existing.assumptions:
                existing.assumptions.append(assumption)
        for note in incoming.uncertainty_notes:
            if note not in existing.uncertainty_notes:
                existing.uncertainty_notes.append(note)
        for limitation in incoming.limitations:
            if limitation not in existing.limitations:
                existing.limitations.append(limitation)
        for evidence_id in incoming.evidence_references:
            if evidence_id not in existing.evidence_references:
                existing.evidence_references.append(evidence_id)
        for reference in incoming.unverified_evidence_references:
            if reference not in existing.unverified_evidence_references:
                existing.unverified_evidence_references.append(reference)
        if not existing.supporting_reasoning and incoming.supporting_reasoning:
            existing.supporting_reasoning = incoming.supporting_reasoning

    async def register_evidence(
        self,
        evidence: Evidence,
        associated_claim_ids: Optional[List[str]] = None,
    ) -> str:
        """Register a piece of evidence and link to any associated claims."""
        evidence = Evidence.model_validate(evidence.model_dump())
        if evidence.provenance_verified and not evidence.is_external:
            raise ValueError("Verified provenance requires traceable external evidence.")
        async with self._lock:
            claim_ids = associated_claim_ids or evidence.associated_claim_ids or []
            unknown_claim_ids = [claim_id for claim_id in claim_ids if claim_id not in self._claims]
            if unknown_claim_ids:
                raise ValueError(
                    f"Evidence references unregistered claim IDs: {', '.join(unknown_claim_ids)}."
                )
            existing = self._evidence.get(evidence.evidence_id)
            if existing is not None:
                identity_fields = (
                    "evidence_id",
                    "source_type",
                    "source_reference",
                    "supporting_content",
                    "artifact_type",
                    "source_identifier",
                    "retrieval_timestamp",
                    "evidence_location",
                    "provenance_verified",
                )
                comparable_existing = existing.model_dump(include=set(identity_fields))
                comparable_incoming = evidence.model_dump(include=set(identity_fields))
                identity_metadata = ("source_id", "chunk_id", "chunk_index")
                if comparable_existing != comparable_incoming or any(
                    existing.metadata.get(key) != evidence.metadata.get(key)
                    for key in identity_metadata
                ):
                    raise ValueError(f"Evidence ID collision for [{evidence.evidence_id}].")
                evidence = existing
            else:
                evidence = evidence.model_copy(deep=True)
                self._evidence[evidence.evidence_id] = evidence
            for c_id in claim_ids:
                if evidence.evidence_id not in self._claim_evidence_map.setdefault(c_id, []):
                    self._claim_evidence_map[c_id].append(evidence.evidence_id)
                if evidence.evidence_id not in self._claims[c_id].evidence_references:
                    self._claims[c_id].evidence_references.append(evidence.evidence_id)
                    self._invalidate_review(
                        self._claims[c_id], "New linked evidence requires independent review."
                    )
                if c_id not in evidence.associated_claim_ids:
                    evidence.associated_claim_ids.append(c_id)
            return evidence.evidence_id

    async def link_claim_to_evidence(self, claim_id: str, evidence_id: str) -> None:
        """Associate existing claim and evidence."""
        async with self._lock:
            if claim_id not in self._claims or evidence_id not in self._evidence:
                raise ValueError("Both claim and evidence must be registered before linking.")
            if evidence_id not in self._claim_evidence_map.setdefault(claim_id, []):
                self._claim_evidence_map[claim_id].append(evidence_id)
            if evidence_id not in self._claims[claim_id].evidence_references:
                self._claims[claim_id].evidence_references.append(evidence_id)
                self._invalidate_review(
                    self._claims[claim_id], "New linked evidence requires independent review."
                )
            if claim_id not in self._evidence[evidence_id].associated_claim_ids:
                self._evidence[evidence_id].associated_claim_ids.append(claim_id)

    async def get_claim(self, claim_id: str) -> Optional[Claim]:
        """Fetch a claim by ID."""
        async with self._lock:
            claim = self._claims.get(claim_id)
            return claim.model_copy(deep=True) if claim else None

    async def get_evidence_for_claim(self, claim_id: str) -> List[Evidence]:
        """Retrieve all evidence items linked to a given claim."""
        async with self._lock:
            ev_ids = self._claim_evidence_map.get(claim_id, [])
            return [self._evidence[e_id].model_copy(deep=True) for e_id in ev_ids if e_id in self._evidence]

    async def apply_repair(
        self,
        claim_id: str,
        revised_text: str,
        reasoning: str,
        claim_kind: ClaimKind,
        new_claims: List[Claim],
        evidence_references: List[str],
    ) -> None:
        """Atomically register a revision and its new claims without changing evidence."""
        async with self._lock:
            claim = self._claims.get(claim_id)
            if (
                claim is None or claim.status != ClaimStatus.NEEDS_REVISION
                or claim.withdrawn or claim.superseded_by_claim_id
            ):
                raise ValueError("Only a registered claim needing revision can be repaired.")
            if any(ref not in self._claim_evidence_map.get(claim_id, []) for ref in evidence_references):
                raise ValueError("Repair cited evidence not linked to the original claim.")
            revised_key = self._normalize_claim_text(revised_text)
            if not revised_key:
                raise ValueError("A revised claim cannot be empty.")
            existing_id = self._claim_text_index.get(revised_key)
            if existing_id and existing_id != claim_id:
                raise ValueError("The revision duplicates another registered claim.")
            new_keys = [self._normalize_claim_text(item.claim_text) for item in new_claims]
            if (
                any(not key or key == revised_key or key in self._claim_text_index for key in new_keys)
                or len(set(new_keys)) != len(new_keys)
                or any(item.claim_id in self._claims for item in new_claims)
                or len({item.claim_id for item in new_claims}) != len(new_claims)
                or any(item.status != ClaimStatus.PENDING for item in new_claims)
                or any(self.task_id and item.task_id != self.task_id for item in new_claims)
                or len(self._claims) + len(new_claims) > self.max_claims
            ):
                raise ValueError("Repair introduced duplicate or unregistrable claims.")
            for item in new_claims:
                self._validate_proposal_registration(item)
                if any(ref not in self._evidence for ref in item.evidence_references):
                    raise ValueError("Repair introduced a claim with unregistered evidence.")
            old_key = self._normalize_claim_text(claim.claim_text)
            if self._claim_text_index.get(old_key) == claim_id:
                del self._claim_text_index[old_key]
            self._claim_text_index[revised_key] = claim_id
            claim.verification_history.append({
                "from_status": claim.status,
                "to_status": ClaimStatus.PENDING,
                "original_claim_text": claim.claim_text,
                "revised_claim_text": revised_text,
                "feedback": claim.reviewer_feedback,
                "timestamp": utcnow_iso(),
            })
            claim.claim_text = revised_text
            claim.supporting_reasoning = reasoning
            claim.claim_kind = claim_kind
            claim.status = ClaimStatus.PENDING
            claim.reviewer_feedback = None
            claim.updated_at = utcnow_iso()
            for item, key in zip(new_claims, new_keys):
                item = item.model_copy(deep=True)
                self._claims[item.claim_id] = item
                self._claim_text_index[key] = item.claim_id
                self._claim_evidence_map[item.claim_id] = []
                self._ensure_claim_provenance(item)
                self._sync_claim_evidence_links(item)

    async def update_claim_status(
        self,
        claim_id: str,
        status: ClaimStatus,
        reviewer_feedback: Optional[str] = None,
        notes: Optional[str] = None,
        *,
        independent_review: Optional[ReviewFeedback] = None,
        uncertainty_notes: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
        _review_authority: Optional[object] = None,
        expected_status: Optional[ClaimStatus] = None,
        _reviewed_claim: Optional[Claim] = None,
    ) -> None:
        """Update verification status and audit feedback of a claim."""
        async with self._lock:
            if claim_id in self._claims:
                claim = self._claims[claim_id]
                if expected_status is not None and claim.status != expected_status:
                    return
                if _reviewed_claim is not None and (
                    claim.status != ClaimStatus.PENDING
                    or self._review_material(claim) != self._review_material(_reviewed_claim)
                ):
                    raise LLMClientError("Claim changed during review; a new review is required.")
                if (
                    (claim.withdrawn or claim.superseded_by_claim_id)
                    and status != ClaimStatus.UNVERIFIABLE
                ):
                    raise ValueError("An inactive claim cannot receive a new review status.")
                if status == ClaimStatus.SUPPORTED and (
                    independent_review is None
                    or independent_review.claim_id != claim_id
                    or independent_review.decision != VerificationDecision.ACCEPT
                    or _review_authority is not self._review_authority
                ):
                    raise ValueError("A supported claim requires an independent accepting review.")
                old_status = claim.status
                claim.status = status
                claim.reviewer_feedback = reviewer_feedback or claim.reviewer_feedback
                if uncertainty_notes is not None:
                    claim.uncertainty_notes = list(dict.fromkeys([*claim.uncertainty_notes, *uncertainty_notes]))
                if limitations is not None:
                    claim.limitations = list(dict.fromkeys([*claim.limitations, *limitations]))
                claim.updated_at = utcnow_iso()
                claim.verification_history.append({
                    "from_status": old_status,
                    "to_status": status,
                    "feedback": reviewer_feedback,
                    "review_id": independent_review.review_id if independent_review else None,
                    "notes": notes,
                    "timestamp": utcnow_iso(),
                })
                logger.info(f"Claim [{claim_id}] status updated: {old_status} -> {status}")

    async def apply_deliberation_outcome(
        self,
        claim_id: str,
        *,
        outcome: DeliberationResponseOutcome,
        response_id: str,
        exchange_id: str,
        response_text: str,
        proposed_text: Optional[str] = None,
        evidence_references: Optional[List[str]] = None,
    ) -> str:
        """Apply one owner response atomically; only independent review can establish support."""
        try:
            outcome = DeliberationResponseOutcome(outcome)
        except ValueError as exc:
            raise ValueError("Unknown deliberation response outcome.") from exc
        if not response_id.strip() or not exchange_id.strip():
            raise ValueError("A deliberation outcome needs stable response and exchange identifiers.")

        async with self._lock:
            claim = self._claims.get(claim_id)
            if claim is None:
                raise ValueError("Deliberation outcome references an unregistered claim.")

            prior_event = next(
                (
                    event for event in claim.verification_history
                    if event.get("event") == "DELIBERATION_OUTCOME"
                    and event.get("response_id") == response_id
                ),
                None,
            )
            if prior_event is not None:
                if prior_event.get("outcome") != outcome.value:
                    raise ValueError("A deliberation response cannot be replayed with a different outcome.")
                return str(prior_event.get("revised_claim_id") or claim_id)
            if claim.withdrawn or claim.superseded_by_claim_id:
                raise ValueError("An inactive claim cannot receive another deliberation outcome.")

            evidence_ids = list(dict.fromkeys(evidence_references or []))
            unknown_evidence = [item for item in evidence_ids if item not in self._evidence]
            if unknown_evidence:
                raise ValueError("Deliberation outcome references unregistered evidence.")

            revised_claim: Optional[Claim] = None
            revision_id: Optional[str] = None
            if outcome in (DeliberationResponseOutcome.QUALIFIED, DeliberationResponseOutcome.CORRECTED):
                revised_text = (proposed_text or "").strip()
                revised_key = self._normalize_claim_text(revised_text)
                if not revised_key or revised_key == self._normalize_claim_text(claim.claim_text):
                    raise ValueError("A material deliberation revision must provide changed claim wording.")

                inherited_evidence = list(dict.fromkeys([
                    *claim.evidence_references, *evidence_ids,
                ]))
                if any(item not in self._evidence for item in inherited_evidence):
                    raise ValueError("A deliberation revision contains unregistered evidence.")

                existing_id = self._claim_text_index.get(revised_key)
                if existing_id:
                    candidate = self._claims[existing_id]
                    is_same_revision = any(
                        source.get("source_kind") == "DELIBERATION_REVISION"
                        and source.get("parent_claim_id") == claim_id
                        for source in candidate.source_provenance
                    )
                    if not is_same_revision:
                        raise ValueError("A deliberation revision duplicates an unrelated claim.")
                    revision_id = existing_id
                    revised_claim = candidate
                else:
                    if len(self._claims) >= self.max_claims:
                        raise ValueError("Evidence ledger claim capacity prevents registering the revision.")
                    revision_id = "claim_rev_" + hashlib.sha256(
                        f"{claim_id}\0{revised_key}".encode("utf-8")
                    ).hexdigest()[:24]
                    collision = self._claims.get(revision_id)
                    if collision is not None:
                        raise ValueError("A deliberation revision identifier collision occurred.")
                    provenance = [dict(item) for item in claim.source_provenance]
                    provenance.append({
                        "source_kind": "DELIBERATION_REVISION",
                        "parent_claim_id": claim_id,
                        "exchange_id": exchange_id,
                        "response_id": response_id,
                        "outcome": outcome.value,
                        "original_claim_text": claim.claim_text,
                    })
                    revised_claim = Claim(
                        claim_id=revision_id,
                        task_id=claim.task_id,
                        subtask_id=claim.subtask_id,
                        claim_text=revised_text,
                        originating_agent=claim.originating_agent,
                        originating_role=claim.originating_role,
                        claim_kind=claim.claim_kind,
                        source_provenance=provenance,
                        is_deliberation_proposal=True,
                        evidence_references=inherited_evidence,
                        unverified_evidence_references=list(claim.unverified_evidence_references),
                        supporting_reasoning=claim.supporting_reasoning,
                        assumptions=list(claim.assumptions),
                        uncertainty_notes=list(dict.fromkeys([
                            *claim.uncertainty_notes,
                            f"{outcome.value.lower().capitalize()} during deliberation: {response_text}",
                        ])),
                        limitations=list(claim.limitations),
                        status=ClaimStatus.PENDING,
                    )
                    self._validate_proposal_registration(revised_claim)

            revision_text_for_event = revised_claim.claim_text if revised_claim is not None else None
            if (
                outcome in (DeliberationResponseOutcome.QUALIFIED, DeliberationResponseOutcome.CORRECTED)
                and (revision_text_for_event is None or revision_id is None)
            ):
                raise RuntimeError("Validated deliberation revision is incomplete.")

            old_status = claim.status
            if outcome in (DeliberationResponseOutcome.QUALIFIED, DeliberationResponseOutcome.CORRECTED):
                if revised_claim is None or revision_id is None:
                    raise RuntimeError("Validated deliberation revision is incomplete.")
                if revised_claim.claim_id not in self._claims:
                    self._claims[revision_id] = revised_claim
                    self._claim_text_index[self._normalize_claim_text(revised_claim.claim_text)] = revision_id
                    self._claim_evidence_map[revision_id] = []
                    self._ensure_claim_provenance(revised_claim)
                    self._sync_claim_evidence_links(revised_claim)
                else:
                    for evidence_id in evidence_ids:
                        if evidence_id not in revised_claim.evidence_references:
                            revised_claim.evidence_references.append(evidence_id)
                    revision_source = {
                        "source_kind": "DELIBERATION_REVISION",
                        "parent_claim_id": claim_id,
                        "exchange_id": exchange_id,
                        "response_id": response_id,
                        "outcome": outcome.value,
                        "original_claim_text": claim.claim_text,
                    }
                    if revision_source not in revised_claim.source_provenance:
                        revised_claim.source_provenance.append(revision_source)
                    self._invalidate_review(
                        revised_claim, "A new deliberation exchange requires independent review."
                    )
                    self._sync_claim_evidence_links(revised_claim)
                claim.superseded_by_claim_id = revision_id
                claim.status = ClaimStatus.UNVERIFIABLE
                claim.reviewer_feedback = f"Claim superseded by {revision_id}."
            elif outcome == DeliberationResponseOutcome.WITHDRAWN:
                claim.withdrawn = True
                claim.status = ClaimStatus.UNVERIFIABLE
                claim.reviewer_feedback = "Claim withdrawn by its owner."
            elif outcome in (
                DeliberationResponseOutcome.CONCEDED,
                DeliberationResponseOutcome.UNRESOLVED,
            ):
                if outcome == DeliberationResponseOutcome.CONCEDED:
                    note = f"Claim owner conceded the objection: {response_text}"
                else:
                    note = f"Claim remains unresolved: {response_text}"
                if note not in claim.uncertainty_notes:
                    claim.uncertainty_notes.append(note)
                self._invalidate_review(claim, "Deliberation response changed the review context.")

            claim.updated_at = utcnow_iso()
            claim.verification_history.append({
                "event": "DELIBERATION_OUTCOME",
                "outcome": outcome.value,
                "response_id": response_id,
                "exchange_id": exchange_id,
                "response_text": response_text,
                "from_status": old_status,
                "to_status": claim.status,
                "revised_claim_id": revision_id,
                "timestamp": claim.updated_at,
            })
            if outcome in (DeliberationResponseOutcome.QUALIFIED, DeliberationResponseOutcome.CORRECTED):
                claim.verification_history[-1]["revised_claim_text"] = revision_text_for_event
            return revision_id or claim_id

    async def _record_independent_review(
        self, feedback: ReviewFeedback, status: ClaimStatus, reviewer_feedback: str,
        uncertainty_notes: List[str], limitations: List[str], reviewed_claim: Claim,
    ) -> None:
        await self.update_claim_status(
            feedback.claim_id, status, reviewer_feedback=reviewer_feedback,
            independent_review=feedback, uncertainty_notes=uncertainty_notes,
            limitations=limitations, _review_authority=self._review_authority,
            _reviewed_claim=reviewed_claim,
        )

    async def get_all_claims(self, status: Optional[ClaimStatus] = None) -> List[Claim]:
        """Retrieve all claims, optionally filtered by status."""
        async with self._lock:
            claims = [c for c in self._claims.values() if not status or c.status == status]
            return [c.model_copy(deep=True) for c in claims]

    async def get_all_evidence(self) -> List[Evidence]:
        """Retrieve all evidence stored in the ledger."""
        async with self._lock:
            return [item.model_copy(deep=True) for item in self._evidence.values()]

    async def generate_report(
        self,
        review_decisions: Optional[List[ReviewFeedback]] = None,
        repair_history: Optional[List[RepairAttempt]] = None,
        deterministic_checks: Optional[List[DeterministicCheckResult]] = None,
        verification_strategy: Optional[VerificationStrategy] = None,
    ) -> VerificationReport:
        """Synthesize a complete verification audit report with rigorous support rate calculation.

        Support rate uses active claims only and excludes unreviewed/pending claims.
        """
        async with self._lock:
            claims = [c.model_copy(deep=True) for c in self._claims.values()]
            total = len(claims)
            active_claims = [
                claim for claim in claims
                if not claim.withdrawn and not claim.superseded_by_claim_id
            ]
            inactive_count = total - len(active_claims)
            accepted = [c for c in claims if c.status == ClaimStatus.SUPPORTED]
            rejected = [c for c in claims if c.status == ClaimStatus.REJECTED]
            needs_rev = [c for c in claims if c.status == ClaimStatus.NEEDS_REVISION]
            unverifiable = [c for c in claims if c.status == ClaimStatus.UNVERIFIABLE]
            unreviewed = [c for c in claims if c.status in (ClaimStatus.PENDING, ClaimStatus.UNREVIEWED)]

            # Historical inactive claims remain reportable but do not affect active rates.
            reviewed_claims = [
                c for c in claims
                if (
                    not c.withdrawn and not c.superseded_by_claim_id
                    and c.status in (
                        ClaimStatus.SUPPORTED,
                        ClaimStatus.REJECTED,
                        ClaimStatus.NEEDS_REVISION,
                        ClaimStatus.UNVERIFIABLE,
                    )
                )
            ]
            reviewed_count = len(reviewed_claims)
            active_accepted_count = sum(
                1 for c in accepted if not c.withdrawn and not c.superseded_by_claim_id
            )
            active_unsupported_count = sum(
                1 for c in rejected + needs_rev + unverifiable
                if not c.withdrawn and not c.superseded_by_claim_id
            )

            if reviewed_count > 0:
                support_rate = round((active_accepted_count / reviewed_count) * 100.0, 1)
                unsupported_rate = round(
                    (active_unsupported_count / reviewed_count) * 100.0,
                    1,
                )
            else:
                support_rate = None
                unsupported_rate = None

            repairs = repair_history or []
            successful_repairs = sum(1 for r in repairs if r.status == ClaimStatus.SUPPORTED)
            repair_success_rate = (
                round((successful_repairs / len(repairs)) * 100.0, 1) if repairs else 0.0
            )

            if total == 0:
                summary_msg = "No claims were available for verification; support rate is unavailable."
            elif not active_claims:
                summary_msg = (
                    "No active claims remain; support rate is unavailable. "
                    f"{inactive_count} withdrawn or superseded claim(s) remain in the audit history."
                )
            elif reviewed_count == 0:
                summary_msg = (
                    f"No claims were reviewed; support rate is unavailable. "
                    f"{len(unreviewed)} claim(s) remain unreviewed."
                )
            else:
                summary_msg = (
                    f"{active_accepted_count} of {reviewed_count} reviewed claims were supported "
                    f"({support_rate:.1f}%). Support rate measures evidence support, not factual accuracy."
                )
                if unreviewed:
                    summary_msg += f" {len(unreviewed)} claim(s) unreviewed due to audit interruption."

            return VerificationReport(
                total_claims=total,
                accepted_claims=accepted,
                rejected_claims=rejected,
                needs_revision_claims=needs_rev,
                unverifiable_claims=unverifiable,
                unreviewed_claims=unreviewed,
                review_decisions=review_decisions or [],
                deterministic_checks=deterministic_checks or [],
                repair_history=repairs,
                support_rate=support_rate,
                unsupported_rate=unsupported_rate,
                repair_success_rate=repair_success_rate,
                summary_message=summary_msg,
                verification_strategy=verification_strategy,
            )

    async def clear(self) -> None:
        """Reset ledger state."""
        async with self._lock:
            self._claims.clear()
            self._claim_text_index.clear()
            self._evidence.clear()
            self._claim_evidence_map.clear()
