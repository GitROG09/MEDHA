import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest
from pydantic import ValidationError

from core.llm_client import GeminiClient
from models.deliberation_models import DeliberationResponseOutcome
from models.execution_policy import VerificationStrategy
from models.schemas import ClaimKind, ClaimStatus, EvidenceSourceType, VerificationDecision
from models.task_models import TaskResult
from models.verification_models import Claim, Evidence, ReviewFeedback
from agents.reviewer_agent import ReviewerOutputError
from verification.adversarial_reviewer import AdversarialReviewer
from verification.claim_extractor import ClaimExtractor
from verification.claim_validator import ClaimValidator
from verification.evidence_ledger import EvidenceLedger


def _mock_llm_response(text: str):
    resp = MagicMock()
    resp.text = text
    resp.parsed = None
    usage = MagicMock()
    usage.prompt_token_count = 10
    usage.candidates_token_count = 20
    usage.total_token_count = 30
    usage.cached_content_token_count = 0
    resp.usage_metadata = usage
    return resp


async def _accept_claim(ledger, claim_id):
    feedback = ReviewFeedback(
        claim_id=claim_id, decision=VerificationDecision.ACCEPT, reasoning="Fixture review.",
    )
    await ledger._record_independent_review(
        feedback, ClaimStatus.SUPPORTED, feedback.reasoning, [], [], await ledger.get_claim(claim_id),
    )


@pytest.mark.asyncio
async def test_deliberation_proposal_is_pending_and_execution_scoped():
    ledger = EvidenceLedger(task_id="execution_a")
    proposal = Claim(
        claim_id="proposal_1", task_id="execution_a", originating_agent="agent_1",
        claim_text="The sample excluded the peak workload.",
    )
    assert await ledger.register_claim_proposals_batch([proposal]) == ["proposal_1"]
    stored = await ledger.get_claim("proposal_1")
    assert stored.is_deliberation_proposal
    assert stored.status == ClaimStatus.PENDING
    other_execution = proposal.model_copy(update={"claim_id": "proposal_2", "task_id": "execution_b"})
    with pytest.raises(ValueError, match="execution"):
        await ledger.register_claim_proposals_batch([other_execution])
    supported = proposal.model_copy(update={"claim_id": "proposal_3", "status": ClaimStatus.SUPPORTED})
    with pytest.raises(ValueError, match="pending"):
        await ledger.register_claim_proposals_batch([supported])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_status", "revised"),
    [
        (DeliberationResponseOutcome.DEFENDED, ClaimStatus.PENDING, False),
        (DeliberationResponseOutcome.QUALIFIED, ClaimStatus.UNVERIFIABLE, True),
        (DeliberationResponseOutcome.CORRECTED, ClaimStatus.UNVERIFIABLE, True),
        (DeliberationResponseOutcome.CONCEDED, ClaimStatus.PENDING, False),
        (DeliberationResponseOutcome.WITHDRAWN, ClaimStatus.UNVERIFIABLE, False),
        (DeliberationResponseOutcome.UNRESOLVED, ClaimStatus.PENDING, False),
    ],
)
async def test_deliberation_outcomes_apply_safe_claim_lifecycle(
    outcome, expected_status, revised,
):
    ledger = EvidenceLedger(task_id="execution")
    claim = Claim(
        claim_id="c", task_id="execution", claim_text="The system handles all workloads.",
        originating_agent="owner", source_provenance=[{"agent_id": "owner"}],
    )
    await ledger.register_claim(claim)
    evidence = Evidence(
        evidence_id="ev1", source_reference="fixture", supporting_content="Fixture evidence.",
        originating_agent="source",
    )
    await ledger.register_evidence(evidence)

    revised_id = await ledger.apply_deliberation_outcome(
        "c",
        outcome=outcome,
        response_id="response1",
        exchange_id="exchange1",
        response_text="The sample did not cover peak workloads.",
        proposed_text=(
            "The system handles the tested workloads."
            if outcome in (DeliberationResponseOutcome.QUALIFIED, DeliberationResponseOutcome.CORRECTED)
            else None
        ),
        evidence_references=["ev1"],
    )
    stored = await ledger.get_claim("c")
    all_claims = await ledger.get_all_claims()

    assert stored.status == expected_status
    assert len(stored.verification_history) == 1
    assert stored.verification_history[-1]["outcome"] == outcome.value
    if revised:
        revised_claim = await ledger.get_claim(revised_id)
        assert revised_id != "c"
        assert revised_claim.status == ClaimStatus.PENDING
        assert revised_claim.claim_text == "The system handles the tested workloads."
        assert revised_claim.evidence_references == ["ev1"]
        assert revised_claim.source_provenance[-1]["parent_claim_id"] == "c"
        assert stored.superseded_by_claim_id == revised_id
        assert len(all_claims) == 2
        assert (await ledger.get_all_claims(ClaimStatus.PENDING)) == [revised_claim]
    else:
        assert revised_id == "c"
        assert len(all_claims) == 1
        assert stored.withdrawn is (outcome == DeliberationResponseOutcome.WITHDRAWN)
        if outcome in (DeliberationResponseOutcome.CONCEDED, DeliberationResponseOutcome.UNRESOLVED):
            assert stored.uncertainty_notes


@pytest.mark.asyncio
async def test_deliberation_revision_is_idempotent_and_rejects_unknown_evidence():
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="Original claim.", originating_agent="owner",
    ))
    with pytest.raises(ValueError, match="unregistered evidence"):
        await ledger.apply_deliberation_outcome(
            "c",
            outcome=DeliberationResponseOutcome.CORRECTED,
            response_id="invalid-response",
            exchange_id="invalid-exchange",
            response_text="A correction with an unknown citation.",
            proposed_text="A corrected claim.",
            evidence_references=["missing"],
        )
    assert len(await ledger.get_all_claims()) == 1
    assert (await ledger.get_claim("c")).status == ClaimStatus.PENDING
    assert not (await ledger.get_claim("c")).verification_history
    kwargs = dict(
        outcome=DeliberationResponseOutcome.CORRECTED,
        response_id="response1",
        exchange_id="exchange1",
        response_text="The original wording overstated the result.",
        proposed_text="The corrected claim.",
    )
    revision_id = await ledger.apply_deliberation_outcome("c", **kwargs)
    repeated_id = await ledger.apply_deliberation_outcome("c", **kwargs)
    assert repeated_id == revision_id
    assert len(await ledger.get_all_claims()) == 2
    assert len((await ledger.get_claim("c")).verification_history) == 1


@pytest.mark.asyncio
async def test_deliberation_outcome_does_not_establish_support_and_inactive_claim_cannot_be_accepted():
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="Claim to withdraw.", originating_agent="owner",
    ))
    await ledger.apply_deliberation_outcome(
        "c",
        outcome=DeliberationResponseOutcome.WITHDRAWN,
        response_id="response1",
        exchange_id="exchange1",
        response_text="I withdraw this assertion.",
    )
    with pytest.raises(ValueError, match="inactive claim"):
        await ledger.update_claim_status("c", ClaimStatus.SUPPORTED)
    assert (await ledger.get_claim("c")).status == ClaimStatus.UNVERIFIABLE


@pytest.mark.asyncio
async def test_withdrawn_and_superseded_claims_are_not_rendered_as_active_findings():
    from agents.synthesizer_agent import SynthesizerAgent

    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="Original active assertion.",
        originating_agent="owner",
    ))
    await ledger.apply_deliberation_outcome(
        "c",
        outcome=DeliberationResponseOutcome.WITHDRAWN,
        response_id="response1",
        exchange_id="exchange1",
        response_text="I withdraw the assertion.",
    )
    report = await ledger.generate_report()
    answer, _ = SynthesizerAgent.enforce_verification(
        "Original active assertion is verified.",
        report,
        [],
    )
    verified_section = answer.split("## Verified findings", 1)[1].split(
        "## Unverified assertions", 1,
    )[0]
    assert "Original active assertion." not in verified_section
    assert "## Withdrawn or superseded claims" in answer
    assert "[WITHDRAWN; c]" in answer


@pytest.mark.asyncio
async def test_only_fresh_independent_review_can_accept_a_revised_claim():
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="Original claim.",
        originating_agent="owner",
    ))
    revised_id = await ledger.apply_deliberation_outcome(
        "c",
        outcome=DeliberationResponseOutcome.QUALIFIED,
        response_id="response1",
        exchange_id="exchange1",
        response_text="The claim should have a narrower scope.",
        proposed_text="The claim applies to the tested case.",
    )
    revised = await ledger.get_claim(revised_id)
    assert revised.status == ClaimStatus.PENDING
    assert not revised.verification_history

    await _accept_claim(ledger, revised_id)
    report = await ledger.generate_report()
    assert [claim.claim_id for claim in report.accepted_claims] == [revised_id]
    assert (await ledger.get_claim("c")).status == ClaimStatus.UNVERIFIABLE


@pytest.mark.asyncio
async def test_defended_outcome_does_not_change_existing_review_status_or_claim_text():
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="A defended claim.",
        originating_agent="owner",
    ))
    await _accept_claim(ledger, "c")
    await ledger.apply_deliberation_outcome(
        "c",
        outcome=DeliberationResponseOutcome.DEFENDED,
        response_id="response1",
        exchange_id="exchange1",
        response_text="The claim is unchanged.",
    )
    stored = await ledger.get_claim("c")
    assert stored.status == ClaimStatus.SUPPORTED
    assert stored.claim_text == "A defended claim."
    assert stored.verification_history[0]["review_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ordinary_first", [True, False])
async def test_proposal_duplicate_keeps_identity_and_requires_review(ordinary_first):
    ledger = EvidenceLedger(task_id="execution_a")
    ordinary = Claim(
        claim_id="ordinary", task_id="execution_a", originating_agent="agent",
        claim_text="A shared claim.",
    )
    proposal = Claim(
        claim_id="proposal", task_id="execution_a", originating_agent="agent",
        claim_text="A shared claim.",
        source_provenance=[{"source_kind": "DELIBERATION_RESPONSE", "response_message_id": "response"}],
    )
    if ordinary_first:
        canonical = await ledger.register_claim(ordinary)
        ids = await ledger.register_claim_proposals_batch([proposal])
    else:
        ids = await ledger.register_claim_proposals_batch([proposal])
        canonical = await ledger.register_claim(ordinary)
    assert ids == [canonical]
    assert await ledger.register_claim_proposals_batch([proposal]) == [canonical]
    ordinary.status = ClaimStatus.SUPPORTED
    stored = await ledger.get_claim(canonical)
    assert stored.is_deliberation_proposal and stored.status == ClaimStatus.PENDING
    assert any(source.get("response_message_id") == "response" for source in stored.source_provenance)
    with pytest.raises(ValueError, match="independent"):
        await ledger.update_claim_status(canonical, ClaimStatus.SUPPORTED)
    assert not (await ledger.generate_report()).accepted_claims


@pytest.mark.asyncio
@pytest.mark.parametrize("old_status", [
    ClaimStatus.SUPPORTED, ClaimStatus.REJECTED, ClaimStatus.UNVERIFIABLE,
    ClaimStatus.UNREVIEWED, ClaimStatus.NEEDS_REVISION,
])
async def test_proposal_duplicate_reopens_review_and_preserves_history(old_status):
    ledger = EvidenceLedger(task_id="execution_a")
    ordinary = Claim(
        claim_id="ordinary", task_id="execution_a", originating_agent="agent",
        claim_text="A shared claim.",
        status=ClaimStatus.PENDING if old_status == ClaimStatus.SUPPORTED else old_status,
        verification_history=[{"review_id": "old_review"}],
    )
    await ledger.register_claim(ordinary)
    if old_status == ClaimStatus.SUPPORTED:
        await _accept_claim(ledger, "ordinary")
        ordinary.status = old_status
    proposal = Claim(
        claim_id="proposal", task_id="execution_a", originating_agent="agent",
        claim_text="A shared claim.",
        source_provenance=[{"source_kind": "DELIBERATION_RESPONSE", "response_message_id": "new"}],
    )
    await ledger.register_claim_proposals_batch([proposal])
    stored = await ledger.get_claim("ordinary")
    assert stored.status == ClaimStatus.PENDING and stored.is_deliberation_proposal
    assert stored.verification_history[0]["review_id"] == "old_review"
    assert stored.verification_history[-1]["from_status"] == old_status
    with pytest.raises(ValueError, match="status|independent"):
        await ledger.register_claim(ordinary)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [
    ClaimStatus.SUPPORTED, ClaimStatus.REJECTED, ClaimStatus.UNVERIFIABLE,
    ClaimStatus.UNREVIEWED, ClaimStatus.PENDING,
])
async def test_repair_rejects_proposals_not_needing_revision(status):
    ledger = EvidenceLedger(task_id="execution_a")
    proposal = Claim(claim_id="p", task_id="execution_a", originating_agent="agent", claim_text="Original.")
    await ledger.register_claim_proposals_batch([proposal])
    if status == ClaimStatus.SUPPORTED:
        with pytest.raises(ValueError, match="independent"):
            await ledger.update_claim_status("p", status)
        return
    await ledger.update_claim_status("p", status)
    with pytest.raises(ValueError, match="needing revision"):
        await ledger.apply_repair("p", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, [], [])


@pytest.mark.asyncio
async def test_repair_rejects_supported_new_proposal_without_mutation():
    ledger = EvidenceLedger(task_id="execution_a")
    await ledger.register_claim(Claim(
        claim_id="parent", task_id="execution_a", originating_agent="agent",
        claim_text="Original.", status=ClaimStatus.NEEDS_REVISION,
    ))
    proposal = Claim(
        claim_id="p", task_id="execution_a", originating_agent="agent", claim_text="New.",
        is_deliberation_proposal=True, status=ClaimStatus.SUPPORTED,
    )
    with pytest.raises(ValueError, match="unregistrable"):
        await ledger.apply_repair("parent", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, [proposal], [])
    assert (await ledger.get_claim("parent")).claim_text == "Original."
    assert await ledger.get_claim("p") is None


@pytest.mark.asyncio
async def test_repair_rejects_duplicate_new_claim_ids():
    ledger = EvidenceLedger(task_id="execution_a")
    await ledger.register_claim(Claim(
        claim_id="parent", task_id="execution_a", originating_agent="agent",
        claim_text="Original.", status=ClaimStatus.NEEDS_REVISION,
    ))
    claims = [
        Claim(claim_id="duplicate", task_id="execution_a", originating_agent="agent", claim_text=text)
        for text in ("First.", "Second.")
    ]
    with pytest.raises(ValueError, match="unregistrable"):
        await ledger.apply_repair("parent", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, claims, [])
    assert (await ledger.get_claim("parent")).claim_text == "Original."
    assert await ledger.get_claim("duplicate") is None


@pytest.mark.asyncio
async def test_repair_new_claim_rejects_foreign_evidence_atomically():
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="parent", task_id="execution", originating_agent="author",
        claim_text="Original.", status=ClaimStatus.NEEDS_REVISION,
    ))
    introduced = Claim(
        claim_id="new", task_id="execution", originating_agent="author",
        claim_text="New claim.", evidence_references=["foreign_evidence"],
    )
    with pytest.raises(ValueError, match="unregistered evidence"):
        await ledger.apply_repair("parent", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, [introduced], [])
    assert (await ledger.get_claim("parent")).claim_text == "Original."
    assert await ledger.get_claim("new") is None

    await ledger.register_evidence(Evidence(
        evidence_id="registered", source_reference="fixture", supporting_content="Evidence.",
        originating_agent="source",
    ))
    introduced.evidence_references = ["registered"]
    await ledger.apply_repair("parent", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, [introduced], [])
    assert [item.evidence_id for item in await ledger.get_evidence_for_claim("new")] == ["registered"]
    assert "new" in (await ledger.get_all_evidence())[0].associated_claim_ids


@pytest.mark.asyncio
async def test_ordinary_claim_cannot_be_supported_through_public_ledger_apis():
    ledger = EvidenceLedger()
    claim = Claim(claim_id="c", claim_text="An ordinary claim.", originating_agent="author")
    with pytest.raises(ValueError, match="independent"):
        await ledger.register_claim(claim.model_copy(update={"status": ClaimStatus.SUPPORTED}))
    with pytest.raises(ValueError, match="independent"):
        await ledger.register_claims_batch([claim.model_copy(update={"status": ClaimStatus.SUPPORTED})])
    await ledger.register_claim(claim)
    with pytest.raises(ValueError, match="independent"):
        await ledger.update_claim_status(
            "c", ClaimStatus.SUPPORTED,
            independent_review=ReviewFeedback(
                claim_id="c", decision=VerificationDecision.ACCEPT, reasoning="Untrusted.",
            ),
        )
    assert (await ledger.get_claim("c")).status == ClaimStatus.PENDING


@pytest.mark.asyncio
async def test_clear_resets_claim_and_evidence_indexes_and_evidence_is_isolated():
    ledger = EvidenceLedger(task_id="execution_a")
    for index in range(3):
        claim = Claim(
            claim_id=f"claim_{index}", task_id="execution_a", originating_agent="agent",
            claim_text="Repeated claim.",
        )
        await ledger.register_claim_proposals_batch([claim])
        evidence = Evidence(
            evidence_id="evidence", source_reference="fixture", supporting_content="Original.",
            originating_agent="agent", associated_claim_ids=[claim.claim_id],
        )
        await ledger.register_evidence(evidence)
        evidence.supporting_content = "Changed by caller."
        snapshot = (await ledger.get_evidence_for_claim(claim.claim_id))[0]
        snapshot.supporting_content = "Changed by reader."
        assert (await ledger.get_all_evidence())[0].supporting_content == "Original."
        await ledger.clear()
        assert not await ledger.get_all_claims()
        assert not await ledger.get_all_evidence()


@pytest.mark.asyncio
async def test_registered_evidence_validates_external_provenance_and_source_identity():
    ledger = EvidenceLedger(task_id="execution_a")
    invalid = Evidence(
        evidence_id="evidence", source_reference="unverified claim", supporting_content="A claim.",
        originating_agent="agent", provenance_verified=True,
    )
    with pytest.raises(ValueError, match="traceable external"):
        await ledger.register_evidence(invalid)
    evidence = Evidence(
        evidence_id="evidence", source_reference="fixture", supporting_content="Source content.",
        source_type=EvidenceSourceType.TOOL_RETRIEVED, originating_agent="agent",
        provenance_verified=True, metadata={"source_id": "doc", "chunk_id": "first"},
    )
    await ledger.register_evidence(evidence)
    conflicting = evidence.model_copy(deep=True)
    conflicting.metadata["chunk_id"] = "different"
    with pytest.raises(ValueError, match="collision"):
        await ledger.register_evidence(conflicting)


@pytest.mark.asyncio
async def test_proposal_reads_are_isolated_and_acceptance_requires_review(monkeypatch):
    from types import SimpleNamespace
    from config import settings
    from agents.synthesizer_agent import SynthesizerAgent

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    ledger = EvidenceLedger(task_id="execution_a")
    proposal = Claim(
        claim_id="proposal_1", task_id="execution_a", originating_agent="agent_1",
        claim_text="Unit testing can detect regressions.",
        source_provenance=[{"source_kind": "DELIBERATION_RESPONSE", "response_message_id": "response_1"}],
    )
    await ledger.register_claim_proposals_batch([proposal])
    proposal.status = ClaimStatus.SUPPORTED
    for snapshot in [await ledger.get_claim("proposal_1"), *(await ledger.get_all_claims())]:
        snapshot.status = ClaimStatus.SUPPORTED
    with pytest.raises(ValueError, match="independent"):
        await ledger.update_claim_status("proposal_1", ClaimStatus.SUPPORTED)
    with pytest.raises(ValueError, match="independent"):
        await ledger.update_claim_status(
            "proposal_1", ClaimStatus.SUPPORTED,
            independent_review=ReviewFeedback(
                claim_id="proposal_1", decision=VerificationDecision.ACCEPT, reasoning="Untrusted.",
            ),
        )
    with pytest.raises(ValueError, match="pending"):
        await ledger.register_claim(proposal)

    report = await ledger.generate_report()
    assert not report.accepted_claims
    assert [claim.claim_id for claim in report.unreviewed_claims] == ["proposal_1"]
    report.unreviewed_claims[0].status = ClaimStatus.SUPPORTED
    assert (await ledger.get_claim("proposal_1")).status == ClaimStatus.PENDING
    fallback = SynthesizerAgent._build_deterministic_fallback(
        specialist_results=[], verification_report=await ledger.generate_report(),
        unresolved_questions=[], partial_execution_notice=None, deliberation_report=None,
        synthesis_error=RuntimeError("Synthetic synthesis failure."),
    )
    assert "Unit testing can detect regressions." in fallback
    assert "UNREVIEWED" in fallback.upper()
    synthesis_client = GeminiClient(api_key="mock-key", client=MagicMock())
    synthesis_client.generate_text = AsyncMock(return_value="Synthetic synthesis.")
    synthesizer = SynthesizerAgent(llm_client=synthesis_client)
    await synthesizer.synthesize(
        task_description="Assess testing", specialist_results=[],
        verification_report=await ledger.generate_report(), unresolved_questions=[],
    )
    prompt = synthesis_client.generate_text.await_args.kwargs["prompt"]
    accepted_section = prompt.split("- Accepted Claims", 1)[1].split("- Rejected Claims", 1)[0]
    assert "Unit testing can detect regressions." not in accepted_section
    assert "[UNREVIEWED]" in prompt and "Unit testing can detect regressions." in prompt

    reviewer = AdversarialReviewer(llm_client=GeminiClient(api_key="mock-key", client=MagicMock()))
    feedback = ReviewFeedback(
        claim_id="proposal_1", decision=VerificationDecision.ACCEPT, reasoning="Well-established practice.",
    )
    reviewer.reviewer_agent.evaluate_claims_batch_outcome = AsyncMock(
        return_value=SimpleNamespace(feedbacks=[feedback], error=None),
    )
    await reviewer.review_claims(ledger)
    reviewed = await ledger.get_claim("proposal_1")
    assert reviewed.status == ClaimStatus.SUPPORTED
    assert reviewed.is_deliberation_proposal
    assert reviewed.source_provenance[0]["response_message_id"] == "response_1"
    assert reviewed.verification_history[-1]["review_id"] == feedback.review_id
    assert [claim.claim_id for claim in (await ledger.generate_report()).accepted_claims] == ["proposal_1"]

@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    "assumption", "provenance", "evidence_register", "evidence_link", "limitation", "uncertainty",
])
async def test_reviewed_claim_reopens_on_material_changes(change):
    ledger = EvidenceLedger(task_id="execution")
    claim = Claim(
        claim_id="c", task_id="execution", claim_text="A reviewed claim.",
        originating_agent="author", source_provenance=[{"agent_id": "author"}],
    )
    await ledger.register_claim_proposals_batch([claim])
    feedback = ReviewFeedback(claim_id="c", decision=VerificationDecision.ACCEPT, reasoning="Reviewed.")
    await ledger._record_independent_review(
        feedback, ClaimStatus.SUPPORTED, "Reviewed.", [], [], await ledger.get_claim("c"),
    )
    duplicate = Claim(
        claim_id="duplicate", task_id="execution", claim_text="A reviewed claim.",
        originating_agent="author", source_provenance=[{"agent_id": "author"}],
    )
    if change == "assumption":
        duplicate.assumptions = ["A new assumption."]
        await ledger.register_claim_proposals_batch([duplicate])
    elif change == "provenance":
        duplicate.source_provenance.append({"agent_id": "another_author"})
        await ledger.register_claim_proposals_batch([duplicate])
    elif change in {"limitation", "uncertainty"}:
        setattr(duplicate, "limitations" if change == "limitation" else "uncertainty_notes",
                ["The underlying test results were fabricated."])
        await ledger.register_claim_proposals_batch([duplicate])
    else:
        evidence = Evidence(
            evidence_id="e", source_reference="fixture", supporting_content="New evidence.",
            originating_agent="source",
        )
        if change == "evidence_register":
            await ledger.register_evidence(evidence, associated_claim_ids=["c"])
        else:
            await ledger.register_evidence(evidence)
            await ledger.link_claim_to_evidence("c", "e")
    stored = await ledger.get_claim("c")
    assert stored.status == ClaimStatus.PENDING
    assert stored.verification_history[-2]["review_id"] == feedback.review_id
    assert stored.verification_history[-1]["from_status"] == ClaimStatus.SUPPORTED


@pytest.mark.asyncio
async def test_reviewed_claim_ignores_nonmaterial_updates_and_is_snapshot_isolated():
    ledger = EvidenceLedger(task_id="execution")
    claim = Claim(claim_id="c", task_id="execution", claim_text="Original.", originating_agent="author")
    await ledger.register_claim(claim)
    await _accept_claim(ledger, "c")
    duplicate = claim.model_copy(deep=True)
    duplicate.updated_at = "non-material metadata"
    duplicate.source_provenance = [{
        "agent_id": "author", "role": "", "subtask_id": "", "updated_at": "later",
    }]
    await ledger.register_claim(duplicate)
    stored = await ledger.get_claim("c")
    assert stored.status == ClaimStatus.SUPPORTED
    stored.claim_text = "Changed outside ledger."
    claim.claim_text = "Changed by original caller."
    assert (await ledger.get_claim("c")).claim_text == "Original."
    stored.status = ClaimStatus.PENDING
    with pytest.raises(ValueError, match="collision"):
        await ledger.register_claim(stored)
    await ledger.update_claim_status("c", ClaimStatus.NEEDS_REVISION)
    await ledger.apply_repair("c", "Revised.", "", ClaimKind.FACTUAL_ASSERTION, [], [])
    revised = await ledger.get_claim("c")
    assert revised.status == ClaimStatus.PENDING
    assert revised.verification_history[-1]["original_claim_text"] == "Original."


@pytest.mark.asyncio
async def test_new_limitation_invalidates_an_inflight_review_snapshot():
    from utils.retry import LLMClientError

    ledger = EvidenceLedger(task_id="execution")
    claim = Claim(claim_id="c", task_id="execution", claim_text="The test passed.", originating_agent="author")
    await ledger.register_claim_proposals_batch([claim])
    snapshot = await ledger.get_claim("c")
    duplicate = claim.model_copy(update={"claim_id": "d", "limitations": ["The results were fabricated."]})
    await ledger.register_claim_proposals_batch([duplicate])
    feedback = ReviewFeedback(claim_id="c", decision=VerificationDecision.ACCEPT, reasoning="Reviewed.")
    with pytest.raises(LLMClientError, match="changed during review"):
        await ledger._record_independent_review(feedback, ClaimStatus.SUPPORTED, "Reviewed.", [], [], snapshot)
    assert (await ledger.get_claim("c")).status == ClaimStatus.PENDING


@pytest.mark.asyncio
async def test_independent_review_can_record_new_uncertainty_without_rejecting_its_snapshot(monkeypatch):
    from types import SimpleNamespace
    from config import settings

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="Unit testing can detect regressions.",
        originating_agent="author",
    ))
    feedback = ReviewFeedback(
        claim_id="c", decision=VerificationDecision.ACCEPT, reasoning="Reviewed.",
        uncertainty_notes=["Tests can miss defects."], limitations=["Not a guarantee."],
    )
    reviewer = AdversarialReviewer(llm_client=GeminiClient(api_key="mock-key", client=MagicMock()))
    reviewer.reviewer_agent.evaluate_claims_batch_outcome = AsyncMock(
        return_value=SimpleNamespace(feedbacks=[feedback], error=None),
    )
    await reviewer.review_claims(ledger)
    claim = await ledger.get_claim("c")
    assert claim.status == ClaimStatus.SUPPORTED
    assert claim.uncertainty_notes == feedback.uncertainty_notes
    assert claim.limitations == feedback.limitations


@pytest.mark.asyncio
async def test_review_cannot_accept_snapshot_after_new_evidence_arrives(monkeypatch):
    from types import SimpleNamespace
    from config import settings
    from utils.retry import LLMClientError

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim_proposals_batch([Claim(
        claim_id="c", task_id="execution", claim_text="Unit testing can detect regressions.",
        originating_agent="author",
    )])
    started, release = asyncio.Event(), asyncio.Event()
    reviewer_agent = MagicMock(agent_id="reviewer", role="Reviewer")

    async def evaluate(**kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace(feedbacks=[
            ReviewFeedback(claim_id="c", decision=VerificationDecision.ACCEPT, reasoning="Reviewed.")
        ], error=None)

    reviewer_agent.evaluate_claims_batch_outcome = AsyncMock(side_effect=evaluate)
    client = GeminiClient(api_key="mock-key", client=MagicMock())
    reviewer = AdversarialReviewer(reviewer_agent=reviewer_agent, llm_client=client)
    task = asyncio.create_task(reviewer.review_claims(ledger))
    await started.wait()
    await ledger.register_evidence(Evidence(
        evidence_id="e", source_reference="fixture", supporting_content="Contrary context.",
        originating_agent="source",
    ), associated_claim_ids=["c"])
    release.set()
    with pytest.raises(LLMClientError, match="changed during review"):
        await task
    assert (await ledger.get_claim("c")).status == ClaimStatus.PENDING


@pytest.mark.asyncio
async def test_claim_extractor_from_result():
    """Verify ClaimExtractor converts pre-identified claims in TaskResult."""
    result = TaskResult(
        subtask_id="T1",
        agent_id="agent_1",
        role="Systems Architect",
        output="Complete architecture report.",
        claims=["Postgres handles 10,000 writes/sec with sharding", "Redis caching reduces DB read load by 80%"],
        assumptions=["Standard SSD NVMe drives used"],
    )
    extractor = ClaimExtractor(llm_client=MagicMock())
    claims = await extractor.extract_claims_from_result(result, task_id="task_123")

    assert len(claims) == 2
    assert claims[0].originating_agent == "agent_1"
    assert claims[0].originating_role == "Systems Architect"
    assert "10,000 writes/sec" in claims[0].claim_text
    assert claims[0].status == ClaimStatus.PENDING


@pytest.mark.asyncio
async def test_claim_extractor_generates_stable_ids_for_same_source_claims():
    result = TaskResult(
        subtask_id="T1",
        agent_id="agent_1",
        role="Systems Architect",
        output="Architecture notes.",
        claims=["A single source makes this assertion stable."],
    )
    extractor = ClaimExtractor(llm_client=MagicMock())

    first = await extractor.extract_claims_from_result(result, task_id="execution_a")
    second = await extractor.extract_claims_from_result(result, task_id="execution_b")

    assert first[0].claim_id == second[0].claim_id


@pytest.mark.asyncio
async def test_claim_extractor_registers_all_preidentified_claims_without_llm():
    client = MagicMock()
    client.generate_structured = AsyncMock()
    result = TaskResult(
        subtask_id="T4",
        agent_id="agent_reliability",
        role="Reliability Specialist",
        output="Detailed reliability analysis.",
        claims=[f"Reliability assertion number {index} is stated." for index in range(10)],
    )

    claims = await ClaimExtractor(llm_client=client).extract_claims_from_result(result, task_id="exec_test")

    assert len(claims) == 10
    assert all(claim.originating_agent == "agent_reliability" for claim in claims)
    assert all(claim.subtask_id == "T4" for claim in claims)
    assert all(claim.source_provenance[0]["role"] == "Reliability Specialist" for claim in claims)
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_claim_extraction_failure_is_returned_as_diagnostic_without_fabrication():
    from utils.retry import LLMQuotaExhaustedError

    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=LLMQuotaExhaustedError("provider quota exhausted"))
    result = TaskResult(
        subtask_id="T2",
        agent_id="agent_privacy",
        role="Privacy Specialist",
        output="The report contains prose but no pre-identified claims.",
    )

    outcome = await ClaimExtractor(llm_client=client).extract_claims_with_diagnostics(result)

    assert outcome.claims == []
    assert outcome.source == "failed"
    assert isinstance(outcome.error, LLMQuotaExhaustedError)


@pytest.mark.asyncio
async def test_claims_discovered_before_extraction_error_are_preserved():
    client = MagicMock()
    client.generate_structured = AsyncMock(
        return_value=MagicMock(
            claims=["First discovered assertion is preserved.", None],
            assumptions=[],
        )
    )
    result = TaskResult(
        subtask_id="T5",
        agent_id="agent_test",
        role="Test Specialist",
        output="Source report",
    )

    outcome = await ClaimExtractor(llm_client=client).extract_claims_with_diagnostics(result)

    assert len(outcome.claims) == 1
    assert outcome.claims[0].claim_text == "First discovered assertion is preserved."
    assert outcome.error is not None


@pytest.mark.asyncio
async def test_ledger_deduplicates_claims_and_merges_specialist_provenance():
    ledger = EvidenceLedger(task_id="dedupe_test")
    first = Claim(
        claim_id="c1",
        claim_text="Target latency should remain below 50 ms.",
        originating_agent="agent_arch",
        originating_role="Architect",
        subtask_id="T1",
    )
    duplicate = Claim(
        claim_id="c2",
        claim_text="  target latency should remain below 50 ms. ",
        originating_agent="agent_reliability",
        originating_role="Reliability Specialist",
        subtask_id="T4",
    )

    registered_ids = await ledger.register_claims_batch([first, duplicate])
    claims = await ledger.get_all_claims()

    assert registered_ids == ["c1", "c1"]
    assert len(claims) == 1
    assert {source["subtask_id"] for source in claims[0].source_provenance} == {"T1", "T4"}


@pytest.mark.asyncio
async def test_ledger_moves_unresolved_references_to_unverified_and_rejects_dangling_evidence():
    ledger = EvidenceLedger(task_id="reference_validation")
    claim = Claim(
        claim_id="claim_reference",
        claim_text="A claim with a cited but unregistered source.",
        originating_agent="agent_1",
        evidence_references=["missing_evidence"],
        unverified_evidence_references=["https://example.invalid/report"],
    )

    await ledger.register_claim(claim)
    registered = await ledger.get_claim("claim_reference")
    assert registered.evidence_references == []
    assert registered.unverified_evidence_references == [
        "https://example.invalid/report",
        "missing_evidence",
    ]

    with pytest.raises(ValueError, match="unregistered claim IDs"):
        await ledger.register_evidence(
            Evidence(
                evidence_id="evidence_dangling",
                source_reference="fixture",
                supporting_content="Fixture evidence.",
                originating_agent="agent_1",
                associated_claim_ids=["claim_missing"],
            )
        )


def test_record_ids_are_validated_and_external_labels_need_trusted_provenance():
    with pytest.raises(ValidationError, match="Claim IDs"):
        Claim(
            claim_id="claim with spaces",
            claim_text="A valid claim statement.",
            originating_agent="agent_1",
        )
    with pytest.raises(ValidationError, match="stable evidence identifiers"):
        Claim(
            claim_id="claim_valid",
            claim_text="A claim with an invalid reference.",
            originating_agent="agent_1",
            evidence_references=["https://example.invalid/source"],
        )

    spoofed = Evidence(
        evidence_id="evidence_spoof",
        source_type=EvidenceSourceType.TOOL_RETRIEVED,
        source_reference="https://example.invalid/benchmark",
        supporting_content="A claimed performance measurement.",
        originating_agent="agent_1",
    )
    assert spoofed.externally_verifiable is False
    assert spoofed.model_dump()["externally_verifiable"] is False


@pytest.mark.asyncio
async def test_evidence_ledger_lifecycle():
    """Verify registering, linking, and reporting on claims and evidence in EvidenceLedger."""
    ledger = EvidenceLedger(task_id="task_123")

    claim = Claim(
        claim_id="c1",
        claim_text="AES-256 is quantum-resistant against known Grover attacks within 128-bit security margin",
        originating_agent="sec_agent",
        originating_role="Security Specialist",
    )
    await ledger.register_claim(claim)

    evidence = Evidence(
        evidence_id="e1",
        source_type=EvidenceSourceType.DOMAIN_KNOWLEDGE,
        source_reference="NIST Post-Quantum Cryptography Guidelines",
        supporting_content="Grover's algorithm halves key length; AES-256 retains 128 bits of security.",
        originating_agent="sec_agent",
        associated_claim_ids=["c1"],
    )
    await ledger.register_evidence(evidence)

    # Check evidence association
    linked_ev = await ledger.get_evidence_for_claim("c1")
    assert len(linked_ev) == 1
    assert linked_ev[0].evidence_id == "e1"

    # Update claim status
    await _accept_claim(ledger, "c1")

    # Generate report
    report = await ledger.generate_report()
    assert report.total_claims == 1
    assert len(report.accepted_claims) == 1
    # Defined formula: Supported / (Supported + Rejected + Needs Revision + Unverifiable) * 100
    assert report.support_rate == 100.0
    assert report.reviewed_claim_count == 1
    assert report.unreviewed_count == 0


def test_claim_validator_flags_superlatives():
    """Verify ClaimValidator flags ungrounded absolutes."""
    c_bad = Claim(
        claim_id="c_bad",
        claim_text="Our system is 100% secure and will achieve zero latency under any load.",
        originating_agent="a1",
    )
    is_valid, issues = ClaimValidator.validate_claim_structure(c_bad)
    assert is_valid is False
    assert any("100% secure" in issue for issue in issues)
    assert any("zero latency" in issue for issue in issues)

    c_good = Claim(
        claim_id="c_good",
        claim_text="Database read replicas scale throughput to approximately 25,000 reads per second.",
        originating_agent="a1",
    )
    is_valid_good, issues_good = ClaimValidator.validate_claim_structure(c_good)
    assert is_valid_good is True
    assert len(issues_good) == 0


def test_claim_validator_flags_fabricated_empirical_evidence():
    """Verify ClaimValidator flags empirical results stated without evidence artifacts."""
    c_unbacked = Claim(
        claim_id="c_bench",
        claim_text="Our benchmarks proved that Redis delivers 0.5ms response times across all shards.",
        originating_agent="a1",
        evidence_references=[],  # No evidence attached!
    )
    is_valid, issues = ClaimValidator.validate_claim_structure(c_unbacked)
    assert is_valid is False
    assert any("benchmarks proved" in issue or "empirical test result" in issue for issue in issues)


@pytest.mark.parametrize(
    "reference",
    ["ev_not_registered", "https://example.invalid/performance-report"],
)
def test_unresolved_id_or_agent_url_is_not_external_evidence(reference):
    claim = Claim(
        claim_id="c_unresolved_reference",
        claim_text="We measured throughput of 20,000 requests per second.",
        originating_agent="agent_perf",
        claim_kind=ClaimKind.EMPIRICAL_RESULT,
        evidence_references=(
            [reference] if "://" not in reference else []
        ),
        unverified_evidence_references=(
            [] if "://" not in reference else [reference]
        ),
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(claim)

    assert is_valid is False
    assert any("no external evidence" in issue.lower() for issue in issues)


@pytest.mark.parametrize(
    "reference",
    ["evidence_id_not_in_ledger", "https://example.invalid/benchmark-report"],
)
def test_unresolved_reference_or_agent_url_is_not_external_evidence(reference):
    claim = Claim(
        claim_id="c_unresolved_ref",
        claim_text="We measured throughput of 20,000 requests per second.",
        originating_agent="agent_perf",
        claim_kind=ClaimKind.EMPIRICAL_RESULT,
        evidence_references=(
            [reference] if "://" not in reference else []
        ),
        unverified_evidence_references=(
            [] if "://" not in reference else [reference]
        ),
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(claim)

    assert is_valid is False
    assert any("no external evidence" in issue.lower() for issue in issues)


def test_claim_extractor_distinguishes_targets_assumptions_recommendations_and_results():
    from verification.claim_extractor import classify_claim_kind

    assert classify_claim_kind("Target latency should be below 50 ms.") == ClaimKind.PROPOSED_TARGET
    assert classify_claim_kind("Assumption: the network is reliable.") == ClaimKind.ASSUMPTION
    assert classify_claim_kind("We recommend local edge processing.") == ClaimKind.RECOMMENDATION
    assert classify_claim_kind("We measured 12 ms p95 latency in a pilot.") == ClaimKind.EMPIRICAL_RESULT


def test_claim_kind_prevents_empirical_acceptance_without_external_artifact():
    empirical_claim = Claim(
        claim_id="c_uptime",
        claim_text="The system achieved 99.9% uptime.",
        originating_agent="agent_reliability",
        claim_kind=ClaimKind.EMPIRICAL_RESULT,
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(empirical_claim, evidence_items=[])

    assert is_valid is False
    assert any("no external evidence" in issue for issue in issues)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim_kind",
    [ClaimKind.PROPOSED_TARGET, ClaimKind.ASSUMPTION, ClaimKind.RECOMMENDATION],
)
async def test_reviewer_does_not_accept_non_factual_claim_categories(claim_kind):
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=_mock_llm_response(
            '{"reviews":[{"claim_id":"typed_claim","decision":"ACCEPT",'
            '"reasoning":"Looks reasonable.","is_supported_by_evidence":true,'
            '"is_evidence_relevant":true,"logically_valid":true}]}'
        )
    )
    claim = Claim(
        claim_id="typed_claim",
        claim_text="Target uptime should be 99.9%.",
        originating_agent="agent_reliability",
        claim_kind=claim_kind,
    )
    ledger = EvidenceLedger(task_id="typed_claim_test")
    await ledger.register_claim(claim)

    feedback = await AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client)
    ).review_claims(ledger=ledger, task_context="Review performance claims")

    assert feedback[0].decision == VerificationDecision.REQUEST_REVISION
    assert "cannot be accepted as an established factual result" in feedback[0].reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim_text, expected",
    [
        ("Unit tests catch regressions early when code is refactored.", VerificationDecision.ACCEPT),
        ("Unit tests reduce bug-fix time by up to 30% in Python projects.", VerificationDecision.REQUEST_REVISION),
    ],
)
async def test_general_mode_accepts_textbook_claims_but_not_unsourced_numbers(monkeypatch, claim_text, expected):
    from config import settings

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=_mock_llm_response(
            '{"reviews":[{"claim_id":"gk_claim","decision":"ACCEPT",'
            '"reasoning":"General knowledge (not externally evidenced): standard practice.",'
            '"is_supported_by_evidence":false,"is_evidence_relevant":false,"logically_valid":true}]}'
        )
    )
    claim = Claim(claim_id="gk_claim", claim_text=claim_text, originating_agent="agent_testing")
    ledger = EvidenceLedger(task_id="general_mode_test")
    await ledger.register_claim(claim)

    reviewer = AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client)
    )
    feedback = await reviewer.review_claims(ledger=ledger, task_context="Benefits of unit testing")

    assert feedback[0].decision == expected
    assert feedback[0].llm_decision == VerificationDecision.ACCEPT
    assert feedback[0].deterministic_check_ids
    assert reviewer.deterministic_checks
    if expected == VerificationDecision.ACCEPT:
        from agents.reviewer_agent import GENERAL_KNOWLEDGE_PREFIX

        assert feedback[0].reasoning.startswith(GENERAL_KNOWLEDGE_PREFIX)
        assert feedback[0].reasoning.count(GENERAL_KNOWLEDGE_PREFIX) == 1


@pytest.mark.asyncio
async def test_general_mode_labels_unlabeled_evidence_free_acceptance(monkeypatch):
    from agents.reviewer_agent import GENERAL_KNOWLEDGE_PREFIX
    from config import settings

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=_mock_llm_response(
            '{"reviews":[{"claim_id":"gk2","decision":"ACCEPT","reasoning":"Standard practice."}]}'
        )
    )
    ledger = EvidenceLedger(task_id="gk_label_test")
    await ledger.register_claim(
        Claim(claim_id="gk2", claim_text="Tests document expected behaviour of code.", originating_agent="a1")
    )

    feedback = await AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client)
    ).review_claims(ledger=ledger, task_context="Benefits of unit testing")

    assert feedback[0].reasoning == f"{GENERAL_KNOWLEDGE_PREFIX} Standard practice."
    stored = (await ledger.get_all_claims())[0]
    assert GENERAL_KNOWLEDGE_PREFIX in stored.reviewer_feedback


@pytest.mark.asyncio
async def test_support_rate_calculation_reviewed_vs_unreviewed():
    """Verify support rate excludes unreviewed/pending claims and never divides by zero."""
    ledger = EvidenceLedger(task_id="rate_test", max_claims=30)

    # 13 supported claims
    for i in range(1, 14):
        cid = f"c{i}"
        await ledger.register_claim(Claim(claim_id=cid, claim_text=f"Valid claim {i}", originating_agent="a1"))
        await _accept_claim(ledger, cid)

    # 2 pending (unreviewed) claims
    for i in range(14, 16):
        cid = f"c{i}"
        await ledger.register_claim(Claim(claim_id=cid, claim_text=f"Pending claim {i}", originating_agent="a1"))

    report = await ledger.generate_report()
    assert report.total_claims == 15
    assert len(report.accepted_claims) == 13
    # 13 supported out of 13 REVIEWED claims = 100.0%, NOT 0.0% or 86.7%!
    assert report.support_rate == 100.0

    # Add 1 rejected claim
    await ledger.register_claim(Claim(claim_id="c_rej", claim_text="Invalid claim", originating_agent="a1"))
    await ledger.update_claim_status("c_rej", ClaimStatus.REJECTED)

    report2 = await ledger.generate_report()
    # 13 supported / 14 reviewed * 100 = 92.9%
    assert report2.support_rate == 92.9
    assert report2.reviewed_claim_count == 14


@pytest.mark.asyncio
async def test_zero_reviewed_claims_have_undefined_support_rate():
    ledger = EvidenceLedger(task_id="no_reviews", max_claims=10)
    await ledger.register_claim(
        Claim(claim_id="pending", claim_text="A claim awaiting review", originating_agent="a1")
    )

    report = await ledger.generate_report()

    assert report.support_rate is None
    assert report.unsupported_rate is None
    assert len(report.unreviewed_claims) == 1
    assert "No claims were reviewed" in report.summary_message


@pytest.mark.asyncio
async def test_batch_review_matches_cosmetically_altered_claim_ids_without_recovery():
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=_mock_llm_response(
            '{"reviews":['
            '{"claim_id":" [CLAIM_ABC123] ","decision":"REJECT","reasoning":"Contradicted."},'
            '{"claim_id":"def456","decision":"REQUEST_REVISION","reasoning":"Unsupported."}]}'
        )
    )
    ledger = EvidenceLedger(task_id="id_drift_test")
    for claim_id in ("claim_abc123", "claim_def456"):
        await ledger.register_claim(
            Claim(claim_id=claim_id, claim_text=f"Claim text for {claim_id} is here.", originating_agent="a1")
        )

    feedback = await AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client), batch_size=5
    ).review_claims(ledger=ledger, task_context="ID drift")

    assert mock_client.aio.models.generate_content.await_count == 1
    decisions = {fb.claim_id: fb.decision for fb in feedback}
    assert decisions == {
        "claim_abc123": VerificationDecision.REJECT,
        "claim_def456": VerificationDecision.REQUEST_REVISION,
    }


@pytest.mark.asyncio
async def test_adversarial_reviewer_batch_audit_success(monkeypatch):
    """Verify AdversarialReviewer audits multiple claims in a single batch call."""
    mock_client = MagicMock()
    review_batch_json = """{
        "reviews": [
            {
                "claim_id": "c1",
                "decision": "ACCEPT",
                "reasoning": "Backed by empirical evidence.",
                "critique": "",
                "suggested_fix": null,
                "is_supported_by_evidence": true,
                "is_evidence_relevant": true,
                "has_contradictions": false,
                "assumptions_presented_as_facts": false,
                "logically_valid": true
            },
            {
                "claim_id": "c2",
                "decision": "REJECT",
                "reasoning": "Direct contradiction with CAP theorem.",
                "critique": "Physically impossible consistency and availability during partition",
                "suggested_fix": null,
                "is_supported_by_evidence": false,
                "is_evidence_relevant": false,
                "has_contradictions": true,
                "assumptions_presented_as_facts": true,
                "logically_valid": false
            }
        ]
    }"""
    mock_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(review_batch_json))
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)
    monkeypatch.setattr("verification.adversarial_reviewer.settings.VERIFICATION_MODE", "strict")

    ledger = EvidenceLedger(task_id="task_batch")
    c1 = Claim(claim_id="c1", claim_text="Cache-aside pattern improves read latency.", originating_agent="a1")
    c2 = Claim(claim_id="c2", claim_text="Our distributed database provides strong consistency with zero latency across WAN.", originating_agent="a2")
    await ledger.register_claim(c1)
    await ledger.register_claim(c2)

    reviewer = AdversarialReviewer(llm_client=gemini_client, batch_size=5)
    feedback_list = await reviewer.review_claims(ledger=ledger, task_context="Architecture audit")

    assert len(feedback_list) == 2
    # Verify exact claim mapping
    assert feedback_list[0].claim_id == "c1"
    assert feedback_list[0].decision == VerificationDecision.REQUEST_REVISION
    assert feedback_list[1].claim_id == "c2"
    assert feedback_list[1].decision == VerificationDecision.REJECT

    updated_c1 = await ledger.get_claim("c1")
    assert updated_c1.status == ClaimStatus.NEEDS_REVISION
    updated_c2 = await ledger.get_claim("c2")
    assert updated_c2.status == ClaimStatus.REJECTED


@pytest.mark.asyncio
async def test_batch_reviewer_failure_never_accepts_claims():
    """Malformed reviews remain unreviewed instead of being counted as unverifiable."""
    mock_client = MagicMock()
    # Malformed response missing claim evaluations
    bad_batch_json = """{"reviews": []}"""
    mock_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(bad_batch_json))
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)

    ledger = EvidenceLedger(task_id="task_fail_safe")
    c1 = Claim(claim_id="c_unverified", claim_text="Critical architecture assertion.", originating_agent="a1")
    await ledger.register_claim(c1)

    reviewer = AdversarialReviewer(llm_client=gemini_client, batch_size=5)
    with pytest.raises(ReviewerOutputError):
        await reviewer.review_claims(ledger=ledger, task_context="Audit")

    claim_in_ledger = await ledger.get_claim("c_unverified")
    assert claim_in_ledger.status == ClaimStatus.PENDING


@pytest.mark.asyncio
async def test_quota_interruption_preserves_completed_reviews_and_leaves_other_claims_unreviewed():
    from utils.retry import LLMQuotaExhaustedError

    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        side_effect=[
            _mock_llm_response(
                '{"reviews":[{"claim_id":"c_first","decision":"REJECT",'
                '"reasoning":"The claim conflicts with the supplied fixture."}]}'
            ),
            LLMQuotaExhaustedError("provider quota exhausted"),
        ]
    )
    ledger = EvidenceLedger(task_id="partial_review")
    await ledger.register_claim(
        Claim(claim_id="c_first", claim_text="The first claim is contradicted.", originating_agent="a1")
    )
    await ledger.register_claim(
        Claim(claim_id="c_second", claim_text="The second claim is still pending.", originating_agent="a2")
    )
    reviewer = AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client),
        batch_size=2,
    )

    with pytest.raises(LLMQuotaExhaustedError):
        await reviewer.review_claims(ledger=ledger, task_context="Partial review test")

    assert len(reviewer.completed_feedbacks) == 1
    assert reviewer.completed_feedbacks[0].claim_id == "c_first"
    assert (await ledger.get_claim("c_first")).status == ClaimStatus.REJECTED
    assert (await ledger.get_claim("c_second")).status == ClaimStatus.PENDING
    report = await ledger.generate_report(review_decisions=reviewer.completed_feedbacks)
    assert report.reviewed_claim_count == 1
    assert report.unreviewed_count == 1
    assert report.support_rate == 0.0


@pytest.mark.asyncio
async def test_cancellation_preserves_completed_review_decisions():
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        side_effect=[
            _mock_llm_response(
                '{"reviews":[{"claim_id":"c_first","decision":"REJECT",'
                '"reasoning":"The claim conflicts with the supplied fixture."}]}'
            ),
            asyncio.CancelledError(),
        ]
    )
    ledger = EvidenceLedger(task_id="cancelled_review")
    await ledger.register_claim(
        Claim(claim_id="c_first", claim_text="The first claim is contradicted.", originating_agent="a1")
    )
    await ledger.register_claim(
        Claim(claim_id="c_second", claim_text="The second claim is still pending.", originating_agent="a2")
    )
    reviewer = AdversarialReviewer(
        llm_client=GeminiClient(api_key="mock_key", client=mock_client),
        batch_size=1,
    )

    with pytest.raises(asyncio.CancelledError):
        await reviewer.review_claims(ledger=ledger, task_context="Cancellation test")

    assert len(reviewer.completed_feedbacks) == 1
    assert (await ledger.get_claim("c_first")).status == ClaimStatus.REJECTED
    assert (await ledger.get_claim("c_second")).status == ClaimStatus.PENDING


@pytest.mark.parametrize(
    ("strategy", "guidance"),
    [
        (VerificationStrategy.LIGHTWEIGHT_INDEPENDENT, "concise independent check"),
        (VerificationStrategy.INDEPENDENT_CLAIM_REVIEW, "evidence relevance, sufficiency"),
        (VerificationStrategy.ADVERSARIAL, "adversarial scrutiny"),
    ],
)
def test_execution_modes_select_distinct_but_strict_review_depth(strategy, guidance):
    from agents.reviewer_agent import reviewer_system_instruction

    instruction = reviewer_system_instruction(strategy)

    assert guidance in instruction
    assert "Acceptance remains strict" in instruction


@pytest.mark.asyncio
async def test_unverifiable_vs_unreviewed_claims_in_support_rate():
    """Verify that unreviewed claims (interrupted audits) are excluded from the denominator,

    while unverifiable claims (reviewed but lacking evidence) are included.
    """
    ledger = EvidenceLedger(task_id="rate_distinction", max_claims=30)

    # 10 supported claims
    for i in range(1, 11):
        cid = f"supp_{i}"
        await ledger.register_claim(Claim(claim_id=cid, claim_text=f"Solid claim {i}", originating_agent="a1"))
        await _accept_claim(ledger, cid)

    # 2 unverifiable claims (audited by reviewer, found to lack provable evidence)
    for i in range(1, 3):
        cid = f"unver_{i}"
        await ledger.register_claim(Claim(claim_id=cid, claim_text=f"Unverifiable claim {i}", originating_agent="a1"))
        await ledger.update_claim_status(cid, ClaimStatus.UNVERIFIABLE, reviewer_feedback="Lacks verifiable external facts.")

    # 4 unreviewed claims (never audited due to quota/budget exhaustion interruption)
    for i in range(1, 5):
        cid = f"unrev_{i}"
        await ledger.register_claim(Claim(claim_id=cid, claim_text=f"Unreviewed claim {i}", originating_agent="a1"))
        await ledger.update_claim_status(cid, ClaimStatus.UNREVIEWED, reviewer_feedback="Audit interrupted before verification.")

    report = await ledger.generate_report()

    # Total claims registered
    assert report.total_claims == 16
    assert len(report.accepted_claims) == 10
    assert len(report.unverifiable_claims) == 2
    assert len(report.unreviewed_claims) == 4

    # Denominator must ONLY include reviewed claims: 10 supported + 2 unverifiable = 12 reviewed claims
    # Support rate = 10 / 12 = 83.3%
    # If unreviewed claims were erroneously counted as reviewed or UNVERIFIABLE,
    # the denominator would be 16, yielding 10 / 16 = 62.5%.
    assert report.support_rate == 83.3
    # Unsupported rate: (0 rejected + 2 unverifiable) / 12 reviewed = 16.7%
    assert report.unsupported_rate == 16.7
    assert "10 of 12 reviewed claims were supported (83.3%)" in report.summary_message
    assert "not factual accuracy" in report.summary_message
    assert "4 claim(s) unreviewed due to audit interruption" in report.summary_message


def test_evidence_independence_internal_reasoning_vs_external_data():
    """Verify that model reasoning is distinguishable from external evidence and empirical claims require external artifacts."""
    ev_reasoning = Evidence(
        evidence_id="ev_model_deduction",
        source_type=EvidenceSourceType.REASONING_INFERENCE,
        source_reference="Agent analytical reasoning",
        supporting_content="Deduction that Kafka partitions scale linearly based on key hashing.",
        originating_agent="Specialist_1",
    )
    assert ev_reasoning.is_external is False

    ev_domain = Evidence(
        evidence_id="ev_internal_knowledge",
        source_type=EvidenceSourceType.DOMAIN_KNOWLEDGE,
        source_reference="General LLM training data",
        supporting_content="Kafka partition concepts.",
        originating_agent="Specialist_1",
    )
    assert ev_domain.is_external is False

    ev_benchmark = Evidence(
        evidence_id="ev_real_test",
        source_type=EvidenceSourceType.BENCHMARK_DATA,
        provenance_verified=True,
        source_reference="load_test_results.json",
        supporting_content="Observed p99 latency of 1.2ms under 50k QPS load.",
        originating_agent="BenchmarkRunner",
    )
    assert ev_benchmark.is_external is True

    # Empirical claim: asserts benchmarks demonstrated throughput
    empirical_claim = Claim(
        claim_id="c_empirical",
        claim_text="Our benchmarks demonstrated that Redis achieves 80,000 requests per second.",
        originating_agent="Specialist_1",
        evidence_references=[ev_reasoning.evidence_id],
    )

    # When validated with only internal model reasoning, it MUST be flagged
    is_valid, issues = ClaimValidator.validate_claim_structure(empirical_claim, evidence_items=[ev_reasoning])
    assert is_valid is False
    assert any("asserts empirical test result" in issue for issue in issues)

    # When validated with real benchmark data, it passes structural provenance
    empirical_claim.evidence_references = [ev_benchmark.evidence_id]
    is_valid_with_ext, issues_ext = ClaimValidator.validate_claim_structure(empirical_claim, evidence_items=[ev_benchmark])
    assert is_valid_with_ext is True
    assert len(issues_ext) == 0


@pytest.mark.asyncio
async def test_reviewer_acceptance_does_not_override_empirical_evidence_requirement():
    """Verify that if LLM reviewer falsely ACCEPTs an empirical claim without external evidence,

    AdversarialReviewer's validation layer downgrades the verdict to REQUEST_REVISION.
    """
    mock_client = MagicMock()
    # LLM reviewer attempts to ACCEPT an empirical claim without real evidence
    batch_json = """{
        "reviews": [
            {
                "claim_id": "c_bench",
                "decision": "ACCEPT",
                "reasoning": "The model thinks this benchmark claim looks plausible.",
                "critique": "",
                "suggested_fix": null,
                "is_supported_by_evidence": true,
                "is_evidence_relevant": true,
                "has_contradictions": false,
                "assumptions_presented_as_facts": false,
                "logically_valid": true
            }
        ]
    }"""
    mock_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(batch_json))
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)

    ledger = EvidenceLedger(task_id="task_empirical_check")
    # Empirical claim citing only an internal reasoning evidence
    ev = Evidence(
        evidence_id="ev_reasoning_only",
        source_type=EvidenceSourceType.REASONING_INFERENCE,
        source_reference="Internal reasoning",
        supporting_content="Calculated estimate",
        originating_agent="Specialist_1",
    )
    await ledger.register_evidence(ev)

    claim = Claim(
        claim_id="c_bench",
        claim_text="We measured write speed of 500 MB/s across all storage nodes.",
        originating_agent="Specialist_1",
        evidence_references=[ev.evidence_id],
    )
    await ledger.register_claim(claim)

    reviewer = AdversarialReviewer(llm_client=gemini_client, batch_size=5)
    feedbacks = await reviewer.review_claims(ledger=ledger, task_context="Audit")

    assert len(feedbacks) == 1
    # Even though LLM returned ACCEPT, heuristic provenance protection must downgrade it!
    assert feedbacks[0].decision == VerificationDecision.REQUEST_REVISION
    assert "Heuristic Flag" in feedbacks[0].reasoning
    assert "asserts empirical test result" in feedbacks[0].reasoning

    # Ledger state must also reflect NEEDS_REVISION, NOT SUPPORTED
    updated_claim = await ledger.get_claim("c_bench")
    assert updated_claim.status == ClaimStatus.NEEDS_REVISION


def test_plain_user_assertion_cannot_validate_empirical_claim():
    """Verify that a plain user statement/assertion cannot independently validate an empirical claim."""
    user_statement = Evidence(
        evidence_id="ev_user_stmt",
        source_type=EvidenceSourceType.USER_INPUT,
        source_reference="User prompt: 'Our benchmark showed Redis throughput is 100k rps'",
        supporting_content="User states Redis achieves 100,000 rps in their private testing environment.",
        originating_agent="User",
    )
    assert user_statement.is_user_assertion is True
    assert user_statement.is_external is False

    empirical_claim = Claim(
        claim_id="c_redis_emp",
        claim_text="Our benchmarks showed Redis throughput reached 100,000 rps.",
        originating_agent="Specialist_1",
        evidence_references=[user_statement.evidence_id],
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(
        empirical_claim, evidence_items=[user_statement]
    )
    assert is_valid is False
    assert any("asserts empirical test result" in issue for issue in issues)


def test_uploaded_benchmark_report_qualifies_as_evidence():
    """Verify that an uploaded, inspectable benchmark report qualifies as external evidence."""
    benchmark_artifact = Evidence(
        evidence_id="ev_upload_bench",
        source_type=EvidenceSourceType.USER_PROVIDED_ARTIFACT,
        provenance_verified=True,
        artifact_type="benchmark_report",
        source_identifier="benchmarks/redis_load_2026.json",
        source_reference="Uploaded benchmark output file redis_load_2026.json",
        supporting_content="Measured throughput: 102,400 rps at p99 latency 1.1ms across 4 shards.",
        retrieval_timestamp="2026-11-04T12:00:00Z",
        evidence_location="results.summary.throughput",
        originating_agent="User",
    )
    assert benchmark_artifact.is_user_assertion is False
    assert benchmark_artifact.is_external is True

    empirical_claim = Claim(
        claim_id="c_redis_valid",
        claim_text="Our benchmarks showed Redis throughput reached 100,000 rps.",
        originating_agent="Specialist_1",
        evidence_references=[benchmark_artifact.evidence_id],
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(
        empirical_claim, evidence_items=[benchmark_artifact]
    )
    assert is_valid is True
    assert len(issues) == 0


def test_model_generated_inference_cannot_qualify_as_external_evidence():
    """Verify that model-generated inferences cannot qualify as external evidence for empirical claims."""
    model_inference = Evidence(
        evidence_id="ev_model_calc",
        source_type=EvidenceSourceType.REASONING_INFERENCE,
        source_reference="Specialist analytical derivation",
        supporting_content="Deduced from network bandwidth of 10Gbps that throughput could achieve 80k rps.",
        originating_agent="DatabaseArchitect",
    )
    assert model_inference.is_user_assertion is False
    assert model_inference.is_external is False

    empirical_claim = Claim(
        claim_id="c_model_emp",
        claim_text="We measured throughput of 80,000 rps under production stress tests.",
        originating_agent="DatabaseArchitect",
        evidence_references=[model_inference.evidence_id],
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(
        empirical_claim, evidence_items=[model_inference]
    )
    assert is_valid is False
    assert any("asserts empirical test result" in issue for issue in issues)


def test_traceable_tool_retrieved_source_qualifies():
    """Verify that traceable tool-retrieved sources qualify as external evidence."""
    tool_evidence = Evidence(
        evidence_id="ev_tool_perf",
        source_type=EvidenceSourceType.TOOL_RETRIEVED,
        provenance_verified=True,
        artifact_type="prometheus_query_result",
        source_identifier="tool://prometheus_query/lat_p99",
        source_reference="Prometheus metric query: histogram_quantile(0.99, rate(http_duration_bucket[5m]))",
        supporting_content="p99 write latency observed at 4.2ms across 12 node clusters.",
        retrieval_timestamp="2026-11-04T12:05:00Z",
        evidence_location="data.result[0].value",
        originating_agent="MetricsSpecialist",
    )
    assert tool_evidence.is_user_assertion is False
    assert tool_evidence.is_external is True

    empirical_claim = Claim(
        claim_id="c_tool_emp",
        claim_text="We measured latency of 4.2ms across the database cluster.",
        originating_agent="MetricsSpecialist",
        evidence_references=[tool_evidence.evidence_id],
    )

    is_valid, issues = ClaimValidator.validate_claim_structure(
        empirical_claim, evidence_items=[tool_evidence]
    )
    assert is_valid is True
    assert len(issues) == 0


@pytest.mark.asyncio
async def test_reviewer_acceptance_cannot_override_missing_evidence():
    """Verify that an LLM reviewer returning ACCEPT cannot override missing or non-qualifying evidence."""
    mock_client = MagicMock()
    batch_json = """{
        "reviews": [
            {
                "claim_id": "c_bench_user_say",
                "decision": "ACCEPT",
                "reasoning": "The reviewer accepts this claim based on the user's assertion.",
                "critique": "",
                "suggested_fix": null,
                "is_supported_by_evidence": true,
                "is_evidence_relevant": true,
                "has_contradictions": false,
                "assumptions_presented_as_facts": false,
                "logically_valid": true
            }
        ]
    }"""
    mock_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(batch_json))
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)

    ledger = EvidenceLedger(task_id="override_test")
    user_statement = Evidence(
        evidence_id="ev_user_unbacked",
        source_type=EvidenceSourceType.USER_ASSERTION,
        source_reference="User prompt comment",
        supporting_content="User remarked that the pilot test showed 500 MB/s throughput.",
        originating_agent="User",
    )
    await ledger.register_evidence(user_statement)

    claim = Claim(
        claim_id="c_bench_user_say",
        claim_text="Our pilot study proved write throughput exceeded 500 MB/s.",
        originating_agent="Specialist_1",
        evidence_references=[user_statement.evidence_id],
    )
    await ledger.register_claim(claim)

    reviewer = AdversarialReviewer(llm_client=gemini_client, batch_size=5)
    feedbacks = await reviewer.review_claims(ledger=ledger, task_context="Audit")

    assert len(feedbacks) == 1
    # Downgrade ACCEPT to REQUEST_REVISION because evidence is only a user assertion
    assert feedbacks[0].decision == VerificationDecision.REQUEST_REVISION
    assert "Heuristic Flag" in feedbacks[0].reasoning
    assert "asserts empirical test result" in feedbacks[0].reasoning

    updated_claim = await ledger.get_claim("c_bench_user_say")
    assert updated_claim.status == ClaimStatus.NEEDS_REVISION
    assert updated_claim.status != ClaimStatus.SUPPORTED
