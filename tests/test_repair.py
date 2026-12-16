import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
import pytest

from core.agent_factory import AgentFactory
from core.llm_client import GeminiClient
from models.schemas import ClaimStatus, EvidenceSourceType, VerificationDecision
from models.verification_models import Claim, Evidence, ReviewFeedback
from utils.retry import LLMBudgetExceededError, LLMQuotaExhaustedError, LLMTimeoutError
from utils.cost_policy import execution_budget_scope
from verification.adversarial_reviewer import AdversarialReviewer
from verification.evidence_ledger import EvidenceLedger
from verification.repair_engine import RepairEngine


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
async def test_repair_engine_successful_revision():
    """Verify RepairEngine routes critique for NEEDS_REVISION claim, gets revised claim, and triggers re-review."""
    ledger = EvidenceLedger(task_id="repair_test")
    c1 = Claim(
        claim_id="c1",
        claim_text="The system will handle unlimited traffic without failing.",
        originating_agent="agent_lead",
        originating_role="Lead Architect",
        status=ClaimStatus.NEEDS_REVISION,
        reviewer_feedback="[REQUEST_REVISION] Claim of 'unlimited traffic' needs realistic bounds.",
    )
    await ledger.register_claim(c1)

    # Mock LLM for repair response
    repair_json = """{
        "claim_id": "c1",
        "revised_claim_text": "The system will handle up to 50,000 QPS with horizontal pod autoscaling.",
        "additional_reasoning": "Bounded capacity to 50,000 QPS based on network bandwidth and cluster limits.",
        "new_evidence_references": [],
        "converted_to_assumption": false
    }"""
    mock_repair_client = MagicMock()
    mock_repair_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(repair_json))
    gemini_repair_client = GeminiClient(api_key="mock_key", client=mock_repair_client)

    # Mock reviewer for re-review (accepting the repaired claim in batch format)
    review_accept_json = """{
        "reviews": [
            {
                "claim_id": "c1",
                "decision": "ACCEPT",
                "reasoning": "Revised claim is realistically bounded.",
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
    mock_review_client = MagicMock()
    mock_review_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(review_accept_json))
    gemini_review_client = GeminiClient(api_key="mock_key", client=mock_review_client)

    reviewer = AdversarialReviewer(llm_client=gemini_review_client)
    factory = AgentFactory(llm_client=gemini_repair_client)
    factory._registry["agent_lead"] = MagicMock(role="Lead Architect")
    repair_engine = RepairEngine(max_repair_iterations=2, llm_client=gemini_repair_client)

    attempts = await repair_engine.execute_repair_loop(
        ledger=ledger,
        reviewer=reviewer,
        agent_factory=factory,
        task_context="Architecture load testing",
    )

    assert len(attempts) >= 1
    assert "up to 50,000 QPS" in attempts[0].revised_claim_text
    repaired_claim = await ledger.get_claim("c1")
    # The claimed QPS figure has no registered source; an agent-provided citation is not evidence.
    assert repaired_claim.status == ClaimStatus.NEEDS_REVISION
    assert len(attempts) == 2
    assert attempts[0].original_claim_text == "The system will handle unlimited traffic without failing."
    assert attempts[0].rejection_reason.startswith("[REQUEST_REVISION]")


@pytest.mark.asyncio
async def test_repair_engine_preserves_uncertainty_on_exhaustion():
    """Unresolved revisions retain their actual review status after the attempt limit."""
    ledger = EvidenceLedger(task_id="repair_fail_test")
    c1 = Claim(
        claim_id="c1",
        claim_text="Aliens built the pyramids in 2500 BC.",
        originating_agent="agent_spec",
        originating_role="Speculator",
        status=ClaimStatus.NEEDS_REVISION,
        reviewer_feedback="[REQUEST_REVISION] No archaeological evidence supports extraterrestrial origin.",
    )
    await ledger.register_claim(c1)

    # Mock repair that still fails to provide evidence
    repair_json = """{
        "claim_id": "c1",
        "revised_claim_text": "Extraterrestrial artifacts remain undiscovered under the Sphinx.",
        "additional_reasoning": "Speculative hypothesis.",
        "new_evidence_references": [],
        "converted_to_assumption": false
    }"""
    mock_repair_client = MagicMock()
    mock_repair_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(repair_json))
    gemini_repair_client = GeminiClient(api_key="mock_key", client=mock_repair_client)

    # Mock reviewer continuously rejecting
    review_reject_json = """{
        "reviews": [
            {
                "claim_id": "c1",
                "decision": "REQUEST_REVISION",
                "reasoning": "Still lacking empirical proof.",
                "critique": "Unproven speculation",
                "suggested_fix": null,
                "is_supported_by_evidence": false,
                "is_evidence_relevant": false,
                "has_contradictions": false,
                "assumptions_presented_as_facts": true,
                "logically_valid": false
            }
        ]
    }"""
    mock_review_client = MagicMock()
    mock_review_client.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(review_reject_json))
    gemini_review_client = GeminiClient(api_key="mock_key", client=mock_review_client)

    reviewer = AdversarialReviewer(llm_client=gemini_review_client)
    factory = AgentFactory(llm_client=gemini_repair_client)
    factory._registry["agent_spec"] = MagicMock(role="Speculator")
    repair_engine = RepairEngine(max_repair_iterations=1, llm_client=gemini_repair_client)

    await repair_engine.execute_repair_loop(
        ledger=ledger,
        reviewer=reviewer,
        agent_factory=factory,
    )

    repaired_claim = await ledger.get_claim("c1")
    assert repaired_claim.status == ClaimStatus.NEEDS_REVISION


@pytest.mark.asyncio
async def test_rejected_claims_are_not_repaired():
    """Verify that REJECTED claims are ineligible for automatic repair and remain REJECTED."""
    ledger = EvidenceLedger(task_id="reject_test")
    c_rej = Claim(
        claim_id="c_rej",
        claim_text="Plaintext passwords should be logged to stdout for debugging.",
        originating_agent="agent_bad",
        status=ClaimStatus.REJECTED,
        reviewer_feedback="[REJECT] Catastrophic security vulnerability.",
    )
    await ledger.register_claim(c_rej)

    mock_client = MagicMock()
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)
    reviewer = AdversarialReviewer(llm_client=gemini_client)
    factory = AgentFactory(llm_client=gemini_client)
    repair_engine = RepairEngine(max_repair_iterations=2, llm_client=gemini_client)

    attempts = await repair_engine.execute_repair_loop(
        ledger=ledger,
        reviewer=reviewer,
        agent_factory=factory,
    )

    # Must make zero repair attempts on REJECTED claims
    assert len(attempts) == 0
    c_after = await ledger.get_claim("c_rej")
    assert c_after.status == ClaimStatus.REJECTED


@pytest.mark.asyncio
async def test_supported_claims_are_not_repaired():
    """Verify that SUPPORTED claims are never repaired."""
    ledger = EvidenceLedger(task_id="supported_test")
    c_sup = Claim(
        claim_id="c_sup",
        claim_text="Database connections should use connection pooling.",
        originating_agent="agent_db",
    )
    await ledger.register_claim(c_sup)
    await _accept_claim(ledger, "c_sup")

    mock_client = MagicMock()
    gemini_client = GeminiClient(api_key="mock_key", client=mock_client)
    reviewer = AdversarialReviewer(llm_client=gemini_client)
    factory = AgentFactory(llm_client=gemini_client)
    repair_engine = RepairEngine(max_repair_iterations=2, llm_client=gemini_client)

    attempts = await repair_engine.execute_repair_loop(
        ledger=ledger,
        reviewer=reviewer,
        agent_factory=factory,
    )

    assert len(attempts) == 0
    c_after = await ledger.get_claim("c_sup")
    assert c_after.status == ClaimStatus.SUPPORTED


@pytest.mark.parametrize("status", [
    ClaimStatus.SUPPORTED, ClaimStatus.REJECTED, ClaimStatus.UNVERIFIABLE, ClaimStatus.UNREVIEWED,
])
@pytest.mark.asyncio
async def test_other_statuses_never_initiate_repair(status):
    ledger = EvidenceLedger()
    claim = Claim(
        claim_id="claim1", claim_text="A claim.", originating_agent="a1",
        status=ClaimStatus.PENDING if status == ClaimStatus.SUPPORTED else status,
    )
    await ledger.register_claim(claim)
    if status == ClaimStatus.SUPPORTED:
        await _accept_claim(ledger, "claim1")
    client = GeminiClient(api_key="mock_key", client=MagicMock())
    engine = RepairEngine(llm_client=client)
    assert await engine.execute_repair_loop(
        ledger, AdversarialReviewer(llm_client=client), AgentFactory(llm_client=client)
    ) == []
    assert (await ledger.get_claim("claim1")).status == status


@pytest.mark.asyncio
async def test_repair_rereview_preserves_original_and_reviews_new_claim():
    ledger = EvidenceLedger()
    claim = Claim(
        claim_id="c1", claim_text="The synthetic fixture always passes.", originating_agent="a1",
        status=ClaimStatus.NEEDS_REVISION, reviewer_feedback="This claim is too broad.",
    )
    await ledger.register_claim(claim)
    await ledger.register_evidence(Evidence(
        evidence_id="ev1", source_type=EvidenceSourceType.USER_PROVIDED_ARTIFACT,
        source_reference="synthetic fixture", supporting_content="A single example passes.",
        originating_agent="fixture", associated_claim_ids=["c1"], provenance_verified=True,
    ))
    await ledger.update_claim_status("c1", ClaimStatus.NEEDS_REVISION, "This claim is too broad.")
    mock_transport = MagicMock()
    mock_transport.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(json.dumps({
        "claim_id": "c1", "revised_claim_text": "The example in the fixture passes.",
        "additional_reasoning": "Narrowed to the example.",
        "new_evidence_references": ["ev1"], "introduced_claims": ["Another example might fail."],
    })))
    client = GeminiClient(api_key="mock_key", client=mock_transport)
    factory = AgentFactory(llm_client=client)
    factory._registry["a1"] = MagicMock(role="Specialist")
    reviewer = AdversarialReviewer(llm_client=client)

    async def rereview(ledger, target_claims, **kwargs):
        assert [item.claim_text for item in target_claims] == [
            "The example in the fixture passes.", "Another example might fail.",
        ]
        assert (await ledger.get_evidence_for_claim("c1"))[0].evidence_id == "ev1"
        await _accept_claim(ledger, "c1")
        await ledger.update_claim_status(target_claims[1].claim_id, ClaimStatus.UNVERIFIABLE, "Unknown.")
        return []

    reviewer.review_claims = AsyncMock(side_effect=rereview)
    engine = RepairEngine(max_repair_iterations=1, llm_client=client)
    attempts = await engine.execute_repair_loop(ledger, reviewer, factory)
    assert attempts[0].original_claim_text == "The synthetic fixture always passes."
    assert attempts[0].rejection_reason == "This claim is too broad."
    assert attempts[0].evidence_references == ["ev1"]
    assert attempts[0].introduced_claim_ids[0] != "c1"
    stored = await ledger.get_claim("c1")
    assert stored.claim_id == "c1" and stored.status == ClaimStatus.SUPPORTED
    assert any(item.get("original_claim_text") == attempts[0].original_claim_text for item in stored.verification_history)
    report = await ledger.generate_report(repair_history=attempts)
    assert report.total_claims == 2 and report.support_rate == 50.0
    assert len(await ledger.get_all_evidence()) == 1


@pytest.mark.asyncio
async def test_actual_repair_rereview_receives_challenge_and_revision_history():
    from models.verification_models import BatchReviewSchema, ClaimEvaluationSchema
    from verification.repair_engine import ClaimRevisionOutput

    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim(Claim(
        claim_id="c", task_id="execution", claim_text="All traffic is covered.",
        originating_agent="author", status=ClaimStatus.NEEDS_REVISION,
    ))
    client = GeminiClient(api_key="mock-key", client=MagicMock())
    prompts = []

    async def generate(**kwargs):
        if kwargs["response_schema"] is ClaimRevisionOutput:
            return ClaimRevisionOutput(claim_id="c", revised_claim_text="Some traffic is covered.")
        assert kwargs["response_schema"] is BatchReviewSchema
        prompts.append(kwargs["prompt"])
        return BatchReviewSchema(reviews=[ClaimEvaluationSchema(
            claim_id="c", decision=VerificationDecision.UNVERIFIABLE, reasoning="Not established.",
        )])

    client.generate_structured = AsyncMock(side_effect=generate)
    reviewer = AdversarialReviewer(llm_client=client)
    factory = MagicMock()
    factory.get_agent.return_value = MagicMock()
    context = "Peer objection: peak load is missing. Assessment: VALID. Owner response: sample is limited."
    attempts = await RepairEngine(max_repair_iterations=1, llm_client=client).execute_repair_loop(
        ledger, reviewer, factory, task_context="Task", deliberation_context=context,
    )
    assert context in prompts[0]
    assert "Some traffic is covered." in prompts[0]
    assert "All traffic is covered." in prompts[0]
    assert attempts[0].rereview_decisions[0].decision == VerificationDecision.UNVERIFIABLE


@pytest.mark.parametrize("payload", [
    {"claim_id": "wrong", "revised_claim_text": "A narrower claim."},
    {"claim_id": "c1", "revised_claim_text": "A narrower claim.", "new_evidence_references": ["invented"]},
    {"claim_id": "c1", "no_defensible_correction": True},
])
@pytest.mark.asyncio
async def test_invalid_repair_is_rejected_without_changing_original(payload):
    ledger = EvidenceLedger()
    claim = Claim(claim_id="c1", claim_text="Original claim.", originating_agent="a1",
                  status=ClaimStatus.NEEDS_REVISION)
    await ledger.register_claim(claim)
    mock_transport = MagicMock()
    mock_transport.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(json.dumps(payload)))
    client = GeminiClient(api_key="mock_key", client=mock_transport)
    factory = AgentFactory(llm_client=client)
    factory._registry["a1"] = MagicMock(role="Specialist")
    reviewer = AdversarialReviewer(llm_client=client)
    reviewer.review_claims = AsyncMock()
    engine = RepairEngine(max_repair_iterations=2, llm_client=client)
    attempts = await engine.execute_repair_loop(ledger, reviewer, factory)
    assert len(attempts) == 1 and attempts[0].outcome == "REJECTED_OUTPUT"
    assert claim.claim_text == "Original claim." and claim.status == ClaimStatus.NEEDS_REVISION
    reviewer.review_claims.assert_not_awaited()


@pytest.mark.parametrize("error", [
    LLMQuotaExhaustedError("quota"), LLMBudgetExceededError("budget"),
    LLMTimeoutError("timeout"), asyncio.CancelledError(),
])
@pytest.mark.asyncio
async def test_interrupted_rereview_preserves_revision_and_marks_unreviewed(error):
    ledger = EvidenceLedger()
    claim = Claim(claim_id="c1", claim_text="Original.", originating_agent="a1",
                  status=ClaimStatus.NEEDS_REVISION, reviewer_feedback="Too broad.")
    await ledger.register_claim(claim)
    mock_transport = MagicMock()
    mock_transport.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(json.dumps({
        "claim_id": "c1", "revised_claim_text": "Narrowed.",
    })))
    client = GeminiClient(api_key="mock_key", client=mock_transport)
    factory = AgentFactory(llm_client=client)
    factory._registry["a1"] = MagicMock(role="Specialist")
    reviewer = AdversarialReviewer(llm_client=client)
    reviewer.review_claims = AsyncMock(side_effect=error)
    engine = RepairEngine(max_repair_iterations=1, llm_client=client)
    with pytest.raises(type(error)):
        await engine.execute_repair_loop(ledger, reviewer, factory)
    assert (await ledger.get_claim("c1")).status == ClaimStatus.UNREVIEWED
    assert engine.attempts[0].original_claim_text == "Original."
    assert engine.attempts[0].revised_claim_text == "Narrowed."
    assert engine.attempts[0].outcome == "FAILED"


@pytest.mark.asyncio
@pytest.mark.parametrize("second_is_proposal", [False, True])
async def test_interrupted_rereview_preserves_completed_proposal_review(monkeypatch, second_is_proposal):
    from types import SimpleNamespace
    from config import settings
    from models.verification_models import ReviewFeedback
    from verification.repair_engine import ClaimRevisionOutput

    monkeypatch.setattr(settings, "VERIFICATION_MODE", "general")
    ledger = EvidenceLedger(task_id="execution")
    await ledger.register_claim_proposals_batch([Claim(
        claim_id="proposal", task_id="execution", claim_text="Testing always detects regressions.",
        originating_agent="author",
        source_provenance=[{"source_kind": "DELIBERATION_RESPONSE"}],
    )])
    await ledger.update_claim_status("proposal", ClaimStatus.NEEDS_REVISION, "Too broad.")
    if second_is_proposal:
        original_apply_repair = ledger.apply_repair

        async def apply_repair_with_proposal(*args):
            for item in args[4]:
                item.is_deliberation_proposal = True
                item.source_provenance.append({"source_kind": "DELIBERATION_RESPONSE"})
            await original_apply_repair(*args)

        monkeypatch.setattr(ledger, "apply_repair", apply_repair_with_proposal)
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=ClaimRevisionOutput(
        claim_id="proposal", revised_claim_text="Unit testing can detect regressions.",
        introduced_claims=["Another claim."],
    ))
    reviewer_agent = MagicMock(agent_id="reviewer", role="Reviewer")
    feedback = ReviewFeedback(
        claim_id="proposal", decision=VerificationDecision.ACCEPT, reasoning="General knowledge.",
    )
    reviewer_agent.evaluate_claims_batch_outcome = AsyncMock(side_effect=[
        SimpleNamespace(feedbacks=[feedback], error=None),
        LLMQuotaExhaustedError("synthetic quota"),
    ])
    reviewer = AdversarialReviewer(reviewer_agent=reviewer_agent, llm_client=client, batch_size=1)
    factory = MagicMock()
    factory.get_agent.return_value = MagicMock()
    engine = RepairEngine(max_repair_iterations=1, llm_client=client)
    with pytest.raises(LLMQuotaExhaustedError):
        await engine.execute_repair_loop(ledger, reviewer, factory)
    report = await ledger.generate_report(
        review_decisions=engine.rereview_decisions, repair_history=engine.attempts,
    )
    assert [claim.claim_id for claim in report.accepted_claims] == ["proposal"]
    assert [claim.claim_text for claim in report.unreviewed_claims] == ["Another claim."]
    assert report.unreviewed_claims[0].is_deliberation_proposal == second_is_proposal
    assert [item.claim_id for item in report.review_decisions] == ["proposal"]
    assert report.repair_history[0].rereview_decisions == [feedback]
    assert report.accepted_claims[0].verification_history[-1]["review_id"] == feedback.review_id


@pytest.mark.asyncio
async def test_repair_and_rereview_share_request_budget(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 1)
    ledger = EvidenceLedger()
    claim = Claim(
        claim_id="c1", claim_text="Original.", originating_agent="a1",
        status=ClaimStatus.NEEDS_REVISION, reviewer_feedback="Too broad.",
    )
    await ledger.register_claim(claim)
    transport = MagicMock()
    transport.aio.models.generate_content = AsyncMock(return_value=_mock_llm_response(json.dumps({
        "claim_id": "c1", "revised_claim_text": "Narrowed.",
    })))
    client = GeminiClient(api_key="mock_key", client=transport)
    factory = AgentFactory(llm_client=client)
    factory._registry["a1"] = MagicMock(role="Specialist")
    engine = RepairEngine(max_repair_iterations=1, llm_client=client)
    async with execution_budget_scope():
        with pytest.raises(LLMBudgetExceededError):
            await engine.execute_repair_loop(ledger, AdversarialReviewer(llm_client=client), factory)
    assert transport.aio.models.generate_content.await_count == 1
    assert (await ledger.get_claim("c1")).status == ClaimStatus.UNREVIEWED
    assert engine.attempts[0].revised_claim_text == "Narrowed."


@pytest.mark.asyncio
async def test_cancellation_during_repair_preserves_original_and_attempt():
    ledger = EvidenceLedger()
    claim = Claim(
        claim_id="c1", claim_text="Original.", originating_agent="a1",
        status=ClaimStatus.NEEDS_REVISION, reviewer_feedback="Too broad.",
    )
    await ledger.register_claim(claim)
    transport = MagicMock()
    transport.aio.models.generate_content = AsyncMock(side_effect=asyncio.CancelledError())
    client = GeminiClient(api_key="mock_key", client=transport)
    factory = AgentFactory(llm_client=client)
    factory._registry["a1"] = MagicMock(role="Specialist")
    engine = RepairEngine(max_repair_iterations=1, llm_client=client)
    with pytest.raises(asyncio.CancelledError):
        await engine.execute_repair_loop(ledger, AdversarialReviewer(llm_client=client), factory)
    assert claim.claim_text == "Original." and claim.status == ClaimStatus.NEEDS_REVISION
    assert engine.attempts[0].outcome == "FAILED"
