import asyncio
import json
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from communication.deliberation_coordinator import DeliberationCoordinator, deliberation_message_id
from communication.deliberation_policy import DeliberationPolicy
from communication.message import Message
from communication.message_bus import MessageBus
from communication.shared_context import SharedContext
from models.deliberation_models import (
    ChallengeAssessment,
    ChallengeCategory,
    DeliberationChallengePayload,
    DeliberationMessage,
    DeliberationMessageOrigin,
    DeliberationMessageType,
    DeliberationReport,
    DiscussionOutcomeStatus,
    DeliberationResponsePayload,
    DeliberationResponseType,
    DeliberationTerminationReason,
    DeliberationTrigger,
    DeliberationTriggerType,
)
from models.execution_policy import get_execution_mode_profile
from models.provider_call import ProviderCallStatus
from models.schemas import EvidenceSourceType, MessageType, TaskStatus
from models.task_models import SubTask, TaskPlan, TaskResult
from models.verification_models import Evidence
from core.providers.groq_client import GroqClient
from core.providers.gemini_client import GeminiClient
from utils.retry import (
    LLMBudgetExceededError,
    LLMStructuredOutputError,
    LLMRateLimitError,
    LLMQuotaExhaustedError,
    LLMTimeoutError,
    execute_with_retry,
)
from utils.token_tracker import TokenTracker
from utils.cost_policy import execution_budget_scope
from verification.evidence_ledger import EvidenceLedger


@pytest_asyncio.fixture(autouse=True)
async def shared_budget_for_coordinator(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr("config.settings.MEDHA_EXECUTION_MODE", "full")
    async with execution_budget_scope():
        yield


class StaticPolicy(DeliberationPolicy):
    def __init__(self, triggers):
        self.triggers = triggers

    def evaluate_triggers(self, *args, **kwargs):
        return list(self.triggers)


def make_plan():
    return TaskPlan(
        task="Coordinator test",
        subtasks=[
            SubTask(id="T1", role="Source", objective="Produce a finding"),
            SubTask(id="T2", role="Target", objective="Respond to a finding"),
        ],
    )


def make_results():
    return [
        TaskResult(
            task_id="exec_coord",
            subtask_id="T1",
            agent_id="agent_source",
            role="Source",
            status=TaskStatus.COMPLETED,
            output="Source output",
            claims=["Database read latency target is 50ms."],
        ),
        TaskResult(
            task_id="exec_coord",
            subtask_id="T2",
            agent_id="agent_target",
            role="Target",
            status=TaskStatus.COMPLETED,
            output="Target output",
        ),
    ]


def make_trigger(exchange_id="exchange_1", claim_reference="claim:exec_coord:T1:0"):
    return DeliberationTrigger(
        trigger_id=f"trigger_{exchange_id}",
        execution_id="exec_coord",
        exchange_id=exchange_id,
        correlation_id=f"corr_{exchange_id}",
        trigger_type=DeliberationTriggerType.CONFLICTING_CLAIMS,
        claim_reference=claim_reference,
        source_agent_id="agent_source",
        target_agent_id="agent_target",
        source_subtask_id="T1",
        target_subtask_id="T2",
        reason="Database latency figures have incompatible numeric values.",
        related_claim_text="Database read latency target is 50ms.",
    )


def make_agents(client):
    factory = MagicMock()
    source = MagicMock(agent_id="agent_source", model_name="source-model", temperature=0.2)
    target = MagicMock(agent_id="agent_target", model_name="target-model", temperature=0.1)
    source.role = "Source"
    target.role = "Target"
    source.client = MagicMock()
    target.client = MagicMock()

    def assessment(prompt):
        objection = prompt.split("Objection: ", 1)[1].split("\n", 1)[0]
        generic = objection in {
            "The agents disagree about the claim.",
            "I strongly disagree because your conclusion is simply wrong.",
        }
        return ChallengeAssessment(
            decision="INVALID" if generic else "VALID",
            reason="The objection is generic." if generic else "The objection identifies a concrete issue.",
        )

    async def owner_request(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            return assessment(kwargs["prompt"])
        return await client.generate_structured(**kwargs)

    source.client.generate_structured = AsyncMock(side_effect=owner_request)
    assessor = MagicMock(agent_id="assessment_agent", model_name="source-model", role="Assessor")
    assessor.client = MagicMock()

    async def assessor_request(**kwargs):
        return await source.client.generate_structured(**kwargs)

    assessor.client.generate_structured = AsyncMock(side_effect=assessor_request)
    factory.create_semantic_assessor.return_value = assessor

    async def challenge(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            return assessment(kwargs["prompt"])
        if kwargs["response_schema"] != DeliberationChallengePayload:
            return await client.generate_structured(**kwargs)
        prompt = kwargs["prompt"]
        refs = re.findall(r"^(claim:[^\s]+): ", prompt, re.MULTILINE)
        evidence_line = next(line for line in prompt.splitlines() if line.startswith("Registered evidence IDs: "))
        evidence = evidence_line.split(": ", 1)[1]
        return DeliberationChallengePayload(
            content="The latency measurement lacks a representative workload and supporting evidence.",
            challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
            related_claim_ids=refs,
            related_evidence_ids=[] if evidence == "none" else evidence.split(", "),
        )

    target.client.generate_structured = AsyncMock(side_effect=challenge)
    factory.get_agent.side_effect = lambda agent_id: {
        "agent_source": source,
        "agent_target": target,
    }.get(agent_id)
    return factory, source, target


async def make_evidence_ledger():
    ledger = EvidenceLedger(task_id="exec_coord")
    await ledger.register_evidence(Evidence(
        evidence_id="evidence_1", source_reference="test source",
        supporting_content="A workload sample.", originating_agent="agent_source",
    ))
    return ledger


@pytest.mark.asyncio
async def test_evidence_allowlist_requires_active_execution_ledger():
    trigger = make_trigger()
    with pytest.raises(ValueError, match="active execution ledger"):
        make_coordinator(MagicMock(), StaticPolicy([trigger]), registered_evidence_ids=["invented"])
    with pytest.raises(ValueError, match="different execution"):
        make_coordinator(MagicMock(), StaticPolicy([trigger]), evidence_ledger=EvidenceLedger(task_id="other"))
    coordinator, _, _, _, _ = make_coordinator(
        MagicMock(), StaticPolicy([trigger]), evidence_ledger=await make_evidence_ledger(),
        registered_evidence_ids=["invented"],
    )
    with pytest.raises(ValueError, match="not registered"):
        await coordinator.run()


def make_bus():
    bus = MessageBus(max_messages_per_execution=30, max_messages_per_agent=8)
    bus.register_agent("agent_source", execution_id="exec_coord", subtask_id="T1")
    bus.register_agent("agent_target", execution_id="exec_coord", subtask_id="T2")
    return bus


def make_response(trigger, response_type=DeliberationResponseType.CLARIFICATION, **kwargs):
    kwargs.setdefault("reply_to_message_id", deliberation_message_id(
        trigger.execution_id, trigger.exchange_id, "request"
    ))
    kwargs.setdefault("response_outcome", "UNRESOLVED")
    kwargs.setdefault("content", "The requested evidence remains unavailable.")
    owner_is_source = bool(trigger.claim_reference and ":T1:" in trigger.claim_reference)
    return DeliberationResponsePayload(
        execution_id=trigger.execution_id,
        exchange_id=trigger.exchange_id,
        correlation_id=trigger.correlation_id,
        sender_agent_id=trigger.source_agent_id if owner_is_source else trigger.target_agent_id,
        recipient_agent_id=trigger.target_agent_id if owner_is_source else trigger.source_agent_id,
        response_type=response_type,
        claim_reference=trigger.claim_reference,
        **kwargs,
    )


def make_coordinator(client, policy, **kwargs):
    factory, source, target = make_agents(client)
    bus = make_bus()
    tracker = TokenTracker(name="deliberation_test")
    results = make_results()
    if isinstance(policy, StaticPolicy):
        refs = [
            ref for trigger in policy.triggers
            for ref in [trigger.claim_reference, *trigger.related_claim_references] if ref
        ]
        if "claim:exec_coord:T1:1" in refs:
            results[0].claims.append("A second database latency claim.")
    coordinator = DeliberationCoordinator(
        execution_id="exec_coord",
        task_results=results,
        plan=make_plan(),
        agent_factory=factory,
        message_bus=bus,
        shared_context=SharedContext(task_id="exec_coord", task_description="Coordinator test"),
        token_tracker=tracker,
        policy=policy,
        **kwargs,
    )
    return coordinator, bus, tracker, source, target


def make_hanging_tracked_coordinator(timeout_seconds):
    coordinator, _, tracker, _, target = make_coordinator(
        MagicMock(),
        StaticPolicy([make_trigger()]),
        timeout_seconds=timeout_seconds,
    )
    started = asyncio.Event()

    async def hang(**kwargs):
        async with tracker.track_call(max_calls=25):
            async with tracker.provider_call(
                attempt_number=1,
                retry_number=0,
                max_retry_attempts=1,
                provider="gemini",
                model="target-model",
                model_version=None,
                temperature=kwargs["temperature"],
                timeout_seconds=kwargs["timeout_seconds"],
            ):
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await tracker.record_failure()
                    raise

    target.client.generate_structured = AsyncMock(side_effect=hang)
    return coordinator, tracker, started


@pytest.mark.asyncio
async def test_no_triggers_make_no_provider_calls():
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([]))

    report = await coordinator.run()

    assert report.triggered is False
    assert report.termination_reason == DeliberationTerminationReason.NO_RELEVANT_TRIGGER
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_outcome", "expected_status", "proposal"),
    [
        ("DEFENDED", DiscussionOutcomeStatus.PARTIALLY_RESOLVED, None),
        ("QUALIFIED", DiscussionOutcomeStatus.PARTIALLY_RESOLVED, "Latency may be 50ms under test conditions."),
        ("CORRECTED", DiscussionOutcomeStatus.PARTIALLY_RESOLVED, "The latency target is 100ms."),
        ("CONCEDED", DiscussionOutcomeStatus.RESOLVED, None),
        ("WITHDRAWN", DiscussionOutcomeStatus.WITHDRAWN, None),
        ("UNRESOLVED", DiscussionOutcomeStatus.UNRESOLVED, None),
    ],
)
async def test_structured_discussion_outcomes_preserve_original_claim(response_outcome, expected_status, proposal):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(
        trigger, response_outcome=response_outcome, proposed_claim_text=proposal,
    ))
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    original = list(coordinator.task_results[0].claims)

    report = await coordinator.run()

    assert [message.message_type for message in report.transcript] == [
        DeliberationMessageType.CLAIM_PRESENTATION,
        DeliberationMessageType.CHALLENGE,
        {
            "CONCEDED": DeliberationMessageType.CONCESSION,
            "WITHDRAWN": DeliberationMessageType.CLAIM_WITHDRAWAL,
            "UNRESOLVED": DeliberationMessageType.UNRESOLVED_OBJECTION,
        }.get(response_outcome, DeliberationMessageType.RESPONSE),
    ]
    assert [message.sequence for message in report.transcript] == [1, 2, 3]
    assert [message.message_id for message in report.transcript] == [
        message.message_id for message in bus.get_history(task_id="exec_coord")
    ]
    presentation, challenge, reply = report.transcript
    assert presentation.content == original[0]
    assert challenge.related_claim_ids == [trigger.claim_reference]
    assert challenge.sender_agent_id == "agent_target"
    assert reply.sender_agent_id == "agent_source"
    assert reply.response_to_message_id == challenge.message_id
    outcome = report.discussion_outcomes[0]
    assert outcome.status == expected_status
    assert outcome.challenge_ids == [challenge.message_id]
    assert outcome.response_ids == [reply.message_id]
    assert coordinator.task_results[0].claims == original
    assert "verification_status" not in outcome.model_dump()
    if proposal:
        assert outcome.proposed_claim_changes[0].original_text == original[0]
        assert outcome.proposed_claim_changes[0].proposed_text == proposal
    else:
        assert outcome.proposed_claim_changes == []


@pytest.mark.asyncio
async def test_registered_evidence_ids_are_carried_but_messages_are_not_evidence():
    trigger = make_trigger()
    trigger.related_evidence_ids = ["evidence_1"]
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(
        trigger, related_evidence_ids=["evidence_1"], evidence_references=["https://example.invalid/report"],
    ))
    coordinator, bus, _, _, _ = make_coordinator(
        client, StaticPolicy([trigger]), registered_evidence_ids=["evidence_1"],
        evidence_ledger=await make_evidence_ledger(),
    )
    report = await coordinator.run()
    challenge, response = report.transcript[1:]
    assert challenge.related_evidence_ids == response.related_evidence_ids == ["evidence_1"]
    assert response.unverified_evidence_references == ["https://example.invalid/report"]
    assert bus.get_history(task_id="exec_coord")[-1].evidence_references == ["evidence_1"]
    assert report.exchanges[0].evidence_references_verified is False


@pytest.mark.asyncio
async def test_removed_evidence_cannot_be_used_after_peer_generation():
    trigger = make_trigger()
    trigger.related_evidence_ids = ["evidence_1"]
    ledger = await make_evidence_ledger()
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([trigger]), evidence_ledger=ledger)

    async def remove_evidence(**kwargs):
        await ledger.clear()
        return DeliberationChallengePayload(
            content="Peak workload was excluded from the sample.",
            challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
            related_claim_ids=[trigger.claim_reference], related_evidence_ids=["evidence_1"],
        )

    peer.client.generate_structured = AsyncMock(side_effect=remove_evidence)
    report = await coordinator.run()
    assert len(report.transcript) == 1
    assert report.exchanges[0].challenge_validation.decision == "INVALID"
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_assessment_receives_uncited_contrary_evidence_and_records_truncation():
    trigger = make_trigger()
    ledger = await make_evidence_ledger()
    await ledger.register_evidence(Evidence(
        evidence_id="contrary", source_reference="contrary fixture",
        supporting_content="Peak traffic was included. " + "x" * 8000,
        originating_agent="agent_source", provenance_verified=True, source_type=EvidenceSourceType.TOOL_RETRIEVED,
    ))
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, owner, peer = make_coordinator(client, StaticPolicy([trigger]), evidence_ledger=ledger)
    peer.client.generate_structured = AsyncMock(return_value=DeliberationChallengePayload(
        content="Peak workload was excluded from the sample.",
        challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        related_claim_ids=[trigger.claim_reference], related_evidence_ids=["evidence_1"],
    ))
    captured = []

    async def assessment_or_response(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            captured.append(kwargs["prompt"])
            return ChallengeAssessment(decision="UNCERTAIN", reason="Evidence conflicts.")
        return await client.generate_structured(**kwargs)

    owner.client.generate_structured = AsyncMock(side_effect=assessment_or_response)
    report = await coordinator.run()
    assert "evidence_1 [peer-cited" in captured[0]
    assert "contrary [additional context" in captured[0]
    assert "Peak traffic was included." in captured[0]
    assert "contrary: " in report.exchanges[0].assessment_context_omissions[0]
    assert "omitted due to assessment context limit" in captured[0]
    client.generate_structured.assert_not_awaited()

@pytest.mark.asyncio
async def test_third_party_contrary_evidence_and_peer_truncation_are_auditable():
    trigger = make_trigger()
    ledger = await make_evidence_ledger()
    await ledger.register_evidence(Evidence(
        evidence_id="third_party", source_reference="independent fixture",
        supporting_content="Contrary evidence. " + "x" * 13000,
        originating_agent="third_agent", provenance_verified=True,
        source_type=EvidenceSourceType.TOOL_RETRIEVED,
        metadata={"source_id": "third_source", "chunk_id": "third_chunk"},
    ))
    client = MagicMock()
    coordinator, _, _, owner, peer = make_coordinator(client, StaticPolicy([trigger]), evidence_ledger=ledger)
    peer.client.generate_structured = AsyncMock(return_value=DeliberationChallengePayload(
        content="Peak workload was excluded from the sample.",
        challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        related_claim_ids=[trigger.claim_reference], related_evidence_ids=["evidence_1"],
    ))
    prompts = []

    async def assess(**kwargs):
        prompts.append(kwargs["prompt"])
        return ChallengeAssessment(decision="UNCERTAIN", reason="Context is incomplete.")

    owner.client.generate_structured = AsyncMock(side_effect=assess)
    report = await coordinator.run()
    peer_prompt = peer.client.generate_structured.await_args.kwargs["prompt"]
    assert "third_party" in peer_prompt and "Contrary evidence." in peer_prompt
    assert "peer challenge context limit" in peer_prompt
    assert "third_party" in prompts[0] and "assessment context limit" in prompts[0]
    exchange = report.exchanges[0]
    assert any(item["evidence_id"] == "third_party" for item in exchange.evidence_selection_decisions)
    assert exchange.challenge_context_omissions and exchange.assessment_context_omissions
    assert report.transcript[0].challenge_context_omissions == exchange.challenge_context_omissions


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["VALID", "INVALID"])
async def test_assessment_is_uncertain_with_truncated_evidence(decision):
    trigger = make_trigger()
    ledger = await make_evidence_ledger()
    await ledger.register_evidence(Evidence(
        evidence_id="long", source_reference="fixture", supporting_content="x" * 13000,
        originating_agent="third_agent", source_type=EvidenceSourceType.TOOL_RETRIEVED,
    ))
    client = MagicMock()
    coordinator, _, _, assessor_delegate, _ = make_coordinator(
        client, StaticPolicy([trigger]), evidence_ledger=ledger,
    )
    assessor_delegate.client.generate_structured = AsyncMock(
        return_value=ChallengeAssessment(decision=decision, reason="Original assessment."),
    )
    report = await coordinator.run()
    exchange = report.exchanges[0]
    assert exchange.assessment_context_omissions
    assert exchange.challenge_validation.decision == "UNCERTAIN"
    assert f"Original assessor decision {decision}" in exchange.challenge_validation.reason
    assert report.transcript[0].assessment_decision == "UNCERTAIN"
    assert f"Original assessor decision {decision}" in report.transcript[0].assessment_reason
    client.generate_structured.assert_not_called()


@pytest.mark.asyncio
async def test_shared_retrieved_chunk_is_available_to_later_citing_participant():
    trigger = make_trigger()
    ledger = EvidenceLedger(task_id="exec_coord")
    await ledger.register_evidence(Evidence(
        evidence_id="shared_chunk", source_reference="fixture", supporting_content="Peak traffic was excluded.",
        originating_agent="another_agent", metadata={"source_id": "source", "chunk_id": "chunk"},
    ))
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([trigger]), evidence_ledger=ledger)
    coordinator.task_results[0].evidence_items = [{
        "source": "retrieved_source", "source_id": "source", "chunk_id": "chunk",
        "supporting_content": "Peak traffic was excluded.",
    }]
    report = await coordinator.run()
    assert "shared_chunk" in peer.client.generate_structured.await_args.kwargs["prompt"]
    assert report.transcript[1].related_evidence_ids == ["shared_chunk"]


@pytest.mark.asyncio
async def test_selected_peer_generates_challenge_and_owner_receives_it():
    trigger = make_trigger()
    trigger.reason = "COORDINATOR PROPOSED WORDING MUST NOT BE COPIED"
    trigger.related_evidence_ids = ["evidence_1"]
    trigger.source_references = ["unverified-reference"]
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, peer = make_coordinator(
        client, StaticPolicy([trigger]), registered_evidence_ids=["evidence_1"],
        evidence_ledger=await make_evidence_ledger(),
    )
    objection = "The workload sample omits peak traffic, so the latency figure is not representative."
    peer.client.generate_structured = AsyncMock(return_value=DeliberationChallengePayload(
        content=objection, challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        related_claim_ids=[trigger.claim_reference], related_evidence_ids=["evidence_1"],
    ))
    report = await coordinator.run()
    peer_call = peer.client.generate_structured.await_args.kwargs
    assert peer_call["model"] == "target-model"
    assert peer_call["response_schema"] is DeliberationChallengePayload
    assert trigger.reason not in peer_call["prompt"]
    assert "Database read latency target is 50ms." in peer_call["prompt"]
    assert "evidence_1" in peer_call["prompt"]
    assert "unverified-reference" in peer_call["prompt"]
    assert "Target output" in peer_call["prompt"]
    assert report.transcript[1].content == objection
    assert report.transcript[1].origin == DeliberationMessageOrigin.PROVIDER_RESPONSE
    assert objection in client.generate_structured.await_args.kwargs["prompt"]
    assert report.transcript[2].response_to_message_id == report.transcript[1].message_id
    assert report.discussion_outcomes[0].outstanding_objections == [objection]
    assert "verification_status" not in report.discussion_outcomes[0].model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    "generic", "generic_with_reason", "unknown_claim", "unknown_evidence", "missing_evidence", "no_claim",
])
async def test_invalid_peer_challenge_never_reaches_owner(invalid):
    trigger = make_trigger()
    trigger.related_evidence_ids = ["evidence_1"]
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, peer = make_coordinator(
        client, StaticPolicy([trigger]), registered_evidence_ids=["evidence_1"],
        evidence_ledger=await make_evidence_ledger(),
    )
    data = {
        "content": "The latency measurement lacks supporting evidence.",
        "challenge_category": ChallengeCategory.UNSUPPORTED_CLAIM,
        "related_claim_ids": [trigger.claim_reference],
        "related_evidence_ids": ["evidence_1"],
    }
    if invalid == "generic":
        data["content"] = "The agents disagree about the claim."
    elif invalid == "generic_with_reason":
        data["content"] = "I strongly disagree because your conclusion is simply wrong."
    elif invalid == "unknown_claim":
        data["related_claim_ids"] = ["claim:exec_coord:T1:99"]
    elif invalid == "unknown_evidence":
        data["related_evidence_ids"] = ["unknown"]
    elif invalid == "missing_evidence":
        data["related_evidence_ids"] = []
    else:
        data["related_claim_ids"] = []
    peer.client.generate_structured = AsyncMock(return_value=DeliberationChallengePayload.model_construct(**data))
    report = await coordinator.run()
    assert len(report.transcript) == 1
    assert report.transcript[0].message_type == DeliberationMessageType.CLAIM_PRESENTATION
    assert report.transcript[0].peer_objection == data["content"]
    assert report.transcript[0].assessment_decision == "INVALID"
    assert report.termination_reason == DeliberationTerminationReason.AGENT_FAILURE
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("objection", "decision"), [
    ("I disagree because purple elephants.", "INVALID"),
    ("Peak workload was excluded from the sample.", "VALID"),
    ("La muestra excluyó la carga máxima.", "VALID"),
    ("No estoy de acuerdo porque sí.", "INVALID"),
    ("ピーク時の負荷はサンプルに含まれていません。", "VALID"),
    ("Je ne suis pas d'accord sans raison.", "INVALID"),
])
async def test_multilingual_challenge_assessment_is_recorded(objection, decision):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, owner, peer = make_coordinator(client, StaticPolicy([trigger]))
    peer.client.generate_structured = AsyncMock(return_value=DeliberationChallengePayload(
        content=objection, challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        related_claim_ids=[trigger.claim_reference],
    ))

    async def assess_or_respond(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            assert objection in kwargs["prompt"]
            assert "Database read latency target is 50ms." in kwargs["prompt"]
            return ChallengeAssessment(decision=decision, reason="Mocked semantic assessment.")
        return await client.generate_structured(**kwargs)

    owner.client.generate_structured = AsyncMock(side_effect=assess_or_respond)
    report = await coordinator.run()
    assert report.exchanges[0].challenge_content == objection
    assert report.exchanges[0].challenge_validation.decision == decision
    presentation = report.transcript[0]
    assert presentation.peer_objection == objection
    assert presentation.peer_objection_attempt_id == deliberation_message_id(
        "exec_coord", trigger.exchange_id, "request",
    )
    assert presentation.assessment_decision == decision
    assert presentation.assessment_reason == "Mocked semantic assessment."
    assert (len(report.transcript) == 3) is (decision == "VALID")
    if decision == "VALID":
        assert report.transcript[1].content == objection
    else:
        client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", [True, False])
async def test_semantic_assessment_distinguishes_paraphrase_from_new_issue(duplicate):
    first, second = make_trigger("one"), make_trigger("two")
    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=[make_response(first), make_response(second)])
    coordinator, _, _, owner, peer = make_coordinator(client, StaticPolicy([first]))
    second_text = (
        "The sample leaves out the busiest workload."
        if duplicate else "The sample includes peak load, but the latency timer is inaccurate."
    )
    peer.client.generate_structured = AsyncMock(side_effect=[
        DeliberationChallengePayload(
            content=text, challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
            related_claim_ids=[first.claim_reference],
        ) for text in ["Peak workload was excluded from the sample.", second_text]
    ])

    async def assess_or_respond(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            previous_id = deliberation_message_id("exec_coord", first.exchange_id, "request")
            return ChallengeAssessment(
                decision="VALID", reason="Compared the specific issues.",
                duplicate_of=previous_id if duplicate and second_text in kwargs["prompt"] else None,
            )
        return await client.generate_structured(**kwargs)

    owner.client.generate_structured = AsyncMock(side_effect=assess_or_respond)
    coordinator._started_at = time.perf_counter()
    report = DeliberationReport(execution_id="exec_coord")
    await coordinator._execute_exchange(first, report)
    result = await coordinator._execute_exchange(second, report)
    assert (result.request_message_id is None) is duplicate
    assert result.challenge_validation.duplicate_of == (
        deliberation_message_id("exec_coord", first.exchange_id, "request") if duplicate else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("private"), asyncio.TimeoutError()])
async def test_semantic_assessor_failure_preserves_partial_transcript(error):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, owner, _ = make_coordinator(client, StaticPolicy([trigger]))
    owner.client.generate_structured = AsyncMock(side_effect=error)
    report = await coordinator.run()
    assert len(report.transcript) == 1
    assert report.exchanges[0].challenge_validation.decision == "UNCERTAIN"
    assert report.transcript[0].peer_objection == report.exchanges[0].challenge_content
    assert report.transcript[0].assessment_decision == "UNCERTAIN"
    assert report.transcript[0].challenge_diagnostic == report.exchanges[0].diagnostic
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    assert "private" not in str(report.model_dump())
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_semantic_assessor_cancellation_preserves_partial_transcript():
    trigger = make_trigger()
    coordinator, _, _, owner, _ = make_coordinator(MagicMock(), StaticPolicy([trigger]))
    started = asyncio.Event()

    async def hang(**kwargs):
        started.set()
        await asyncio.Event().wait()

    owner.client.generate_structured = AsyncMock(side_effect=hang)
    task = asyncio.create_task(coordinator.run())
    await started.wait()
    task.cancel()
    report = await task
    assert report.termination_reason == DeliberationTerminationReason.TASK_CANCELLED
    assert len(report.transcript) == 1
    assert report.exchanges[0].challenge_validation.decision == "UNCERTAIN"
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED


@pytest.mark.asyncio
async def test_malformed_peer_output_is_safely_represented_in_transcript():
    trigger = make_trigger()
    coordinator, _, _, _, peer = make_coordinator(MagicMock(), StaticPolicy([trigger]))
    peer.client.generate_structured = AsyncMock(side_effect=LLMStructuredOutputError(
        "DeliberationChallengePayload", "private raw provider response", ValueError("invalid"),
    ))
    report = await coordinator.run()
    presentation = report.transcript[0]
    assert presentation.peer_objection == "[Malformed peer output withheld for safety.]"
    assert presentation.challenge_diagnostic == "Peer challenge generation returned malformed structured output."
    assert "private raw provider response" not in str(report.model_dump())
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reason"),
    [(RuntimeError("private peer failure"), DeliberationTerminationReason.AGENT_FAILURE),
     (LLMQuotaExhaustedError("private peer quota"), DeliberationTerminationReason.PROVIDER_FAILURE),
     (LLMBudgetExceededError("private peer budget"), DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED)],
)
async def test_peer_failure_has_no_coordinator_fallback(error, reason):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([trigger]))
    peer.client.generate_structured = AsyncMock(side_effect=error)
    report = await coordinator.run()
    assert report.termination_reason == reason
    assert len(report.transcript) == 1
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    assert "private peer" not in str(report.model_dump(mode="json"))
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_peer_cancellation_preserves_presentation():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([trigger]))
    started = asyncio.Event()

    async def hang(**kwargs):
        started.set()
        await asyncio.Event().wait()

    peer.client.generate_structured = AsyncMock(side_effect=hang)
    task = asyncio.create_task(coordinator.run())
    await started.wait()
    task.cancel()
    report = await task
    assert report.termination_reason == DeliberationTerminationReason.TASK_CANCELLED
    assert len(report.transcript) == 1
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_peer_retries_share_guarded_request_budget(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_LLM_CALLS_PER_TASK", 3)
    trigger = make_trigger()
    coordinator, _, tracker, owner, peer = make_coordinator(MagicMock(), StaticPolicy([trigger]))
    payload = DeliberationChallengePayload(
        content="The latency measurement lacks a representative workload and supporting evidence.",
        challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        related_claim_ids=[trigger.claim_reference],
    )
    sdk = MagicMock()
    sdk.chat.completions.create = AsyncMock(side_effect=[
        Exception("response_format json_object unsupported"),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload.model_dump(mode="json"))))],
                        usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(
            {"decision": "VALID", "reason": "The missing workload is specific.", "duplicate_of": None}
        )))], usage=None),
    ])
    guarded = GroqClient(api_key="offline-mock-key", default_model="openai/gpt-oss-20b",
                         token_tracker=tracker, client=sdk)
    owner.client = guarded
    peer.client = guarded
    owner.model_name = peer.model_name = "openai/gpt-oss-20b"
    assessor = coordinator.agent_factory.create_semantic_assessor.return_value
    assessor.model_name = "openai/gpt-oss-20b"
    assessor.client = GroqClient(
        api_key="offline-mock-key", default_model=assessor.model_name, token_tracker=tracker, client=sdk,
    )
    async with execution_budget_scope() as budget:
        report = await coordinator.run()
        remaining, _ = await budget.remaining()
    assert sdk.chat.completions.create.await_count == 3
    assert remaining == 0
    assert report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED
    assert [message.message_type for message in report.transcript] == [
        DeliberationMessageType.CLAIM_PRESENTATION, DeliberationMessageType.CHALLENGE,
    ]
    assert len(report.exchanges[0].provider_attempts) == 3


@pytest.mark.asyncio
async def test_gemini_peer_retry_consumes_shared_budget(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_LLM_CALLS_PER_TASK", 3)
    monkeypatch.setattr("core.providers.gemini_client.INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr("core.providers.gemini_client.MAX_RETRY_DELAY", 0)
    trigger = make_trigger()
    coordinator, _, tracker, owner, peer = make_coordinator(MagicMock(), StaticPolicy([trigger]))
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock(side_effect=[
        LLMRateLimitError("temporary limit"),
        SimpleNamespace(parsed=DeliberationChallengePayload(
            content="Peak workload was excluded from the sample.",
            challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
            related_claim_ids=[trigger.claim_reference],
        ), usage_metadata=None),
        SimpleNamespace(parsed=ChallengeAssessment(
            decision="VALID", reason="The sample limitation is specific.",
        ), usage_metadata=None),
    ])
    guarded = GeminiClient(
        api_key="offline-mock-key", default_model="gemini-3.8-flash",
        token_tracker=tracker, client=sdk,
    )
    owner.client = peer.client = guarded
    owner.model_name = peer.model_name = "gemini-3.8-flash"
    assessor = coordinator.agent_factory.create_semantic_assessor.return_value
    assessor.model_name = "gemini-3.8-flash"
    assessor.client = GeminiClient(
        api_key="offline-mock-key", default_model=assessor.model_name, token_tracker=tracker, client=sdk,
    )
    async with execution_budget_scope() as budget:
        report = await coordinator.run()
        remaining, _ = await budget.remaining()
    assert sdk.aio.models.generate_content.await_count == 3
    assert remaining == 0
    assert report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED
    assert len(report.transcript) == 2
    assert len(report.exchanges[0].provider_attempts) == 3
    assert {record.provider for record in tracker.get_provider_call_records("exec_coord")} == {"gemini"}


@pytest.mark.asyncio
async def test_gemini_peer_token_exhaustion_preserves_presentation(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_TOTAL_TOKENS_PER_TASK", 100)
    monkeypatch.setattr("config.settings.MAX_INPUT_TOKENS_PER_TASK", 100)
    trigger = make_trigger()
    coordinator, _, tracker, owner, peer = make_coordinator(MagicMock(), StaticPolicy([trigger]))
    sdk = MagicMock()
    sdk.aio.models.generate_content = AsyncMock()
    guarded = GeminiClient(
        api_key="offline-mock-key", default_model="gemini-3.8-flash",
        token_tracker=tracker, client=sdk,
    )
    owner.client = peer.client = guarded
    owner.model_name = peer.model_name = "gemini-3.8-flash"
    async with execution_budget_scope():
        report = await coordinator.run()
    assert report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED
    assert len(report.transcript) == 1
    sdk.aio.models.generate_content.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_gemini_peers_share_atomic_request_budget(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_LLM_CALLS_PER_TASK", 3)
    first, second = make_trigger("one"), make_trigger("two")
    one, _, _, owner_one, peer_one = make_coordinator(MagicMock(), StaticPolicy([first]))
    two, _, _, owner_two, peer_two = make_coordinator(MagicMock(), StaticPolicy([second]))
    tracker = TokenTracker(name="concurrent_peers", max_parallel_requests=2)
    one.token_tracker = two.token_tracker = tracker
    sdk = MagicMock()
    entered = 0
    both_entered = asyncio.Event()

    async def send(**kwargs):
        nonlocal entered
        schema = kwargs["config"].response_schema
        if schema is DeliberationChallengePayload:
            entered += 1
            if entered == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2)
            return SimpleNamespace(parsed=DeliberationChallengePayload(
                content="Peak workload was excluded from the sample.",
                challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
                related_claim_ids=[first.claim_reference],
            ), usage_metadata=None)
        assert schema is ChallengeAssessment
        return SimpleNamespace(parsed=ChallengeAssessment(
            decision="VALID", reason="The sample limitation is specific.",
        ), usage_metadata=None)

    sdk.aio.models.generate_content = AsyncMock(side_effect=send)
    ready = asyncio.Event()
    waiting = 0

    class BarrierGeminiClient(GeminiClient):
        provider_name = "gemini"

        async def generate_structured(self, prompt, response_schema, **kwargs):
            nonlocal waiting
            if response_schema is DeliberationChallengePayload:
                waiting += 1
                if waiting == 2:
                    ready.set()
                await asyncio.wait_for(ready.wait(), timeout=2)
            return await super().generate_structured(prompt, response_schema, **kwargs)

    guarded = BarrierGeminiClient(
        api_key="offline-mock-key", default_model="gemini-3.8-flash",
        token_tracker=tracker, client=sdk,
    )
    for agent in (owner_one, peer_one, owner_two, peer_two):
        agent.client = guarded
        agent.model_name = "gemini-3.8-flash"
    for coordinator in (one, two):
        assessor = coordinator.agent_factory.create_semantic_assessor.return_value
        assessor.model_name = "gemini-3.8-flash"
        assessor.client = GeminiClient(
            api_key="offline-mock-key", default_model=assessor.model_name, token_tracker=tracker, client=sdk,
        )
    async with execution_budget_scope() as budget:
        reports = await asyncio.gather(one.run(), two.run())
        remaining, _ = await budget.remaining()
    assert entered == 2
    assert sdk.aio.models.generate_content.await_count == 3
    assert remaining == 0
    assert all(report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED for report in reports)
    assert all(report.transcript and report.transcript[0].message_type == DeliberationMessageType.CLAIM_PRESENTATION for report in reports)


@pytest.mark.asyncio
async def test_planner_does_not_start_claim_discussion_with_only_one_request_left(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_LLM_CALLS_PER_TASK", 2)
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([trigger]))
    async with execution_budget_scope() as budget:
        reservation = await budget.reserve("groq", 1, 1)
        reservation.commit()
        report = await coordinator.run()
    assert report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED
    assert not report.transcript
    peer.client.generate_structured.assert_not_awaited()
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_peer_objection_is_not_published_twice():
    first, second = make_trigger("one"), make_trigger("two")
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(first))
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([first]))
    coordinator._started_at = time.perf_counter()
    report = DeliberationReport(execution_id="exec_coord")
    first_exchange = await coordinator._execute_exchange(first, report)
    second_exchange = await coordinator._execute_exchange(second, report)
    assert first_exchange.response_message_id
    assert "duplicate" in second_exchange.diagnostic.lower()
    assert sum(m.message_type == DeliberationMessageType.CHALLENGE for m in report.transcript) == 1
    assert peer.client.generate_structured.await_count == 2
    assert client.generate_structured.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("category", list(ChallengeCategory))
async def test_specific_challenge_categories_are_preserved(category):
    trigger = make_trigger()
    trigger.challenge_category = category
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, target = make_coordinator(client, StaticPolicy([trigger]))
    target.client.generate_structured.return_value = DeliberationChallengePayload(
        content="The latency measurement lacks representative workload evidence.",
        challenge_category=category, related_claim_ids=[trigger.claim_reference],
    )
    target.client.generate_structured.side_effect = None
    report = await coordinator.run()
    assert report.transcript[1].challenge_category == category
    assert report.transcript[1].specific_issue == "The latency measurement lacks representative workload evidence."
    assert report.transcript[0].origin == DeliberationMessageOrigin.SPECIALIST_OUTPUT
    assert report.transcript[1].origin == DeliberationMessageOrigin.PROVIDER_RESPONSE
    assert report.transcript[2].origin == DeliberationMessageOrigin.PROVIDER_RESPONSE


@pytest.mark.asyncio
async def test_message_bus_rejects_out_of_order_and_duplicate_responses():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    authorize = bus.authorize_deliberation
    capabilities = []

    def capture_capability(*args):
        capability = authorize(*args)
        capabilities.append(capability)
        return capability

    bus.authorize_deliberation = capture_capability
    report = await coordinator.run()
    response = bus.get_history(task_id="exec_coord")[-1]
    assert await bus.publish(response) is False
    protocol = report.transcript[-1].model_copy(update={"message_id": "msg_again", "sequence": 4})
    replay = response.model_copy(deep=True, update={"message_id": "msg_again"})
    replay.metadata["deliberation_protocol"] = protocol.model_dump(mode="json")
    with pytest.raises(ValueError, match="capability"):
        await bus.publish(replay)
    with pytest.raises(ValueError, match="already answered"):
        await bus.publish(replay, deliberation_capability=capabilities[0])
    protocol = protocol.model_copy(update={"message_id": "msg_out_of_order", "sequence": 9})
    replay = replay.model_copy(deep=True, update={"message_id": "msg_out_of_order"})
    replay.metadata["deliberation_protocol"] = protocol.model_dump(mode="json")
    with pytest.raises(ValueError, match="out of order"):
        await bus.publish(replay, deliberation_capability=capabilities[0])


@pytest.mark.asyncio
async def test_bus_rejects_challenge_before_claim_presentation():
    bus = make_bus()
    capability = bus.authorize_deliberation("exec_coord", "discussion_1", "agent_source", "agent_target")
    protocol = DeliberationMessage(
        message_id="msg_challenge", execution_id="exec_coord", deliberation_id="discussion_1",
        round_number=1, sequence=1, sender_agent_id="agent_target", recipient_agent_id="agent_source",
        message_type=DeliberationMessageType.CHALLENGE,
        related_claim_ids=["claim:exec_coord:T1:0"], content="The latency measurement lacks supporting evidence.",
        challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        specific_issue="The latency measurement lacks supporting evidence.",
    )
    message = Message(
        message_id=protocol.message_id, sender_id=protocol.sender_agent_id,
        recipient_id=protocol.recipient_agent_id, execution_id="exec_coord", task_id="exec_coord",
        message_type=MessageType.CHALLENGE, content=protocol.content,
        claim_references=protocol.related_claim_ids,
        metadata={"deliberation_exchange": True, "round_number": 1,
                  "deliberation_protocol": protocol.model_dump(mode="json")},
    )
    with pytest.raises(ValueError, match="presentation"):
        await bus.publish(message, deliberation_capability=capability)


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["envelope", "origin", "sender", "unselected_peer"])
async def test_bus_rejects_challenge_envelope_and_origin_spoofing(attack):
    bus = make_bus()
    bus.register_agent("other_agent", execution_id="exec_coord")
    capability = bus.authorize_deliberation("exec_coord", "discussion_1", "agent_source", "agent_target")
    presentation = DeliberationMessage(
        message_id="presentation", execution_id="exec_coord", deliberation_id="discussion_1",
        round_number=1, sequence=1, sender_agent_id="agent_source", recipient_agent_id="agent_target",
        message_type=DeliberationMessageType.CLAIM_PRESENTATION,
        origin=DeliberationMessageOrigin.SPECIALIST_OUTPUT,
        related_claim_ids=["claim:exec_coord:T1:0"], content="The latency target is 50ms.",
    )
    await bus.publish(Message(
        message_id=presentation.message_id, sender_id=presentation.sender_agent_id,
        recipient_id=presentation.recipient_agent_id, execution_id="exec_coord",
        message_type=MessageType.CLAIM_PRESENTATION, content=presentation.content,
        claim_references=presentation.related_claim_ids,
        metadata={"deliberation_exchange": True, "round_number": 1,
                  "deliberation_protocol": presentation.model_dump(mode="json")},
    ), deliberation_capability=capability)
    sender = "agent_source" if attack == "sender" else (
        "other_agent" if attack == "unselected_peer" else "agent_target"
    )
    recipient = "agent_target" if attack == "sender" else "agent_source"
    challenge = DeliberationMessage(
        message_id="challenge", execution_id="exec_coord", deliberation_id="discussion_1",
        round_number=1, sequence=2, sender_agent_id=sender, recipient_agent_id=recipient,
        message_type=DeliberationMessageType.CHALLENGE,
        origin=(DeliberationMessageOrigin.DETERMINISTIC_COORDINATOR if attack == "origin"
                else DeliberationMessageOrigin.PROVIDER_RESPONSE),
        related_claim_ids=presentation.related_claim_ids,
        challenge_category=ChallengeCategory.UNSUPPORTED_CLAIM,
        content="The latency measurement lacks a representative workload.",
        specific_issue="The latency measurement lacks a representative workload.",
    )
    with pytest.raises(ValueError, match="inconsistent|not authorized"):
        await bus.publish(Message(
            message_id=challenge.message_id, sender_id=sender, recipient_id=recipient,
            execution_id="exec_coord",
            message_type=MessageType.CLARIFICATION if attack == "envelope" else MessageType.CHALLENGE,
            content=challenge.content, claim_references=challenge.related_claim_ids,
            metadata={"deliberation_exchange": True, "round_number": 1,
                      "deliberation_protocol": challenge.model_dump(mode="json")},
        ), deliberation_capability=capability)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["claim", "evidence"])
async def test_invalid_challenges_stop_before_provider(invalid):
    trigger = make_trigger()
    if invalid == "claim":
        trigger.claim_reference = "claim:exec_coord:T1:99"
    elif invalid == "evidence":
        trigger.related_evidence_ids = ["not_registered"]
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    report = await coordinator.run()
    client.generate_structured.assert_not_awaited()
    assert not report.transcript
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    assert report.termination_reason == DeliberationTerminationReason.AGENT_FAILURE


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["reply", "outcome", "evidence", "proposal"])
async def test_invalid_responses_preserve_presentation_and_challenge(invalid):
    trigger = make_trigger()
    changes = {
        "reply": {"reply_to_message_id": None},
        "outcome": {"response_outcome": None},
        "evidence": {"related_evidence_ids": ["unknown"]},
        "proposal": {"response_outcome": "CORRECTED", "proposed_claim_text": None},
    }
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger).model_copy(update=changes[invalid]))
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    report = await coordinator.run()
    assert len(report.transcript) == 2
    assert report.transcript[-1].message_type == DeliberationMessageType.CHALLENGE
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    assert report.challenges_addressed == 0


def test_typed_presentation_validates_claim_identity():
    presentation = DeliberationMessage(
        message_id="msg_1", execution_id="exec_1", deliberation_id="discussion_1",
        round_number=1, sequence=1, sender_agent_id="agent_a", recipient_agent_id="agent_b",
        message_type=DeliberationMessageType.CLAIM_PRESENTATION,
        related_claim_ids=["claim_1"], content="A specific claim.",
    )
    assert presentation.related_claim_ids == ["claim_1"]
    with pytest.raises(ValueError):
        DeliberationMessage(
            message_id="msg_2", execution_id="exec_1", deliberation_id="discussion_1",
            round_number=1, sequence=1, sender_agent_id="agent_a", recipient_agent_id="agent_b",
            message_type=DeliberationMessageType.CLAIM_PRESENTATION,
            related_claim_ids=["invalid/id"], content="A specific claim.",
        )


@pytest.mark.asyncio
async def test_deliberation_reports_recorded_request_and_token_usage():
    trigger = make_trigger()
    client = MagicMock()
    coordinator, _, tracker, source, target = make_coordinator(client, StaticPolicy([trigger]))
    generate_challenge = target.client.generate_structured.side_effect

    async def tracked_challenge(**kwargs):
        async with tracker.provider_call(
            attempt_number=1, provider="groq", model="mock", model_version=None,
            temperature=0.1, timeout_seconds=1,
        ) as recorder:
            recorder.record.total_tokens = 7
            return await generate_challenge(**kwargs)

    target.client.generate_structured.side_effect = tracked_challenge
    owner_request = source.client.generate_structured.side_effect

    async def tracked_owner(**kwargs):
        if kwargs["response_schema"] is ChallengeAssessment:
            async with tracker.provider_call(
                attempt_number=1, provider="groq", model="mock", model_version=None,
                temperature=0.0, timeout_seconds=1,
            ) as recorder:
                recorder.record.total_tokens = 5
                recorder.record.token_usage_source = "provider_reported"
                return await owner_request(**kwargs)
        return await owner_request(**kwargs)

    source.client.generate_structured.side_effect = tracked_owner

    async def respond(**kwargs):
        async with tracker.provider_call(
            attempt_number=1, provider="groq", model="mock", model_version=None,
            temperature=0.2, timeout_seconds=1,
        ) as recorder:
            recorder.record.total_tokens = 13
            recorder.record.token_usage_source = "provider_reported"
            return make_response(trigger)

    client.generate_structured = AsyncMock(side_effect=respond)
    report = await coordinator.run()
    assert report.deliberation_requests == 3
    assert report.deliberation_tokens == 25
    assert not report.token_usage_incomplete
    assert report.messages_by_type["CHALLENGE"] == 1
    assert report.challenges_addressed == 1
    assert report.resolved_disagreements == 0


@pytest.mark.asyncio
async def test_exchange_limit_applies_to_every_related_claim():
    first = make_trigger("exchange_1")
    first.related_claim_references = ["claim:exec_coord:T1:1"]
    second = make_trigger("exchange_2", claim_reference="claim:exec_coord:T1:1")
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(first))
    coordinator, _, _, _, _ = make_coordinator(
        client, StaticPolicy([first, second]), max_exchanges_per_claim=1,
    )
    report = await coordinator.run()
    assert client.generate_structured.await_count == 1
    assert report.termination_reason == DeliberationTerminationReason.MAX_EXCHANGES_REACHED


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["lite", "balanced"])
async def test_disabled_mode_cannot_activate_deliberation(mode):
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, _ = make_coordinator(
        client, StaticPolicy([make_trigger()]), contract=get_execution_mode_profile(mode).contract,
    )
    report = await coordinator.run()
    assert not report.triggered
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_shared_budget_stops_before_provider_call(monkeypatch):
    monkeypatch.setattr("config.settings.MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr("config.settings.MAX_LLM_CALLS_PER_TASK", 1)
    contract = get_execution_mode_profile("full").contract
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, _ = make_coordinator(
        client, StaticPolicy([make_trigger()]), contract=contract,
    )
    async with execution_budget_scope(contract.resources) as budget:
        reservation = await budget.reserve("groq", 1, 1)
        reservation.commit()
        report = await coordinator.run()
    assert report.triggered
    assert report.termination_reason == DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_specialist_stops_deliberation_without_provider_call():
    client = MagicMock()
    client.generate_structured = AsyncMock()
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([make_trigger()]))
    coordinator.task_results[0].status = TaskStatus.FAILED
    coordinator.task_results[0].error = "specialist failed"

    report = await coordinator.run()

    assert report.termination_reason == DeliberationTerminationReason.AGENT_FAILURE
    assert report.exchanges == []
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_challenge_targets_only_intended_agent_without_rerunning_execute():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, bus, _, source, target = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    assert client.generate_structured.await_count == 1
    call = client.generate_structured.await_args.kwargs
    assert call["model"] == "source-model"
    assert call["temperature"] == 0.2
    prompt = call["prompt"]
    assert prompt.count("CONFLICTING_CLAIMS") == 1
    assert prompt.count("Database read latency target is 50ms.") == 1
    assert "Request: The latency measurement lacks a representative workload and supporting evidence." in prompt
    assert trigger.reason not in prompt
    source.execute.assert_not_called()
    target.execute.assert_not_called()
    assert len(report.exchanges) == 1
    assert report.exchanges[0].response_type == DeliberationResponseType.CLARIFICATION
    messages = bus.get_history(task_id="exec_coord")
    assert len(messages) == 3
    assert messages[0].sender_id == "agent_source"
    assert messages[1].sender_id == "agent_target"
    assert messages[2].reply_to_message_id == messages[1].message_id


@pytest.mark.asyncio
async def test_coalesced_claim_references_reach_request_prompt_and_exchange_report():
    trigger = make_trigger()
    trigger.related_claim_references = ["claim:exec_coord:T1:1"]
    trigger.source_references = ["ev_source_1", "local://guide.pdf"]
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    request = bus.get_history(task_id="exec_coord")[1]
    assert request.claim_references == [trigger.claim_reference, "claim:exec_coord:T1:1"]
    assert request.evidence_references == []
    assert report.transcript[1].unverified_evidence_references == trigger.source_references
    assert "Related exact claim references: claim:exec_coord:T1:1" in client.generate_structured.await_args.kwargs["prompt"]
    assert "ev_source_1" in client.generate_structured.await_args.kwargs["prompt"]
    assert "local://guide.pdf" in client.generate_structured.await_args.kwargs["prompt"]
    assert report.exchanges[0].related_claim_references == ["claim:exec_coord:T1:1"]
    assert report.exchanges[0].source_references == trigger.source_references
    assert report.coalesced_duplicate_trigger_count == 1


@pytest.mark.asyncio
async def test_prompt_includes_source_and_target_evidence_references():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    coordinator.task_results[0].evidence_items = [{"reference": "source-ref"}]
    coordinator.task_results[1].evidence_items = [{"reference": "target-ref"}]

    await coordinator.run()

    prompt = client.generate_structured.await_args.kwargs["prompt"]
    assert "source-ref" in prompt
    assert "target-ref" in prompt


@pytest.mark.asyncio
async def test_prompt_states_expected_sender_and_recipient_ids():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    await coordinator.run()

    prompt = client.generate_structured.await_args.kwargs["prompt"]
    assert f"use as sender_agent_id): {trigger.source_agent_id}" in prompt
    assert f"use as recipient_agent_id): {trigger.target_agent_id}" in prompt


@pytest.mark.asyncio
async def test_invalid_response_identity_is_rejected():
    trigger = make_trigger()
    client = MagicMock()
    invalid = make_response(trigger).model_copy(update={"sender_agent_id": "spoofed"})
    client.generate_structured = AsyncMock(return_value=invalid)
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    assert report.exchanges[0].response_message_id is None
    assert "sender identity" in report.exchanges[0].diagnostic.lower()
    assert len(bus.get_history(task_id="exec_coord")) == 2
    assert report.termination_reason == DeliberationTerminationReason.AGENT_FAILURE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "echoed, accepted",
    [("none", True), (" CLAIM:EXEC_COORD:T1:0 ", True), ("claim:exec_coord:T9:9", False)],
)
async def test_response_claim_reference_tolerates_echo_drift_but_not_other_claims(echoed, accepted):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(
        return_value=make_response(trigger).model_copy(update={"claim_reference": echoed})
    )
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    if accepted:
        assert report.exchanges[0].response_message_id is not None
        reply = bus.get_history(task_id="exec_coord")[-1]
        assert reply.claim_references == [trigger.claim_reference]
    else:
        assert report.exchanges[0].response_message_id is None
        assert "claim reference" in report.exchanges[0].diagnostic.lower()


@pytest.mark.asyncio
async def test_cross_execution_reply_is_rejected_by_message_bus():
    trigger = make_trigger()
    client = MagicMock()
    invalid = make_response(trigger).model_copy(update={"execution_id": "other_execution"})
    client.generate_structured = AsyncMock(return_value=invalid)
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    assert report.exchanges[0].response_message_id is None
    assert "execution identity" in report.exchanges[0].diagnostic.lower()


@pytest.mark.asyncio
async def test_duplicate_exchange_is_suppressed():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    capability = bus.authorize_deliberation("exec_coord", "discussion_existing", "agent_source", "agent_target")
    protocol = DeliberationMessage(
        message_id="msg_existing", execution_id="exec_coord", deliberation_id="discussion_existing",
        round_number=1, sequence=1, sender_agent_id="agent_source", recipient_agent_id="agent_target",
        message_type=DeliberationMessageType.CLAIM_PRESENTATION,
        origin=DeliberationMessageOrigin.SPECIALIST_OUTPUT,
        related_claim_ids=[trigger.claim_reference], content="The latency measurement lacks supporting evidence.",
    )
    existing = await bus.publish(
        __import__("communication.message", fromlist=["Message"]).Message(
            message_id=protocol.message_id,
            sender_id="agent_source",
            recipient_id="agent_target",
            execution_id="exec_coord",
            task_id="exec_coord",
            message_type=__import__("models.schemas", fromlist=["MessageType"]).MessageType.CLAIM_PRESENTATION,
            content=protocol.content,
            claim_references=protocol.related_claim_ids,
            correlation_id=trigger.correlation_id,
            metadata={"deliberation_exchange": True, "exchange_id": trigger.exchange_id,
                      "round_number": 1, "deliberation_protocol": protocol.model_dump(mode="json")},
        ), deliberation_capability=capability
    )
    assert existing is True

    report = await coordinator.run()

    assert report.exchanges[0].response_message_id is None
    assert "duplicate" in report.exchanges[0].diagnostic.lower()
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_max_exchanges_per_claim_is_enforced():
    first = make_trigger("exchange_1")
    second = make_trigger("exchange_2")
    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=[make_response(first), make_response(second)])
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([first, second]), max_exchanges_per_claim=1)

    report = await coordinator.run()

    assert len(report.exchanges) == 1
    assert client.generate_structured.await_count == 1
    assert len(report.plan.discussions) == 1
    assert set(report.plan.discussions[0].trigger_ids) == {first.trigger_id, second.trigger_id}


@pytest.mark.asyncio
async def test_grouped_objectives_reach_peer_without_claiming_all_resolved():
    first, second = make_trigger("one"), make_trigger("two")
    first.reason = "Investigate the workload representativeness."
    second.reason = "Investigate the measurement method."
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(
        first, response_outcome="CONCEDED", content="The objection is conceded.",
    ))
    coordinator, _, _, _, peer = make_coordinator(client, StaticPolicy([first, second]))

    report = await coordinator.run()

    prompt = peer.client.generate_structured.await_args.kwargs["prompt"]
    assert first.reason in prompt and second.reason in prompt
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.PARTIALLY_RESOLVED
    assert "grouped objectives" in report.discussion_outcomes[0].outstanding_objections[0]


@pytest.mark.asyncio
async def test_message_limit_stops_response_publication():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(trigger))
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]), max_messages=1)

    report = await coordinator.run()

    assert not report.exchanges
    assert report.termination_reason == DeliberationTerminationReason.MESSAGE_BUDGET_EXHAUSTED
    client.generate_structured.assert_not_awaited()


@pytest.mark.asyncio
async def test_maximum_round_termination_is_recorded():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(
        return_value=make_response(trigger, unresolved_questions=["A follow-up remains."])
    )
    coordinator, _, _, _, _ = make_coordinator(
        client,
        StaticPolicy([trigger]),
        max_rounds=1,
    )

    report = await coordinator.run()

    assert report.termination_reason == DeliberationTerminationReason.MAX_ROUNDS_REACHED
    assert report.rounds[0].round_number == 1


@pytest.mark.asyncio
async def test_per_agent_message_limit_skips_additional_exchange():
    first = make_trigger("exchange_1")
    second = make_trigger("exchange_2", claim_reference="claim:exec_coord:T1:1")
    client = MagicMock()
    client.generate_structured = AsyncMock(return_value=make_response(first))
    coordinator, _, _, _, _ = make_coordinator(
        client,
        StaticPolicy([first, second]),
        max_messages_per_agent=1,
    )

    report = await coordinator.run()

    assert len(report.exchanges) == 1
    assert client.generate_structured.await_count == 0


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (LLMBudgetExceededError("private call budget detail"), DeliberationTerminationReason.CALL_BUDGET_EXHAUSTED),
        (LLMRateLimitError("private provider detail", status_code=429), DeliberationTerminationReason.PROVIDER_FAILURE),
    ],
)
@pytest.mark.asyncio
async def test_external_budget_and_provider_termination_reasons_are_distinct(error, reason):
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=error)
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    assert report.termination_reason == reason
    serialized = str(report.model_dump(mode="json"))
    assert "private call budget detail" not in serialized
    assert "private provider detail" not in serialized


@pytest.mark.asyncio
async def test_timeout_preserves_completed_exchanges():
    first = make_trigger("exchange_1")
    second = make_trigger("exchange_2", claim_reference="claim:exec_coord:T1:1")
    client = MagicMock()
    calls = 0

    async def generate(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            await asyncio.sleep(0.05)
        return make_response(first if calls == 1 else second)

    client.generate_structured = AsyncMock(side_effect=generate)
    coordinator, _, _, _, _ = make_coordinator(
        client,
        StaticPolicy([first, second]),
        timeout_seconds=0.01,
    )

    report = await coordinator.run()

    assert len(report.exchanges) >= 1
    assert report.termination_reason == DeliberationTerminationReason.TIMEOUT
    assert len(report.transcript) == 5
    assert report.discussion_outcomes[1].status == DiscussionOutcomeStatus.INTERRUPTED
    assert report.discussion_outcomes[0].response_ids


@pytest.mark.asyncio
async def test_exhausted_provider_retry_timeout_has_explicit_timeout_reason():
    trigger = make_trigger()
    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=LLMTimeoutError("provider timeout detail"))
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))

    report = await coordinator.run()

    assert report.termination_reason == DeliberationTerminationReason.TIMEOUT
    assert "provider timeout detail" not in " ".join(report.diagnostics)


@pytest.mark.asyncio
async def test_agent_failure_preserves_previous_exchange():
    first = make_trigger("exchange_1")
    second = make_trigger("exchange_2", claim_reference="claim:exec_coord:T1:1")
    client = MagicMock()
    client.generate_structured = AsyncMock(side_effect=[make_response(first), RuntimeError("target failed")])
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([first, second]))

    report = await coordinator.run()

    assert len(report.exchanges) == 2
    assert report.exchanges[0].response_message_id is not None
    assert "failed" in report.exchanges[1].diagnostic.lower()
    assert report.termination_reason == DeliberationTerminationReason.AGENT_FAILURE


@pytest.mark.asyncio
async def test_cancellation_returns_cancelled_report():
    trigger = make_trigger()
    client = MagicMock()
    started = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await asyncio.Event().wait()

    client.generate_structured = AsyncMock(side_effect=generate)
    coordinator, _, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    task = asyncio.create_task(coordinator.run())
    await started.wait()
    task.cancel()

    report = await task

    assert report.termination_reason == DeliberationTerminationReason.TASK_CANCELLED
    assert report.exchange_count == 1
    assert report.completed_exchange_count == 0
    assert report.rounds[0].completed is False
    assert len(report.transcript) == 2
    assert report.discussion_outcomes[0].status == DiscussionOutcomeStatus.INTERRUPTED
    assert "PRIVATE" not in str(report.model_dump(mode="json"))


@pytest.mark.asyncio
async def test_coordinator_deadline_marks_provider_attempt_timed_out():
    coordinator, tracker, started = make_hanging_tracked_coordinator(timeout_seconds=0.05)

    report = await coordinator.run()

    assert started.is_set()
    assert report.termination_reason == DeliberationTerminationReason.TIMEOUT
    assert len(report.exchanges[0].provider_attempts) == 1
    assert report.exchanges[0].provider_attempts[0].status == ProviderCallStatus.TIMED_OUT
    assert tracker.get_provider_call_records("exec_coord")[0].status == ProviderCallStatus.TIMED_OUT


@pytest.mark.asyncio
async def test_user_cancellation_keeps_provider_attempt_cancelled():
    coordinator, tracker, started = make_hanging_tracked_coordinator(timeout_seconds=5.0)
    task = asyncio.create_task(coordinator.run())
    await started.wait()
    task.cancel()

    report = await task

    assert report.termination_reason == DeliberationTerminationReason.TASK_CANCELLED
    assert report.exchanges[0].provider_attempts[0].status == ProviderCallStatus.CANCELLED
    assert tracker.get_provider_call_records("exec_coord")[0].status == ProviderCallStatus.CANCELLED


@pytest.mark.asyncio
async def test_disagreement_is_preserved_and_agreement_does_not_change_claims():
    disagreement = make_trigger("exchange_disagreement")
    agreement = make_trigger("exchange_agreement", claim_reference="claim:exec_coord:T1:1")
    client = MagicMock()
    response_count = 0

    async def respond(**kwargs):
        nonlocal response_count
        response_count += 1
        if response_count == 1:
            return make_response(
                disagreement,
                DeliberationResponseType.DISAGREEMENT,
                disagreement=True,
                unresolved_questions=["External test remains necessary."],
            )
        if response_count == 2:
            return make_response(agreement, DeliberationResponseType.AGREEMENT)
        prompt_fields = dict(
            line.split(": ", 1) for line in kwargs["prompt"].splitlines() if ": " in line
        )
        return DeliberationResponsePayload(
            execution_id=prompt_fields["Execution ID"],
            exchange_id=prompt_fields["Exchange ID"],
            correlation_id=prompt_fields["Correlation ID"],
            sender_agent_id="agent_source",
            recipient_agent_id="agent_target",
            response_type=DeliberationResponseType.CLARIFICATION,
            content="No further evidence is available.",
            claim_reference=prompt_fields["Claim reference"],
            reply_to_message_id=prompt_fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    client.generate_structured = AsyncMock(side_effect=respond)
    coordinator, bus, _, _, _ = make_coordinator(
        client,
        StaticPolicy([disagreement, agreement]),
    )

    report = await coordinator.run()

    assert report.unresolved_disagreements
    assert report.termination_reason == DeliberationTerminationReason.UNRESOLVED_DISAGREEMENT, report.exchanges[-1].diagnostic
    assert len(report.rounds) == 1
    assert client.generate_structured.await_count == 2
    assert report.suppressed_triggers
    assert report.triggers[0].originating_response_message_id is None
    assert all("evidence" not in str(message.message_type).lower() for message in bus.get_history(task_id="exec_coord") if message.sender_id == "agent_target" and message.metadata.get("exchange_id") == "exchange_agreement")


@pytest.mark.asyncio
async def test_invalid_reply_to_is_rejected_and_agent_evidence_stays_unverified():
    trigger = make_trigger()
    client = MagicMock()
    invalid = make_response(
        trigger,
        DeliberationResponseType.EVIDENCE_RESPONSE,
        evidence_references=["agent_asserted_ref"],
        reply_to_message_id="forged_message_id",
    )
    client.generate_structured = AsyncMock(return_value=invalid)
    coordinator, bus, _, _, _ = make_coordinator(client, StaticPolicy([trigger]))
    original_claims = list(coordinator.task_results[0].claims)

    report = await coordinator.run()

    assert report.exchanges[0].response_message_id is None
    assert "reply target" in report.exchanges[0].diagnostic.lower()
    assert coordinator.task_results[0].claims == original_claims
    assert all(
        "agent_asserted_ref" not in message.evidence_references
        for message in bus.get_history(task_id="exec_coord")
    )


def make_incremental_coordinator(client, response, **kwargs):
    coordinator, bus, tracker, source, target = make_coordinator(
        client,
        DeliberationPolicy(),
        **kwargs,
    )
    coordinator.task_results[0].unresolved_questions = [
        "Which database read latency target should reliability validate?"
    ]
    coordinator.task_results[1].output = "Database read latency target validation context."

    async def respond(**call_kwargs):
        prompt = call_kwargs["prompt"]
        if call_kwargs["response_schema"] == DeliberationChallengePayload:
            return await target.client.generate_structured.side_effect(**call_kwargs)
        fields = dict(line.split(": ", 1) for line in prompt.splitlines() if ": " in line)
        if callable(response):
            value = response(fields, call_kwargs)
            if asyncio.iscoroutine(value):
                return await value
            return value
        return response.model_copy(update={
            "execution_id": fields["Execution ID"],
            "exchange_id": fields["Exchange ID"],
            "correlation_id": fields["Correlation ID"],
            "sender_agent_id": fields.get("Target specialist context", "agent_target"),
            "reply_to_message_id": fields["Reply to message ID"],
        })

    client.generate_structured = AsyncMock(side_effect=respond)
    return coordinator, bus, tracker, source, target


@pytest.mark.asyncio
async def test_response_introduced_contradiction_targets_original_claim_owner():
    client = MagicMock()
    response_count = 0

    async def response(fields, kwargs):
        nonlocal response_count
        response_count += 1
        target_agent = "agent_target" if kwargs["model"] == "target-model" else "agent_source"
        recipient = "agent_source" if target_agent == "agent_target" else "agent_target"
        if response_count == 1:
            return DeliberationResponsePayload(
                execution_id=fields["Execution ID"],
                exchange_id=fields["Exchange ID"],
                correlation_id=fields["Correlation ID"],
                sender_agent_id=target_agent,
                recipient_agent_id=recipient,
                response_type=DeliberationResponseType.CLARIFICATION,
                content="The measured target differs.",
                new_claims=["Database read latency target is 500ms."],
                useful_new_information=True,
                reply_to_message_id=fields["Reply to message ID"],
                response_outcome="UNRESOLVED",
            )
        return DeliberationResponsePayload(
            execution_id=fields["Execution ID"],
            exchange_id=fields["Exchange ID"],
            correlation_id=fields["Correlation ID"],
            sender_agent_id=target_agent,
            recipient_agent_id=recipient,
            response_type=DeliberationResponseType.DISAGREEMENT,
            content="The two latency targets remain inconsistent.",
            disagreement=True,
            reply_to_message_id=fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    coordinator, bus, _, _, _ = make_incremental_coordinator(client, response, max_rounds=2)
    coordinator.task_results.append(
        TaskResult(
            task_id="exec_coord",
            subtask_id="T3",
            agent_id="agent_unrelated",
            role="Quantum Researcher",
            status=TaskStatus.COMPLETED,
            output="Quantum processors require cryogenic environments.",
            claims=["Quantum processors require cryogenic environments."],
        )
    )
    policy_calls = []
    policy = coordinator.policy
    evaluate_triggers = policy.evaluate_triggers

    def observe_policy_inputs(execution_id, plan, task_results, **kwargs):
        policy_calls.append([item.agent_id for item in task_results])
        return evaluate_triggers(execution_id, plan, task_results, **kwargs)

    policy.evaluate_triggers = observe_policy_inputs

    report = await coordinator.run()

    incremental = [
        trigger for trigger in report.triggers
        if trigger.originating_response_message_id
    ]
    assert incremental
    assert incremental[0].trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS
    assert incremental[0].target_agent_id == "agent_source"
    assert incremental[0].target_selection_rationale
    assert incremental[0].originating_response_message_id == report.exchanges[0].response_message_id
    assert incremental[0].reply_to_message_id == report.exchanges[0].response_message_id
    assert report.exchanges[0].introduced_claim_references
    assert report.exchanges[0].introduced_claim_references[0].startswith("claim:exec_coord:")
    assert any(
        suppression.originating_response_message_id == report.exchanges[0].response_message_id
        for suppression in report.suppressed_triggers
    )
    assert report.claims_considered == 3
    assert report.trigger_count == len(report.triggers)
    assert report.exchange_count == len(report.exchanges)
    assert report.completed_exchange_count == len(report.exchanges)
    assert report.challenge_count == sum(
        trigger.trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS
        for trigger in report.triggers
    )
    assert report.completed_round_count == len(report.rounds)
    assert len(policy_calls) >= 2
    assert "agent_unrelated" not in policy_calls[1]
    assert bus.get_history(task_id="exec_coord")[-1].sender_id == report.exchanges[-1].target_agent_id


@pytest.mark.asyncio
async def test_response_evidence_reference_is_preserved_but_not_verified():
    client = MagicMock()

    def response(fields, kwargs):
        return DeliberationResponsePayload(
            execution_id=fields["Execution ID"],
            exchange_id=fields["Exchange ID"],
            correlation_id=fields["Correlation ID"],
            sender_agent_id=fields["Your agent ID (use as sender_agent_id)"],
            recipient_agent_id=fields["Requesting agent ID (use as recipient_agent_id)"],
            response_type=DeliberationResponseType.EVIDENCE_RESPONSE,
            content="A reference is available for independent review.",
            evidence_references=["external-report-ref"],
            useful_new_information=True,
            reply_to_message_id=fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    coordinator, _, _, _, _ = make_incremental_coordinator(client, response)
    report = await coordinator.run()

    assert report.exchanges[0].evidence_references == ["external-report-ref"]
    assert report.exchanges[0].evidence_references_verified is False
    assert any("remain unverified" in diagnostic for diagnostic in report.diagnostics)
    assert len(report.exchanges) == 1


@pytest.mark.asyncio
async def test_unrelated_response_claim_does_not_trigger_followup():
    client = MagicMock()

    def response(fields, kwargs):
        return DeliberationResponsePayload(
            execution_id=fields["Execution ID"],
            exchange_id=fields["Exchange ID"],
            correlation_id=fields["Correlation ID"],
            sender_agent_id=fields["Your agent ID (use as sender_agent_id)"],
            recipient_agent_id=fields["Requesting agent ID (use as recipient_agent_id)"],
            response_type=DeliberationResponseType.CLARIFICATION,
            content="Unrelated note.",
            new_claims=["Quantum processors require cryogenic environments."],
            useful_new_information=True,
            reply_to_message_id=fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    coordinator, _, _, _, _ = make_incremental_coordinator(client, response)
    report = await coordinator.run()

    assert len(report.exchanges) == 1
    assert not [trigger for trigger in report.triggers if trigger.originating_response_message_id]


@pytest.mark.asyncio
async def test_evidence_reference_resolves_information_request_without_repeated_exchange():
    client = MagicMock()

    def response(fields, kwargs):
        return DeliberationResponsePayload(
            execution_id=fields["Execution ID"],
            exchange_id=fields["Exchange ID"],
            correlation_id=fields["Correlation ID"],
            sender_agent_id=fields["Your agent ID (use as sender_agent_id)"],
            recipient_agent_id=fields["Requesting agent ID (use as recipient_agent_id)"],
            response_type=DeliberationResponseType.EVIDENCE_RESPONSE,
            content="This reference may be relevant; it remains unverified.",
            evidence_references=["benchmark-report-id"],
            useful_new_information=True,
            reply_to_message_id=fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    coordinator, _, _, _, _ = make_incremental_coordinator(client, response)
    coordinator.task_results[0].unresolved_questions = []
    coordinator.task_results[0].claims = ["We measured database read latency of 50ms."]
    coordinator.task_results[0].output = "Database read latency measurement evidence review."
    coordinator.task_results[1].output = "Database read latency measurement evidence context."
    report = await coordinator.run()

    assert len(report.exchanges) == 1
    assert report.triggers[0].trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM
    assert report.exchanges[0].evidence_references_verified is False
    assert any(
        suppression.reason.startswith("Duplicate trigger")
        for suppression in report.suppressed_triggers
    )


@pytest.mark.asyncio
async def test_incremental_policy_suppresses_previously_processed_trigger_and_bounds_cycle():
    client = MagicMock()
    response_count = 0

    async def respond(fields, kwargs):
        nonlocal response_count
        response_count += 1
        sender = "agent_target" if kwargs["model"] == "target-model" else "agent_source"
        recipient = "agent_source" if sender == "agent_target" else "agent_target"
        return DeliberationResponsePayload(
            execution_id=fields["Execution ID"],
            exchange_id=fields["Exchange ID"],
            correlation_id=fields["Correlation ID"],
            sender_agent_id=sender,
            recipient_agent_id=recipient,
            response_type=DeliberationResponseType.CLARIFICATION,
            content="Question remains open.",
            clarifications=["Database read latency target remains disputed."],
            unresolved_questions=["Which database read latency target should be used?"],
            useful_new_information=True,
            reply_to_message_id=fields["Reply to message ID"],
            response_outcome="UNRESOLVED",
        )

    client.generate_structured = AsyncMock(side_effect=respond)
    coordinator, _, _, _, _ = make_incremental_coordinator(
        client,
        respond,
        max_rounds=2,
    )

    report = await coordinator.run()

    assert len(report.rounds) <= 2
    assert client.generate_structured.await_count <= 2
    assert report.termination_reason in {
        DeliberationTerminationReason.MAX_ROUNDS_REACHED,
        DeliberationTerminationReason.UNRESOLVED_QUESTIONS,
        DeliberationTerminationReason.RESOLVED,
    }
    assert report.suppressed_triggers
