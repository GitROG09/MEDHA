import pytest

from communication.deliberation_policy import DeliberationPolicy, temporary_claim_reference
from config import settings
from models.deliberation_models import (
    DeliberationResponsePayload,
    DeliberationResponseType,
    DeliberationTerminationReason,
    DeliberationTriggerType,
)
from models.execution_policy import get_execution_mode_profile
from models.schemas import ClaimKind, TaskStatus, VerificationDecision
from models.task_models import SubTask, TaskPlan, TaskResult
from models.verification_models import Claim, Evidence, ReviewFeedback


def make_plan(*subtasks: SubTask) -> TaskPlan:
    return TaskPlan(task="deliberation test", subtasks=list(subtasks))


def result(
    subtask_id: str,
    agent_id: str,
    role: str,
    *,
    output: str = "",
    claims=None,
    assumptions=None,
    questions=None,
    evidence_items=None,
) -> TaskResult:
    return TaskResult(
        task_id="exec_test",
        subtask_id=subtask_id,
        agent_id=agent_id,
        role=role,
        status=TaskStatus.COMPLETED,
        output=output,
        claims=claims or [],
        assumptions=assumptions or [],
        unresolved_questions=questions or [],
        evidence_items=evidence_items or [],
    )


def test_models_serialize_and_response_has_no_verification_status():
    payload = DeliberationResponsePayload(
        execution_id="exec_test",
        exchange_id="exchange_test",
        correlation_id="corr_test",
        sender_agent_id="agent_b",
        recipient_agent_id="agent_a",
        response_type=DeliberationResponseType.EVIDENCE_RESPONSE,
        content="The requested reference is available.",
        claim_reference="claim:exec_test:T1:0",
        evidence_references=["evidence_1"],
        unresolved_questions=["External validation remains open."],
    )

    dumped = payload.model_dump(mode="json")

    assert dumped["response_type"] == "EVIDENCE_RESPONSE"
    assert dumped["claim_reference"] == "claim:exec_test:T1:0"
    assert dumped["evidence_references"] == ["evidence_1"]
    assert "status" not in dumped
    assert DeliberationTerminationReason.MAX_ROUNDS_REACHED.value == "MAX_ROUNDS_REACHED"


def test_related_contradictory_claims_trigger_one_challenge():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency analysis",
            claims=["Database read latency target is 50ms."],
        ),
        result(
            "T2", "agent_b", "Reliability Engineer",
            output="database read latency analysis",
            claims=["Database read latency target is 200ms."],
        ),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    assert report.triggered is True
    assert len(report.triggers) == 1
    assert report.triggers[0].trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS
    assert report.triggers[0].claim_reference == temporary_claim_reference("exec_test", "T1", 0)
    assert report.triggers[0].target_agent_id == "agent_b"


def test_unrelated_findings_do_not_trigger():
    plan = make_plan(
        SubTask(id="T1", role="Privacy Specialist", objective="Review data retention"),
        SubTask(id="T2", role="Network Specialist", objective="Review packet routing"),
    )
    results = [
        result("T1", "agent_a", "Privacy Specialist", claims=["Student retention policy uses deletion windows."]),
        result("T2", "agent_b", "Network Specialist", claims=["Packet routing uses redundant links."]),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    assert report.triggers == []
    assert report.termination_reason == DeliberationTerminationReason.NO_RELEVANT_TRIGGER


def test_unsupported_empirical_claim_triggers_evidence_request():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency evidence review",
            claims=["We measured database read latency of 50ms."],
        ),
        result(
            "T2", "agent_b", "Reliability Engineer",
            output="database read latency evidence review",
        ),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    assert any(
        trigger.trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM
        for trigger in report.triggers
    )


def test_exact_duplicate_empirical_claim_triggers_coalesce_and_preserve_references():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency evidence review",
            claims=[
                "We measured database read latency at 50ms.",
                "  WE measured database read latency at 50ms.  ",
            ],
        ),
        result("T2", "agent_b", "Reliability Engineer", output="database read latency evidence review"),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)
    empirical = [
        trigger for trigger in report.triggers
        if trigger.trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM
    ]

    assert len(empirical) == 1
    assert empirical[0].claim_reference == temporary_claim_reference("exec_test", "T1", 0)
    assert empirical[0].related_claim_references == [
        temporary_claim_reference("exec_test", "T1", 1)
    ]


def test_different_numeric_claims_and_source_agents_are_not_coalesced():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
        SubTask(id="T3", role="Platform Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency evidence review",
            claims=[
                "We measured database read latency at 50ms.",
                "We measured database read latency at 200ms.",
            ],
        ),
        result(
            "T2", "agent_b", "Reliability Engineer",
            output="database read latency evidence review",
            claims=["We measured database read latency at 50ms."],
        ),
        result("T3", "agent_c", "Platform Engineer", output="database read latency evidence review"),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)
    empirical = [
        trigger for trigger in report.triggers
        if trigger.trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM
    ]

    assert len(empirical) == 3
    assert all(not trigger.related_claim_references for trigger in empirical)


def test_repeated_conflicting_claims_remain_separate_challenges():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency analysis",
            claims=[
                "Database read latency target is 50ms.",
                "Database read latency target is 50ms.",
            ],
        ),
        result(
            "T2", "agent_b", "Reliability Engineer",
            output="database read latency analysis",
            claims=["Database read latency target is 200ms."],
        ),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)
    conflicting = [
        trigger for trigger in report.triggers
        if trigger.trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS
    ]

    assert len(conflicting) == 2
    assert [trigger.claim_reference for trigger in conflicting] == [
        temporary_claim_reference("exec_test", "T1", 0),
        temporary_claim_reference("exec_test", "T1", 1),
    ]
    assert all(
        trigger.related_claim_references == [temporary_claim_reference("exec_test", "T2", 0)]
        for trigger in conflicting
    )


def test_material_assumption_triggers_clarification():
    plan = make_plan(
        SubTask(id="T1", role="Architecture Specialist", objective="Design database network latency controls"),
        SubTask(id="T2", role="Reliability Specialist", objective="Validate database network latency controls"),
    )
    results = [
        result(
            "T1", "agent_a", "Architecture Specialist",
            output="database network latency design",
            assumptions=["Database network latency is stable."],
        ),
        result("T2", "agent_b", "Reliability Specialist", output="database network latency validation"),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    assert any(
        trigger.trigger_type == DeliberationTriggerType.UNSUPPORTED_ASSUMPTION
        for trigger in report.triggers
    )


def test_relevant_unresolved_question_targets_related_specialist():
    plan = make_plan(
        SubTask(id="T1", role="Architecture Specialist", objective="Design database replication"),
        SubTask(id="T2", role="Reliability Specialist", objective="Validate database replication"),
    )
    results = [
        result(
            "T1", "agent_a", "Architecture Specialist",
            output="database replication design",
            questions=["How does database replication behave during failover?"],
        ),
        result("T2", "agent_b", "Reliability Specialist", output="database replication failover validation"),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    trigger = next(
        item for item in report.triggers
        if item.trigger_type == DeliberationTriggerType.CRITICAL_UNRESOLVED_QUESTION
    )
    assert trigger.source_agent_id == "agent_a"
    assert trigger.target_agent_id == "agent_b"


def test_dependency_gap_targets_only_dependency_owner():
    plan = make_plan(
        SubTask(id="T1", role="Architecture Specialist", objective="Provide architecture"),
        SubTask(id="T2", role="Security Specialist", objective="Use architecture", dependencies=["T1"]),
        SubTask(id="T3", role="Privacy Specialist", objective="Independent privacy review"),
    )
    results = [
        result("T1", "agent_a", "Architecture Specialist"),
        result("T2", "agent_b", "Security Specialist", output="security review"),
        result("T3", "agent_c", "Privacy Specialist", output="privacy review"),
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results)

    gaps = [
        trigger for trigger in report.triggers
        if trigger.trigger_type == DeliberationTriggerType.DEPENDENCY_INFORMATION_GAP
    ]
    assert len(gaps) == 1
    assert gaps[0].source_agent_id == "agent_b"
    assert gaps[0].target_agent_id == "agent_a"


def test_duplicate_triggers_and_limits_are_suppressed():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Analyze database read latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Analyze database read latency"),
    )
    results = [
        result(
            "T1", "agent_a", "Performance Architect",
            output="database read latency analysis",
            claims=["Database read latency target is 50ms."],
        ),
        result(
            "T2", "agent_b", "Reliability Engineer",
            output="database read latency analysis",
            claims=["Database read latency target is 200ms."],
        ),
    ]
    policy = DeliberationPolicy(max_messages_per_execution=1)
    first = policy.evaluate("exec_test", plan, results)
    second = policy.evaluate(
        "exec_test",
        plan,
        results,
        existing_triggers=first.triggers,
        current_message_count=1,
    )

    assert len(first.triggers) == 1
    assert second.triggers == []

    claim_ref = first.triggers[0].claim_reference
    exhausted = policy.evaluate(
        "exec_test",
        plan,
        results,
        exchanges_by_claim={claim_ref: 2},
    )
    assert exhausted.triggers == []


def test_claim_objects_use_existing_claim_kind_and_ledger_reference():
    plan = make_plan(
        SubTask(id="T1", role="Performance Architect", objective="Review database latency"),
        SubTask(id="T2", role="Reliability Engineer", objective="Review database latency"),
    )
    results = [
        result("T1", "agent_a", "Performance Architect", output="database latency"),
        result("T2", "agent_b", "Reliability Engineer", output="database latency"),
    ]
    claims = [
        Claim(
            claim_id="ledger_claim_1",
            claim_text="We measured database latency of 50ms.",
            originating_agent="agent_a",
            originating_role="Performance Architect",
            subtask_id="T1",
            claim_kind=ClaimKind.EMPIRICAL_RESULT,
        )
    ]

    report = DeliberationPolicy().evaluate("exec_test", plan, results, claims=claims)

    trigger = next(
        item for item in report.triggers
        if item.trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM
    )
    assert trigger.claim_reference == "ledger_claim_1"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Database latency is 50ms during reads.", "Database latency is 200ms during writes."),
        ("Database latency is 50ms.", "Database latency is 200 seconds."),
        ("Database latency is below 50ms.", "Database latency is below 200ms."),
        ("Database latency is <= 50ms.", "Database latency is <= 200ms."),
        ("Database latency is 50ms.", "Database latency was 50ms."),
        ("Encryption is enabled.", "Encryption is enabled."),
    ],
)
def test_different_contexts_or_wording_do_not_prove_conflict(left, right):
    assert not DeliberationPolicy._contradictory(left, right)


def test_dependency_conflict_has_stable_id_and_both_references(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    plan = make_plan(
        SubTask(id="T1", role="Storage", objective="Database replication"),
        SubTask(id="T2", role="Reliability", objective="Database replication", dependencies=["T1"]),
    )
    results = [
        result("T1", "agent_a", "Storage", claims=["Database replication is enabled."]),
        result("T2", "agent_b", "Reliability", claims=["Database replication is not enabled."]),
    ]
    policy = DeliberationPolicy()
    first = policy.evaluate_triggers("exec_test", plan, results)
    second = policy.evaluate_triggers("exec_test", plan, results)
    conflict = next(t for t in first if t.trigger_type == DeliberationTriggerType.DEPENDENCY_INCONSISTENCY)
    assert conflict.trigger_id == next(t.trigger_id for t in second if t.trigger_type == conflict.trigger_type)
    assert conflict.claim_reference == "claim:exec_test:T1:0"
    assert conflict.related_claim_references == ["claim:exec_test:T2:0"]
    assert conflict.deliberation_warranted
    contract = get_execution_mode_profile("full").contract
    built = policy.build_plan("exec_test", plan, results, first, contract,
                              remaining_requests=3, remaining_tokens=100)
    assert len(built.discussions) == 1
    assert set(built.trigger_ids) == {item.trigger_id for item in first}


def test_review_and_shared_evidence_produce_auditable_triggers_without_mutation():
    plan = make_plan(
        SubTask(id="T1", role="Storage", objective="Database replication"),
        SubTask(id="T2", role="Reliability", objective="Database replication"),
    )
    results = [
        result("T1", "agent_a", "Storage", output="Database replication"),
        result("T2", "agent_b", "Reliability", output="Database replication"),
    ]
    claims = [
        Claim(claim_id="claim_a", claim_text="Database replication is enabled.",
              originating_agent="agent_a", subtask_id="T1", evidence_references=["ev_a"]),
        Claim(claim_id="claim_b", claim_text="Database replication is not enabled.",
              originating_agent="agent_b", subtask_id="T2", evidence_references=["ev_b"]),
    ]
    evidence = [
        Evidence(evidence_id=ev, source_type="TOOL_RETRIEVED", source_reference="artifact",
                 supporting_content="Replication configuration", originating_agent=agent,
                 provenance_verified=True, metadata={"source_id": "doc", "chunk_id": "chunk"})
        for ev, agent in [("ev_a", "agent_a"), ("ev_b", "agent_b")]
    ]
    reviews = [ReviewFeedback(
        claim_id="claim_a", decision=VerificationDecision.REQUEST_REVISION,
        reasoning="Evidence is ambiguous.", has_contradictions=True,
        uncertainty_notes=["Configuration may be incomplete."],
    )]
    before = [claim.model_dump() for claim in claims]
    triggers = DeliberationPolicy().evaluate_triggers(
        "exec_test", plan, results, claims=claims, evidence=evidence, reviews=reviews,
    )
    by_type = {item.trigger_type: item for item in triggers}
    conflict = by_type[DeliberationTriggerType.EVIDENCE_INTERPRETATION_CONFLICT]
    assert conflict.related_claim_ids == ["claim_a", "claim_b"]
    assert conflict.related_evidence_ids == ["ev_a", "ev_b"]
    assert DeliberationTriggerType.REVIEWER_DISAGREEMENT in by_type
    assert DeliberationTriggerType.UNSUPPORTED_MATERIAL_CLAIM in by_type
    assert DeliberationTriggerType.MATERIAL_UNCERTAINTY in by_type
    assert [claim.model_dump() for claim in claims] == before


def test_unverified_urls_do_not_suppress_evidence_gap():
    plan = make_plan(
        SubTask(id="T1", role="Performance", objective="Database read latency"),
        SubTask(id="T2", role="Reliability", objective="Database read latency"),
    )
    results = [
        result("T1", "agent_a", "Performance", output="Database read latency",
               claims=["We measured database read latency at 50ms."],
               evidence_items=[{"reference": "https://example.invalid", "verified_external": True,
                                "source_type": "TOOL_RETRIEVED"}]),
        result("T2", "agent_b", "Reliability", output="Database read latency"),
    ]
    triggers = DeliberationPolicy().evaluate_triggers("exec_test", plan, results)
    assert any(t.trigger_type == DeliberationTriggerType.UNSUPPORTED_EMPIRICAL_CLAIM for t in triggers)


@pytest.mark.parametrize("mode,enabled", [("lite", False), ("balanced", False), ("full", True)])
def test_plan_uses_mode_limits_relevant_dependencies_and_shared_budget(mode, enabled, monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    plan = make_plan(
        SubTask(id="T0", role="Database", objective="Database replication evidence"),
        SubTask(id="T1", role="Storage", objective="Database replication", dependencies=["T0"]),
        SubTask(id="T2", role="Reliability", objective="Database replication"),
        SubTask(id="T3", role="Privacy", objective="Student retention"),
    )
    results = [
        result("T0", "agent_upstream", "Database", output="Database replication evidence"),
        result("T1", "agent_a", "Storage", claims=["Database replication is enabled."]),
        result("T2", "agent_b", "Reliability", claims=["Database replication is not enabled."]),
        result("T3", "agent_unrelated", "Privacy", output="Student retention"),
    ]
    triggers = DeliberationPolicy().evaluate_triggers("exec_test", plan, results)
    conflict = next(t for t in triggers if t.trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS)
    contract = get_execution_mode_profile(mode).contract
    built = DeliberationPolicy.build_plan(
        "exec_test", plan, results, [conflict], contract, remaining_requests=3, remaining_tokens=100,
    )
    assert bool(built.discussions) is enabled
    if enabled:
        assert built.participant_ids == ["agent_a", "agent_b", "agent_upstream"]
        assert "agent_unrelated" not in built.participant_ids
        assert built.token_budget == 100
        assert built.max_exchanges <= 3
        assert built.max_rounds == contract.max_deliberation_rounds
        assert built.max_messages == contract.max_deliberation_messages
        assert built.timeout_seconds == contract.deliberation_timeout_seconds
        assert built.claim_references == ["claim:exec_test:T1:0", "claim:exec_test:T2:0"]
    else:
        assert built.token_budget == built.max_rounds == built.max_messages == 0


def test_review_with_no_relevant_peer_is_recorded_but_not_scheduled():
    plan = make_plan(SubTask(id="T1", role="Database", objective="Database replication"))
    results = [result("T1", "agent_a", "Database", output="Database replication")]
    claim = Claim(claim_id="c1", claim_text="Database replication is enabled.",
                  originating_agent="agent_a", subtask_id="T1")
    review = ReviewFeedback(claim_id="c1", decision=VerificationDecision.REQUEST_REVISION,
                            reasoning="Contradiction.", has_contradictions=True)
    triggers = DeliberationPolicy().evaluate_triggers(
        "exec_test", plan, results, claims=[claim], reviews=[review],
    )
    conflict = next(t for t in triggers if t.trigger_type == DeliberationTriggerType.REVIEWER_DISAGREEMENT)
    assert not conflict.deliberation_warranted
    built = DeliberationPolicy.build_plan(
        "exec_test", plan, results, triggers, get_execution_mode_profile("full").contract,
        remaining_requests=3, remaining_tokens=100,
    )
    assert not built.discussions


def test_plan_prioritizes_evidence_owner_and_obeys_participant_limit(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 3)
    plan = make_plan(
        SubTask(id="T0", role="Upstream", objective="Database replication"),
        SubTask(id="T1", role="Storage", objective="Database replication", dependencies=["T0"]),
        SubTask(id="T2", role="Reliability", objective="Database replication"),
        SubTask(id="T3", role="Evidence", objective="Database replication evidence"),
    )
    results = [
        result("T0", "upstream", "Upstream", output="Database replication"),
        result("T1", "source", "Storage", claims=["Database replication is enabled."]),
        result("T2", "target", "Reliability", claims=["Database replication is not enabled."]),
        result("T3", "holder", "Evidence", output="Database replication evidence"),
    ]
    trigger = next(
        item for item in DeliberationPolicy().evaluate_triggers("exec_test", plan, results)
        if item.trigger_type == DeliberationTriggerType.CONFLICTING_CLAIMS
    )
    trigger.related_evidence_ids = ["ev_registered"]
    evidence = [Evidence(evidence_id="ev_registered", source_reference="artifact",
                         supporting_content="Replication settings", originating_agent="holder")]
    built = DeliberationPolicy.build_plan(
        "exec_test", plan, results, [trigger], get_execution_mode_profile("full").contract,
        remaining_requests=3, remaining_tokens=100, evidence=evidence,
    )
    assert built.participant_ids == ["source", "target", "holder"]
    assert built.evidence_ids == ["ev_registered"]
