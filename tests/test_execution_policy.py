import pytest
from pydantic import ValidationError

from api.schemas import ExecutionSubmission
from config import settings
from models.execution_policy import (
    ExecutionMode,
    ExecutionModeContract,
    VerificationStrategy,
    get_execution_mode_profile,
)
from utils.cost_policy import active_execution_budget, budgeted_execution


def _validated_with(contract, **updates):
    payload = contract.model_dump(mode="python")
    payload.update(updates)
    return ExecutionModeContract.model_validate(payload)


@pytest.mark.parametrize(
    ("mode", "specialists", "verification", "deliberation", "repair"),
    [
        ("lite", 2, VerificationStrategy.LIGHTWEIGHT_INDEPENDENT, False, False),
        ("balanced", 3, VerificationStrategy.INDEPENDENT_CLAIM_REVIEW, False, True),
        ("full", settings.MAX_SPECIALISTS_PER_EXECUTION, VerificationStrategy.ADVERSARIAL, True, True),
    ],
)
def test_mode_contracts_define_capabilities_and_activate_independent_verification(
    mode,
    specialists,
    verification,
    deliberation,
    repair,
):
    profile = get_execution_mode_profile(mode)
    contract = profile.contract

    assert profile.max_specialists == min(specialists, settings.MAX_SPECIALISTS_PER_EXECUTION)
    assert contract.max_concurrent_specialists == min(
        settings.MAX_CONCURRENT_AGENTS,
        profile.max_specialists,
    )
    assert contract.dependency_scheduling is True
    assert contract.upstream_context_propagation is True
    assert contract.message_bus_communication is True
    assert contract.synthesis_enabled is True
    assert contract.evidence_aware_synthesis is True
    assert contract.consensus_is_sufficient_evidence is False
    assert contract.verification_strategy == verification
    assert contract.deliberation_enabled is deliberation
    assert contract.repair_enabled is repair
    assert contract.zero_cost_guard_required is True
    assert profile.policy.execution.honor_dependencies is True
    assert profile.policy.execution.inject_upstream_results is True
    assert profile.policy.execution.route_messages is True
    assert profile.policy.verification_enabled is True
    assert profile.runtime_repair_iterations == contract.max_repair_attempts
    assert profile.policy.deliberation_enabled is deliberation
    assert contract.stage_budgets is None


def test_specialist_total_and_concurrency_limits_are_independent(monkeypatch):
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 3)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 1)

    profile = get_execution_mode_profile(ExecutionMode.ADVANCED)

    assert profile.max_specialists == 3
    assert profile.specialist_concurrency_cap == 1


def test_mode_resource_limits_scale_from_existing_global_defaults(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 4)
    lite = get_execution_mode_profile(ExecutionMode.LITE).resource_budget
    balanced = get_execution_mode_profile(ExecutionMode.BALANCED).resource_budget
    advanced = get_execution_mode_profile(ExecutionMode.ADVANCED).resource_budget
    global_specialists = settings.MAX_SPECIALISTS_PER_EXECUTION

    for budget, specialist_count in (
        (lite, min(2, global_specialists)),
        (balanced, min(3, global_specialists)),
        (advanced, global_specialists),
    ):
        assert budget.max_requests == max(
            1,
            settings.MAX_LLM_CALLS_PER_TASK * specialist_count // global_specialists,
        )
        assert budget.max_input_tokens == max(
            1,
            settings.MAX_INPUT_TOKENS_PER_TASK * specialist_count // global_specialists,
        )
        assert budget.max_total_tokens == max(
            1,
            settings.MAX_TOTAL_TOKENS_PER_TASK * specialist_count // global_specialists,
        )
        assert budget.max_output_tokens_per_call == settings.MAX_OUTPUT_TOKENS_PER_CALL
        assert budget.execution_timeout_seconds == settings.EXECUTION_TIMEOUT_SECONDS
    assert lite.max_requests < balanced.max_requests < advanced.max_requests
    assert lite.max_total_tokens < balanced.max_total_tokens < advanced.max_total_tokens


@pytest.mark.parametrize(
    ("mode", "updates", "message"),
    [
        ("balanced", {"repair_enabled": False}, "Repair capability"),
        ("full", {"max_deliberation_rounds": 0}, "deliberation requires positive"),
        ("balanced", {"max_specialists": settings.MAX_SPECIALISTS_PER_EXECUTION + 1}, "global execution limit"),
        ("lite", {"zero_cost_guard_required": False}, "zero_cost_guard_required"),
    ],
)
def test_policy_rejects_contradictory_or_unsafe_overrides(mode, updates, message):
    contract = get_execution_mode_profile(mode).contract

    with pytest.raises(ValidationError, match=message):
        _validated_with(contract, **updates)


def test_policy_rejects_repair_or_deliberation_without_required_limits():
    balanced = get_execution_mode_profile("balanced").contract
    with pytest.raises(ValidationError, match="positive bounded attempt"):
        _validated_with(balanced, max_repair_attempts=0)

    advanced = get_execution_mode_profile("full").contract
    with pytest.raises(ValidationError, match="deliberation requires positive"):
        _validated_with(advanced, max_deliberation_messages=0)


def test_policy_rejects_resource_budgets_above_global_limits():
    contract = get_execution_mode_profile("balanced").contract
    resources = contract.resources.model_dump(mode="python")
    resources["max_total_tokens"] = settings.MAX_TOTAL_TOKENS_PER_TASK + 1

    with pytest.raises(ValidationError, match="total-token budget cannot exceed"):
        _validated_with(contract, resources=resources)


def test_policy_rejects_mode_budget_above_its_proportional_ceiling(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 4)
    contract = get_execution_mode_profile("lite").contract
    resources = contract.resources.model_dump(mode="python")
    resources["max_requests"] = settings.MAX_LLM_CALLS_PER_TASK

    with pytest.raises(ValidationError, match="proportional mode ceiling"):
        _validated_with(contract, resources=resources)


def test_stage_budgets_cannot_exceed_or_claim_unsupported_allocations():
    contract = get_execution_mode_profile("lite").contract
    stage_budgets = {
        "planning": {
            "max_requests": contract.resources.max_requests,
            "max_total_tokens": contract.resources.max_total_tokens,
        },
        "synthesis": {
            "max_requests": contract.resources.max_requests,
            "max_total_tokens": contract.resources.max_total_tokens,
        },
    }

    with pytest.raises(ValidationError, match="Stage budgets cannot collectively exceed"):
        _validated_with(contract, stage_budgets=stage_budgets)

    with pytest.raises(ValidationError, match="Stage-specific budget enforcement is not available"):
        _validated_with(
            contract,
            stage_budgets={"planning": {"max_requests": 1, "max_total_tokens": 1}},
        )


def test_legacy_full_serialization_remains_the_advanced_alias():
    assert ExecutionMode.ADVANCED is ExecutionMode.FULL
    assert ExecutionMode.ADVANCED.value == "full"
    submission = ExecutionSubmission(task="compatibility", execution_mode="full")
    assert submission.execution_mode == "full"
    assert get_execution_mode_profile("full").contract.mode == ExecutionMode.FULL


@pytest.mark.asyncio
async def test_mode_budget_uses_existing_shared_execution_budget():
    class BudgetProbe:
        execution_mode_profile = get_execution_mode_profile("lite")

        @budgeted_execution
        async def read_limits(self):
            budget = active_execution_budget()
            return budget.max_requests, budget.max_input_tokens, budget.max_total_tokens

    probe = BudgetProbe()
    assert await probe.read_limits() == (
        probe.execution_mode_profile.resource_budget.max_requests,
        probe.execution_mode_profile.resource_budget.max_input_tokens,
        probe.execution_mode_profile.resource_budget.max_total_tokens,
    )
