from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Dict, Literal, Optional

from pydantic import Field, model_validator

from config import settings
from models.schemas import BaseSchema


class ExecutionMode(str, Enum):
    LITE = "lite"
    BALANCED = "balanced"
    FULL = "full"
    ADVANCED = "full"


class VerificationStrategy(str, Enum):
    LIGHTWEIGHT_INDEPENDENT = "lightweight_independent"
    INDEPENDENT_CLAIM_REVIEW = "independent_claim_review"
    ADVERSARIAL = "adversarial"


class ExecutionStage(str, Enum):
    PLANNING = "planning"
    SPECIALISTS = "specialists"
    VERIFICATION = "verification"
    DELIBERATION = "deliberation"
    REPAIR = "repair"
    SYNTHESIS = "synthesis"


class ExecutionPolicy(BaseSchema):
    """Controls scheduling and inter-agent input/output routing."""

    honor_dependencies: bool = True
    inject_upstream_results: bool = True
    route_messages: bool = True

    @model_validator(mode="after")
    def validate_dependency_policy(self):
        if self.inject_upstream_results and not self.honor_dependencies:
            raise ValueError("Upstream results require dependency scheduling.")
        return self


class OrchestrationPolicy(BaseSchema):
    """Runtime stage switches used by the orchestrator and benchmark treatments."""

    execution: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    deliberation_enabled: bool = True
    verification_enabled: bool = True
    synthesis_enabled: bool = True

    @model_validator(mode="after")
    def validate_stage_policy(self):
        if self.deliberation_enabled and not (
            self.execution.honor_dependencies
            and self.execution.inject_upstream_results
            and self.execution.route_messages
            and self.synthesis_enabled
        ):
            raise ValueError(
                "Deliberation requires dependency execution, upstream context, message routing, "
                "and synthesis."
            )
        combination = (
            self.execution.honor_dependencies,
            self.execution.inject_upstream_results,
            self.execution.route_messages,
            self.deliberation_enabled,
            self.verification_enabled,
            self.synthesis_enabled,
        )
        supported_combinations = {
            (False, False, False, False, False, False),
            (False, False, False, False, True, True),
            (False, False, False, False, False, True),
            (True, True, True, False, True, True),
            (True, True, True, False, False, True),
            (True, True, True, True, True, True),
            (True, True, True, True, False, True),
        }
        if combination not in supported_combinations:
            raise ValueError("Orchestration policy does not match a supported treatment combination.")
        return self


class StageResourceBudget(BaseSchema):
    max_requests: int = Field(gt=0)
    max_total_tokens: int = Field(gt=0)


class ExecutionResourceBudget(BaseSchema):
    max_requests: int = Field(gt=0)
    max_input_tokens: int = Field(gt=0)
    max_output_tokens_per_call: int = Field(gt=0)
    max_total_tokens: int = Field(gt=0)
    execution_timeout_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_internal_limits(self):
        if self.max_input_tokens > self.max_total_tokens:
            raise ValueError("Input-token budget cannot exceed the total-token budget.")
        if not isfinite(self.execution_timeout_seconds):
            raise ValueError("Execution timeout must be finite.")
        return self


class ExecutionModeContract(BaseSchema):
    """Mode capabilities and resource ceilings, including workflows now supported at runtime."""

    mode: ExecutionMode
    max_specialists: int = Field(gt=0)
    max_concurrent_specialists: int = Field(gt=0)
    dependency_scheduling: Literal[True] = True
    upstream_context_propagation: Literal[True] = True
    message_bus_communication: Literal[True] = True
    synthesis_enabled: Literal[True] = True
    evidence_aware_synthesis: Literal[True] = True
    consensus_is_sufficient_evidence: Literal[False] = False
    verification_strategy: VerificationStrategy
    deliberation_enabled: bool
    max_deliberation_rounds: int = Field(ge=0)
    max_deliberation_exchanges_per_claim: int = Field(ge=0)
    max_deliberation_messages: int = Field(ge=0)
    max_deliberation_messages_per_agent: int = Field(ge=0)
    deliberation_token_budget: int = Field(ge=0)
    deliberation_timeout_seconds: float = Field(ge=0)
    repair_enabled: bool
    max_repair_attempts: int = Field(ge=0)
    max_repair_claims_per_iteration: int = Field(ge=0)
    max_reviewers: int = Field(gt=0)
    max_review_claims: int = Field(gt=0)
    review_batch_size: int = Field(gt=0)
    resources: ExecutionResourceBudget
    stage_budgets: Optional[Dict[ExecutionStage, StageResourceBudget]] = None
    zero_cost_guard_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_contract(self):
        settings_limits = (
            (
                self.max_specialists,
                settings.MAX_SPECIALISTS_PER_EXECUTION,
                "specialist count",
            ),
            (self.max_concurrent_specialists, settings.MAX_CONCURRENT_AGENTS, "specialist concurrency"),
            (self.resources.max_requests, settings.MAX_LLM_CALLS_PER_TASK, "request budget"),
            (self.resources.max_input_tokens, settings.MAX_INPUT_TOKENS_PER_TASK, "input-token budget"),
            (
                self.resources.max_output_tokens_per_call,
                settings.MAX_OUTPUT_TOKENS_PER_CALL,
                "per-call output-token budget",
            ),
            (self.resources.max_total_tokens, settings.MAX_TOTAL_TOKENS_PER_TASK, "total-token budget"),
            (
                self.resources.execution_timeout_seconds,
                settings.EXECUTION_TIMEOUT_SECONDS,
                "execution timeout",
            ),
            (self.max_deliberation_rounds, settings.MAX_DELIBERATION_ROUNDS, "deliberation rounds"),
            (
                self.max_deliberation_exchanges_per_claim,
                settings.MAX_EXCHANGES_PER_CLAIM,
                "deliberation exchanges",
            ),
            (
                self.max_deliberation_messages,
                settings.MAX_DELIBERATION_MESSAGES,
                "deliberation messages",
            ),
            (
                self.max_deliberation_messages_per_agent,
                settings.MAX_DELIBERATION_MESSAGES_PER_AGENT,
                "per-agent deliberation messages",
            ),
            (
                self.deliberation_timeout_seconds,
                settings.DELIBERATION_TIMEOUT_SECONDS,
                "deliberation timeout",
            ),
            (self.max_repair_attempts, settings.MAX_REPAIR_ITERATIONS, "repair attempts"),
            (
                self.max_repair_claims_per_iteration,
                settings.MAX_REPAIR_CLAIMS_PER_ITERATION,
                "repair claims per iteration",
            ),
            (self.max_review_claims, settings.MAX_CLAIMS_PER_TASK, "review claim limit"),
            (self.review_batch_size, settings.REVIEW_BATCH_SIZE, "review batch size"),
        )
        for configured, maximum, label in settings_limits:
            if configured > maximum:
                raise ValueError(f"Mode {label} cannot exceed the global execution limit.")

        specialist_denominator = max(1, settings.MAX_SPECIALISTS_PER_EXECUTION)
        scaled_limits = (
            (
                self.resources.max_requests,
                settings.MAX_LLM_CALLS_PER_TASK,
                "request budget",
            ),
            (
                self.resources.max_input_tokens,
                settings.MAX_INPUT_TOKENS_PER_TASK,
                "input-token budget",
            ),
            (
                self.resources.max_total_tokens,
                settings.MAX_TOTAL_TOKENS_PER_TASK,
                "total-token budget",
            ),
        )
        for configured, global_limit, label in scaled_limits:
            mode_limit = max(
                1,
                global_limit * self.max_specialists // specialist_denominator,
            )
            if configured > mode_limit:
                raise ValueError(f"Mode {label} cannot exceed its proportional mode ceiling.")

        mode_specialist_limit = {
            ExecutionMode.LITE: 2,
            ExecutionMode.BALANCED: 3,
            ExecutionMode.FULL: settings.MAX_SPECIALISTS_PER_EXECUTION,
        }[self.mode]
        mode_specialist_limit = min(
            mode_specialist_limit,
            settings.MAX_SPECIALISTS_PER_EXECUTION,
        )
        if self.max_specialists > mode_specialist_limit:
            raise ValueError("Mode specialist count exceeds its defined capability limit.")
        if self.max_concurrent_specialists > self.max_specialists:
            raise ValueError("Specialist concurrency cannot exceed the specialist count.")
        if self.max_reviewers != 1:
            raise ValueError("The current orchestration architecture supports one reviewer.")
        if self.review_batch_size > self.max_review_claims:
            raise ValueError("Review batch size cannot exceed the review claim limit.")
        if self.max_repair_claims_per_iteration > self.max_review_claims:
            raise ValueError("Repair claim limit cannot exceed the review claim limit.")

        expected_verification = {
            ExecutionMode.LITE: VerificationStrategy.LIGHTWEIGHT_INDEPENDENT,
            ExecutionMode.BALANCED: VerificationStrategy.INDEPENDENT_CLAIM_REVIEW,
            ExecutionMode.FULL: VerificationStrategy.ADVERSARIAL,
        }[self.mode]
        if self.verification_strategy != expected_verification:
            raise ValueError("Verification strategy does not match the selected execution mode.")

        expected_deliberation = self.mode == ExecutionMode.FULL
        if self.deliberation_enabled is not expected_deliberation:
            raise ValueError("Deliberation capability does not match the selected execution mode.")
        deliberation_limits = (
            self.max_deliberation_rounds,
            self.max_deliberation_exchanges_per_claim,
            self.max_deliberation_messages,
            self.max_deliberation_messages_per_agent,
            self.deliberation_token_budget,
            self.deliberation_timeout_seconds,
        )
        if self.deliberation_enabled:
            if any(limit <= 0 for limit in deliberation_limits):
                raise ValueError("Enabled deliberation requires positive bounded resource limits.")
            if not isfinite(self.deliberation_timeout_seconds):
                raise ValueError("Deliberation timeout must be finite.")
            if self.max_deliberation_messages_per_agent > self.max_deliberation_messages:
                raise ValueError("Per-agent deliberation messages cannot exceed the total message limit.")
            if self.deliberation_token_budget > self.resources.max_total_tokens:
                raise ValueError("Deliberation token budget cannot exceed the execution token budget.")
        elif any(limit != 0 for limit in deliberation_limits):
            raise ValueError("Disabled deliberation must have zero resource limits.")

        expected_repair = self.mode != ExecutionMode.LITE
        if self.repair_enabled is not expected_repair:
            raise ValueError("Repair capability does not match the selected execution mode.")
        if self.repair_enabled and (
            self.max_repair_attempts < 1 or self.max_repair_claims_per_iteration < 1
        ):
            raise ValueError("Enabled repair requires positive bounded attempt and claim limits.")
        if not self.repair_enabled and (
            self.max_repair_attempts != 0 or self.max_repair_claims_per_iteration != 0
        ):
            raise ValueError("Disabled repair must have zero resource limits.")

        if self.stage_budgets is not None:
            request_sum = sum(budget.max_requests for budget in self.stage_budgets.values())
            token_sum = sum(budget.max_total_tokens for budget in self.stage_budgets.values())
            if (
                request_sum > self.resources.max_requests
                or token_sum > self.resources.max_total_tokens
            ):
                raise ValueError("Stage budgets cannot collectively exceed execution-wide budgets.")
            raise ValueError(
                "Stage-specific budget enforcement is not available; leave stage_budgets unset."
            )
        return self


@dataclass(frozen=True)
class ExecutionModeProfile:
    mode: ExecutionMode
    contract: ExecutionModeContract
    policy: OrchestrationPolicy
    runtime_repair_iterations: int = 0

    @property
    def max_specialists(self) -> int:
        return self.contract.max_specialists

    @property
    def specialist_concurrency_cap(self) -> int:
        return self.contract.max_concurrent_specialists

    @property
    def repair_iterations(self) -> int:
        return self.runtime_repair_iterations

    @property
    def resource_budget(self) -> ExecutionResourceBudget:
        return self.contract.resources

    @property
    def execution_timeout_seconds(self) -> float:
        return self.contract.resources.execution_timeout_seconds


def _scaled_limit(global_limit: int, specialist_limit: int, global_specialists: int) -> int:
    return max(1, global_limit * specialist_limit // global_specialists)


def get_execution_mode_profile(mode: ExecutionMode | str) -> ExecutionModeProfile:
    selected = ExecutionMode(getattr(mode, "value", mode))
    global_specialists = settings.MAX_SPECIALISTS_PER_EXECUTION
    specialist_limit = min(
        {
            ExecutionMode.LITE: 2,
            ExecutionMode.BALANCED: 3,
            ExecutionMode.FULL: global_specialists,
        }[selected],
        global_specialists,
    )
    ratio_limit = lambda limit: _scaled_limit(limit, specialist_limit, global_specialists)
    resources = ExecutionResourceBudget(
        max_requests=ratio_limit(settings.MAX_LLM_CALLS_PER_TASK),
        max_input_tokens=ratio_limit(settings.MAX_INPUT_TOKENS_PER_TASK),
        max_output_tokens_per_call=settings.MAX_OUTPUT_TOKENS_PER_CALL,
        max_total_tokens=ratio_limit(settings.MAX_TOTAL_TOKENS_PER_TASK),
        execution_timeout_seconds=settings.EXECUTION_TIMEOUT_SECONDS,
    )
    deliberation_enabled = selected == ExecutionMode.FULL
    repair_enabled = selected != ExecutionMode.LITE
    contract = ExecutionModeContract(
        mode=selected,
        max_specialists=specialist_limit,
        max_concurrent_specialists=min(
            settings.MAX_CONCURRENT_AGENTS,
            specialist_limit,
        ),
        verification_strategy={
            ExecutionMode.LITE: VerificationStrategy.LIGHTWEIGHT_INDEPENDENT,
            ExecutionMode.BALANCED: VerificationStrategy.INDEPENDENT_CLAIM_REVIEW,
            ExecutionMode.FULL: VerificationStrategy.ADVERSARIAL,
        }[selected],
        deliberation_enabled=deliberation_enabled,
        max_deliberation_rounds=settings.MAX_DELIBERATION_ROUNDS if deliberation_enabled else 0,
        max_deliberation_exchanges_per_claim=(
            settings.MAX_EXCHANGES_PER_CLAIM if deliberation_enabled else 0
        ),
        max_deliberation_messages=settings.MAX_DELIBERATION_MESSAGES if deliberation_enabled else 0,
        max_deliberation_messages_per_agent=(
            settings.MAX_DELIBERATION_MESSAGES_PER_AGENT if deliberation_enabled else 0
        ),
        deliberation_token_budget=resources.max_total_tokens if deliberation_enabled else 0,
        deliberation_timeout_seconds=settings.DELIBERATION_TIMEOUT_SECONDS if deliberation_enabled else 0,
        repair_enabled=repair_enabled,
        max_repair_attempts=settings.MAX_REPAIR_ITERATIONS if repair_enabled else 0,
        max_repair_claims_per_iteration=(
            settings.MAX_REPAIR_CLAIMS_PER_ITERATION if repair_enabled else 0
        ),
        max_reviewers=1,
        max_review_claims=settings.MAX_CLAIMS_PER_TASK,
        review_batch_size=settings.REVIEW_BATCH_SIZE,
        resources=resources,
    )
    runtime_policy = OrchestrationPolicy(
        execution=ExecutionPolicy(),
        deliberation_enabled=deliberation_enabled,
        verification_enabled=True,
        synthesis_enabled=True,
    )
    return ExecutionModeProfile(
        mode=selected,
        contract=contract,
        policy=runtime_policy,
        runtime_repair_iterations=contract.max_repair_attempts,
    )
