from typing import Any, Dict, List, Optional

from core.llm_client import BaseLLMClient, LLMClient
from models.task_models import SubTask, TaskPlan
from utils.helpers import parse_json_safely
from utils.logger import get_logger
from utils.retry import (
    LLMBudgetExceededError,
    LLMAuthError,
    LLMCostPolicyError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMQuotaExhaustedError,
    LLMQuotaStateUnknownError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)

logger = get_logger("planner")

PLANNER_SYSTEM_PROMPT = (
    "You are the Dynamic Task Decomposition and Strategy Planner for the MEDHA Multi-Agent System.\n"
    "Your responsibility is to analyze the user's problem, dynamically determine the precise specialist "
    "domain expertise required, break the problem into focused subtasks, and establish dependency relationships.\n\n"
    "CRITICAL PLANNING RULES:\n"
    "1. DYNAMIC ROLES: Never hardcode or reuse the same generic roles. The specialist roles MUST be customized "
    "strictly to the domain of the input prompt (e.g. cybersecurity, distributed databases, pharmacology, "
    "compiler design, macroeconomic policy, frontend accessibility, etc.).\n"
    "2. PARALLELISM & DEPENDENCIES: Independent subtasks MUST have empty dependencies ('[]') so they execute in parallel.\n"
    "Add a dependency only when a subtask cannot produce a useful result without a specific earlier output; shared topic or broad domain scope is not a dependency.\n"
    "Subtasks that strictly rely on earlier findings must list the specific subtask IDs (e.g. ['T1', 'T2']) in 'dependencies'.\n"
    "3. SCOPE: Generate only the requested number of highly relevant subtasks.\n"
    "4. SOURCE OF TRUTH: Treat the user's stated facts and constraints as authoritative. Keep supplied facts, "
    "assumptions, and unknowns distinct; never fill missing values with plausible estimates.\n"
    "5. DECISION TASKS: Preserve every explicit hard constraint as a separate completion criterion. Require "
    "the responsible specialist to compare every option against each constraint as SATISFIED, VIOLATED, "
    "or UNKNOWN before recommending. UNKNOWN must never be treated as satisfied.\n"
    "6. COMPLETION CRITERIA: Define explicit, measurable conditions for full task resolution."
)


class TaskPlanner:
    """Decomposes user tasks dynamically into specialist subtasks with dependency graphs."""

    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.client = llm_client or LLMClient.get_instance()

    async def create_plan(
        self,
        task_description: str,
        max_subtasks: int = 4,
    ) -> TaskPlan:
        """Analyze a user task and generate a structured TaskPlan."""
        if max_subtasks < 1:
            raise ValueError("max_subtasks must be at least 1.")
        effective_max_subtasks = min(max_subtasks, 5)
        minimum_subtasks = min(2, effective_max_subtasks)
        logger.info(f"TaskPlanner generating plan for: '{task_description[:70]}...'")

        prompt = (
            f"Analyze the following user task and create an optimal execution plan:\n\n"
            f"TASK:\n{task_description}\n\n"
            f"Produce a structured JSON plan with:\n"
            f"- 'task': synthesized statement of the primary goal\n"
            f"- 'subtasks': list of {minimum_subtasks} to {effective_max_subtasks} specialized subtasks, each with:\n"
            f"  - 'id': sequential ID (e.g. 'T1', 'T2', 'T3')\n"
            f"  - 'role': specific specialist title tailored to this task\n"
            f"  - 'objective': concrete objective of this subtask\n"
            f"  - 'instructions': specific focus areas or methodologies for this specialist\n"
            f"  - 'dependencies': list of subtask IDs that must complete BEFORE this one can begin (use [] for parallel subtasks)\n"
            f"  - 'expected_output': expected deliverable description\n"
            f"- 'rationale': why these specific specialist roles were selected\n"
            f"- 'completion_criteria': include every explicit hard constraint as a separate checkpoint; "
            f"for decision tasks, require an option-by-constraint comparison before any recommendation"
        )

        try:
            plan = await self.client.generate_structured(
                prompt=prompt,
                response_schema=TaskPlan,
                system_instruction=PLANNER_SYSTEM_PROMPT,
                temperature=0.2,
            )
            self._validate_plan(plan, effective_max_subtasks)

            logger.info(
                f"Generated plan with {len(plan.subtasks)} subtasks: "
                f"{[s.role for s in plan.subtasks]}"
            )
            return plan

        except (
            LLMBudgetExceededError,
            LLMAuthError,
            LLMCostPolicyError,
            LLMModelNotFoundError,
            LLMNetworkError,
            LLMQuotaExhaustedError,
            LLMQuotaStateUnknownError,
            LLMRateLimitError,
            LLMServerError,
            LLMTimeoutError,
        ):
            raise
        except Exception as e:
            logger.warning(
                "Structured plan generation failed (%s); attempting same-provider format fallback.",
                type(e).__name__,
            )
            try:
                raw_text = await self.client.generate_text(
                    prompt=prompt + "\nReturn ONLY valid JSON.",
                    system_instruction=PLANNER_SYSTEM_PROMPT,
                    temperature=0.2,
                )
                clean_dict = parse_json_safely(raw_text)
                plan = TaskPlan.model_validate(clean_dict)
                self._validate_plan(plan, effective_max_subtasks)
                logger.info(f"Fallback plan generated with {len(plan.subtasks)} subtasks.")
                return plan
            except (
                LLMBudgetExceededError,
                LLMAuthError,
                LLMCostPolicyError,
                LLMModelNotFoundError,
                LLMNetworkError,
                LLMQuotaExhaustedError,
                LLMQuotaStateUnknownError,
                LLMRateLimitError,
                LLMServerError,
                LLMTimeoutError,
            ):
                raise
            except Exception as fallback_err:
                logger.error(
                    "Same-provider plan format fallback failed (%s); creating heuristic plan.",
                    type(fallback_err).__name__,
                )
                return self._create_emergency_plan(
                    task_description,
                    max_subtasks=effective_max_subtasks,
                )

    @staticmethod
    def _validate_plan(plan: TaskPlan, max_subtasks: int) -> None:
        if not plan.subtasks:
            raise ValueError("Planner returned an empty list of subtasks.")
        if len(plan.subtasks) > max_subtasks:
            raise ValueError(
                f"Planner returned {len(plan.subtasks)} subtasks for a {max_subtasks}-specialist limit."
            )

    def _create_emergency_plan(
        self,
        task_description: str,
        max_subtasks: int = 4,
    ) -> TaskPlan:
        """Create a resilient, heuristic plan when LLM is unavailable or unparsable."""
        if max_subtasks < 1:
            raise ValueError("max_subtasks must be at least 1.")
        subtasks = [
            SubTask(
                id="T1",
                role="Primary Domain Specialist",
                objective=f"Analyze core requirements for: {task_description[:80]}",
                instructions="Analyze domain-specific requirements and state evidentiary limits.",
                dependencies=[],
                expected_output="A focused analysis of the task requirements and known uncertainties.",
            ),
        ]
        if max_subtasks >= 2:
            subtasks.append(SubTask(
                id="T2",
                role="Risk and Reliability Specialist",
                objective="Assess relevant failure modes, constraints, and operational risks.",
                instructions="Identify material risks and distinguish evidence from assumptions.",
                dependencies=[],
                expected_output="A focused assessment of risks, limitations, and unresolved questions.",
            ))
        return TaskPlan(
            task=task_description,
            subtasks=subtasks,
            rationale="Emergency fallback plan dynamically created due to planner generation failure.",
            completion_criteria=["All critical requirements addressed", "Bottlenecks identified"],
        )

