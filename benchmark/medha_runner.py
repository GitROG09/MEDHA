from typing import Any, Dict, Optional

from config import settings
from core.llm_client import BaseLLMClient
from core.orchestrator import MedhaOrchestrator, MedhaResult
from utils.logger import get_logger
from utils.cost_policy import ExecutionBudget, evaluation_budget_scope

logger = get_logger("medha_runner")


class MedhaBenchmarkRunner:
    """Benchmark runner for Mode B (MEDHA Dynamic Multi-Agent System)."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        max_concurrency: int = 4,
        max_repair_iterations: int = 2,
        execution_mode: Optional[str] = None,
        max_specialists: Optional[int] = None,
    ):
        self.orchestrator = MedhaOrchestrator(
            llm_client=llm_client,
            max_concurrency=max_concurrency,
            max_repair_iterations=max_repair_iterations,
            execution_mode=execution_mode,
            max_specialists=max_specialists,
        )

    def benchmark_configuration(self) -> Dict[str, Any]:
        client = self.orchestrator.client
        return {
            "provider": client.__class__.__name__.replace("Client", "").lower(),
            "model": client.default_model or "unknown",
            "model_version": getattr(settings, "MODEL_VERSION", "unknown"),
            "provider_request_timeout_seconds": settings.PROVIDER_REQUEST_TIMEOUT_SECONDS,
            "temperature": 0.2,
            "call_budget": settings.MAX_LLM_CALLS_PER_TASK,
            "execution_mode": self.orchestrator.execution_mode_profile.mode.value,
            "max_specialists": self.orchestrator.max_specialists,
            "max_concurrency": self.orchestrator.max_concurrency,
            "max_repair_iterations": self.orchestrator.max_repair_iterations,
        }

    async def run(
        self,
        task: str,
        evaluation_budget: Optional[ExecutionBudget] = None,
    ) -> MedhaResult:
        """Run task through complete MEDHA pipeline."""
        logger.info(f"Running MEDHA benchmark for: '{task[:60]}...'")
        if evaluation_budget is not None:
            async with evaluation_budget_scope(evaluation_budget):
                return await self.orchestrator.run_task(task)
        return await self.orchestrator.run_task(task)

