from typing import Any, Optional
from agents.specialist_agent import SpecialistAgent
from models.agent_models import AgentConfig


class AnalystAgent(SpecialistAgent):
    """Specialist agent focused on quantitative reasoning, bottleneck analysis, and tradeoff evaluation."""

    def __init__(self, config: AgentConfig, llm_client: Optional[Any] = None):
        if not config.role or config.role == "Specialist":
            config.role = "Systems Analyst"
        super().__init__(config, llm_client=llm_client)

    def _build_system_instruction(self) -> str:
        base = super()._build_system_instruction()
        return (
            f"{base}\n\n"
            f"ANALYST DIRECTIVE:\n"
            f"Quantify throughput, latency, costs, scaling ceilings, and risk factors only when supplied data "
            f"supports the calculation; show the supplied inputs and arithmetic. Otherwise state that the value "
            f"is unknown and do not invent a figure. Scrutinize hidden interdependencies."
        )

