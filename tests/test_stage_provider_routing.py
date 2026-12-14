from types import SimpleNamespace

import pytest

import core.llm_client as llm_client_module
from agents.specialist_agent import SpecialistOutputSchema
from config import settings
from core.llm_client import BaseLLMClient, StageLLMClients, create_stage_clients
from core.orchestrator import MedhaOrchestrator
from models.task_models import SubTask, TaskPlan
from utils.token_tracker import TokenTracker


class RecordingStageClient(BaseLLMClient):
    def __init__(self, provider: str, tracker: TokenTracker, plan: TaskPlan):
        super().__init__(api_key="mock-key", default_model=f"{provider}-mock", token_tracker=tracker)
        self.provider_name = provider
        self.plan = plan
        self.calls = []

    async def _record_request(self):
        usage = SimpleNamespace(
            prompt_token_count=2,
            candidates_token_count=1,
            total_token_count=3,
            cached_content_token_count=0,
        )
        response = SimpleNamespace(usage_metadata=usage)

        async def send_mock_request():
            return response

        await self.execute_provider_request(
            send_mock_request,
            attempt_number=len(self.calls),
            model=self.default_model,
            temperature=0.2,
            timeout_seconds=None,
        )

    async def generate_text(self, prompt, **kwargs):
        self.calls.append(("text", None))
        await self._record_request()
        return f"Synthesis from {self.provider_name}."

    async def generate_structured(self, prompt, response_schema, **kwargs):
        self.calls.append(("structured", response_schema.__name__))
        await self._record_request()
        if response_schema is TaskPlan:
            return self.plan
        if response_schema is SpecialistOutputSchema:
            return SpecialistOutputSchema(
                deliverable="A bounded specialist finding.",
                findings=["The proposed system has a clear operational boundary."],
                claims=["The specialist completed its requested analysis."],
            )
        raise AssertionError(f"Unexpected structured request: {response_schema.__name__}")


def _plan() -> TaskPlan:
    return TaskPlan(
        task="Provider routing test",
        subtasks=[
            SubTask(
                id="T1",
                role="Operations Domain Specialist",
                objective="Produce one bounded operational finding",
                dependencies=[],
            )
        ],
    )


async def _run_routed_execution(monkeypatch, tmp_path, clients: StageLLMClients):
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    monkeypatch.setattr(settings, "MEDHA_PERSISTENT_ROOT", tmp_path / "persistent")
    orchestrator = MedhaOrchestrator(
        llm_client=clients.specialist_client,
        planner_client=clients.planner_client,
        specialist_client=clients.specialist_client,
        synthesizer_client=clients.synthesizer_client,
        max_concurrency=3,
        timeout_seconds=15,
        storage_mode="ephemeral",
        execution_mode="balanced",
    )
    result = await orchestrator._run_legacy_orchestrated_task("Exercise independent provider routing")
    return result


@pytest.mark.parametrize(
    ("route", "expected_providers"),
    [
        ("groq", {"planning": "groq", "specialist": "groq", "synthesis": "groq"}),
        ("gemini", {"planning": "gemini", "specialist": "gemini", "synthesis": "gemini"}),
        ("groq_gemini", {"planning": "groq", "specialist": "gemini", "synthesis": "groq"}),
    ],
)
@pytest.mark.asyncio
async def test_orchestrator_routes_real_stage_requests_and_telemetry(
    monkeypatch,
    tmp_path,
    route,
    expected_providers,
):
    tracker = TokenTracker(name=f"stage_route_{route}", essential_token_reserves={})
    clients_by_provider = {}

    def make_client(provider, token_tracker=None):
        client = clients_by_provider.get(provider)
        if client is None:
            client = RecordingStageClient(provider, token_tracker, _plan())
            clients_by_provider[provider] = client
        return client

    monkeypatch.setattr(llm_client_module, "create_llm_client", make_client)
    stage_clients = create_stage_clients(route, token_tracker=tracker)

    result = await _run_routed_execution(monkeypatch, tmp_path, stage_clients)

    assert result.status == "SUCCESS"
    assert result.final_answer == f"Synthesis from {expected_providers['synthesis']}."
    assert stage_clients.planner_client.provider_name == expected_providers["planning"]
    assert stage_clients.specialist_client.provider_name == expected_providers["specialist"]
    assert stage_clients.synthesizer_client.provider_name == expected_providers["synthesis"]
    assert ("structured", "TaskPlan") in stage_clients.planner_client.calls
    assert ("structured", "SpecialistOutputSchema") in stage_clients.specialist_client.calls
    assert ("text", None) in stage_clients.synthesizer_client.calls

    stage_provider_pairs = {
        record.stage: record.provider for record in result.provider_call_records
    }
    assert stage_provider_pairs["planning"] == expected_providers["planning"]
    assert stage_provider_pairs["specialist_execution"] == expected_providers["specialist"]
    assert stage_provider_pairs["synthesis"] == expected_providers["synthesis"]


@pytest.mark.asyncio
async def test_llm_client_only_falls_back_to_all_stage_clients(monkeypatch, tmp_path):
    tracker = TokenTracker(name="stage_route_compatibility", essential_token_reserves={})
    fallback = RecordingStageClient("gemini", tracker, _plan())
    orchestrator = MedhaOrchestrator(
        llm_client=fallback,
        max_concurrency=3,
        timeout_seconds=15,
        storage_mode="ephemeral",
        execution_mode="balanced",
    )

    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    monkeypatch.setattr(settings, "MEDHA_PERSISTENT_ROOT", tmp_path / "persistent")
    result = await orchestrator._run_legacy_orchestrated_task("Exercise legacy client fallback")

    assert result.status == "SUCCESS"
    assert result.final_answer == "Synthesis from gemini."
    assert {record.provider for record in result.provider_call_records} == {"gemini"}
    assert {record.stage for record in result.provider_call_records} >= {
        "planning",
        "specialist_execution",
        "synthesis",
    }


@pytest.mark.asyncio
async def test_single_pass_uses_explicit_specialist_client(monkeypatch, tmp_path):
    tracker = TokenTracker(name="single_pass_specialist_route", essential_token_reserves={})
    fallback = RecordingStageClient("groq", tracker, _plan())
    specialist = RecordingStageClient("gemini", tracker, _plan())
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    monkeypatch.setattr(settings, "MEDHA_PERSISTENT_ROOT", tmp_path / "persistent")
    orchestrator = MedhaOrchestrator(
        llm_client=fallback,
        specialist_client=specialist,
        timeout_seconds=15,
        storage_mode="ephemeral",
    )

    result = await orchestrator.run_task("Use the explicit single-pass stage client")

    assert result.status == "SUCCESS"
    assert result.provider == "gemini"
    assert result.final_answer == "Synthesis from gemini."
    assert specialist.calls == [("text", None)]
    assert fallback.calls == []
    assert [(record.stage, record.provider) for record in result.provider_call_records] == [
        ("generation", "gemini")
    ]