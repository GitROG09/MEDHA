from types import SimpleNamespace

import pytest

import core.llm_client as llm_client_module
from agents.specialist_agent import SpecialistOutputSchema
from config import settings
from core.llm_client import BaseLLMClient, StageLLMClients, create_stage_clients
from core.orchestrator import MedhaOrchestrator
from models.task_models import SubTask, TaskPlan
from models.deliberation_models import (
    ChallengeAssessment, DeliberationChallengePayload, DeliberationResponsePayload,
)
from models.verification_models import BatchReviewSchema, ClaimEvaluationSchema
from utils.cost_policy import conservative_token_estimate
from utils.retry import LLMQuotaExhaustedError, LLMRateLimitError, execute_with_retry
from utils.token_tracker import TokenTracker
from verification.repair_engine import ClaimRevisionOutput


class RecordingStageClient(BaseLLMClient):
    def __init__(self, provider: str, tracker: TokenTracker, plan: TaskPlan):
        super().__init__(api_key="mock-key", default_model=f"{provider}-mock", token_tracker=tracker)
        self.provider_name = provider
        self.plan = plan
        self.calls = []

    async def _record_request(self, prompt):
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
            estimated_input_tokens=conservative_token_estimate(prompt),
            reserved_output_tokens=16,
        )

    async def generate_text(self, prompt, **kwargs):
        self.last_text_prompt = prompt
        self.calls.append(("text", None))
        await self._record_request(prompt)
        return f"Synthesis from {self.provider_name}."

    async def generate_structured(self, prompt, response_schema, **kwargs):
        self.calls.append(("structured", response_schema.__name__))
        await self._record_request(prompt)
        if response_schema is TaskPlan:
            return self.plan
        if response_schema is SpecialistOutputSchema:
            return SpecialistOutputSchema(
                deliverable="A bounded specialist finding.",
                findings=["The proposed system has a clear operational boundary."],
                claims=["The specialist completed its requested analysis."],
            )
        if response_schema is BatchReviewSchema:
            import re

            match = re.search(r"\[ID:\s*([^\]]+)\]", prompt)
            assert match is not None
            return BatchReviewSchema(
                reviews=[
                    ClaimEvaluationSchema(
                        claim_id=match.group(1).strip(),
                        decision="ACCEPT",
                        reasoning="Reviewer assessed the claim and available evidence.",
                        is_supported_by_evidence=True,
                        is_evidence_relevant=True,
                        logically_valid=True,
                    )
                ]
            )
        raise AssertionError(f"Unexpected structured request: {response_schema.__name__}")


class RepairRoutingClient(RecordingStageClient):
    async def generate_structured(self, prompt, response_schema, **kwargs):
        import re

        if response_schema is ClaimRevisionOutput:
            self.calls.append(("structured", response_schema.__name__))
            await self._record_request(prompt)
            match = re.search(r"Repair only claim \[([^\]]+)\]", prompt)
            assert match is not None
            return ClaimRevisionOutput(
                claim_id=match.group(1), revised_claim_text="The finding is limited to this fixture.",
            )
        if response_schema is BatchReviewSchema:
            self.calls.append(("structured", response_schema.__name__))
            await self._record_request(prompt)
            match = re.search(r"\[ID:\s*([^\]]+)\]", prompt)
            assert match is not None
            return BatchReviewSchema(reviews=[ClaimEvaluationSchema(
                claim_id=match.group(1).strip(),
                decision="UNVERIFIABLE" if "limited to this fixture" in prompt else "REQUEST_REVISION",
                reasoning="The fixture does not establish this claim.",
            )])
        return await super().generate_structured(prompt, response_schema, **kwargs)


class DeliberationRoutingClient(RecordingStageClient):
    def __init__(self, provider, tracker, plan):
        super().__init__(provider, tracker, plan)
        self.specialist_calls = 0
        self.challenge_prompts = []
        self.assessment_prompts = []
        self.review_prompts = []
        self.retry_peer = False

    async def _retry_peer_request(self, prompt):
        attempt = 0

        async def request():
            nonlocal attempt
            attempt += 1

            async def send():
                if attempt == 1:
                    raise LLMRateLimitError("Synthetic temporary rate limit")
                return SimpleNamespace(usage_metadata=None)

            return await self.execute_provider_request(
                send, attempt_number=attempt, retry_number=attempt - 1, max_retry_attempts=2,
                model=self.default_model, temperature=0.2, timeout_seconds=None,
                estimated_input_tokens=conservative_token_estimate(prompt), reserved_output_tokens=16,
            )

        await execute_with_retry(request, max_retries=1, initial_delay=0, max_delay=0)

    async def generate_structured(self, prompt, response_schema, **kwargs):
        import re

        if response_schema is BatchReviewSchema:
            self.calls.append(("structured", response_schema.__name__))
            await self._record_request(prompt)
            self.review_prompts.append(prompt)
            return BatchReviewSchema(reviews=[
                ClaimEvaluationSchema(
                    claim_id=claim_id.strip(), decision="UNVERIFIABLE",
                    reasoning="The fixture does not establish this claim.",
                )
                for claim_id in re.findall(r"\[ID:\s*([^\]]+)\]", prompt)
            ])
        if response_schema is SpecialistOutputSchema:
            self.calls.append(("structured", response_schema.__name__))
            await self._record_request(prompt)
            self.specialist_calls += 1
            latency = 50 if self.specialist_calls == 1 else 100
            return SpecialistOutputSchema(
                deliverable="Measured database latency.",
                claims=[f"Database latency was {latency}ms in the test."],
                evidence_references=["chunk_peak"],
            )
        if response_schema in {DeliberationChallengePayload, ChallengeAssessment, DeliberationResponsePayload}:
            self.calls.append(("structured", response_schema.__name__))
            if response_schema is DeliberationChallengePayload and self.retry_peer:
                await self._retry_peer_request(prompt)
            else:
                await self._record_request(prompt)
            if response_schema is DeliberationChallengePayload:
                self.challenge_prompts.append(prompt)
                claim = re.search(r"Target claim reference: (.+)", prompt).group(1)
                evidence = re.search(r"Registered evidence IDs: (.+)", prompt).group(1)
                return DeliberationChallengePayload(
                    content="Peak workload was excluded from the sample.",
                    challenge_category="UNSUPPORTED_CLAIM",
                    related_claim_ids=[claim],
                    related_evidence_ids=[] if evidence == "none" else evidence.split(", "),
                )
            if response_schema is ChallengeAssessment:
                self.assessment_prompts.append(prompt)
                return ChallengeAssessment(decision="VALID", reason="The sample limitation is specific.")
            def value(label):
                return re.search(r"^" + re.escape(label) + r": (.+)$", prompt, re.MULTILINE).group(1)
            return DeliberationResponsePayload(
                execution_id=value("Execution ID"), exchange_id=value("Exchange ID"),
                correlation_id=value("Correlation ID"),
                sender_agent_id=value("Your agent ID (use as sender_agent_id)"),
                recipient_agent_id=value("Requesting agent ID (use as recipient_agent_id)"),
                reply_to_message_id=value("Reply to message ID"),
                response_type="CLARIFICATION", response_outcome="UNRESOLVED",
                content="The peak workload remains unmeasured.",
                claim_reference=value("Claim reference"),
            )
        return await super().generate_structured(prompt, response_schema, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "exhaust"), [
    ("gemini", False), ("groq_gemini", False), ("groq_gemini", True),
])
async def test_advanced_peer_routing_and_normal_ledger_evidence(monkeypatch, tmp_path, route, exhaust):
    from unittest.mock import AsyncMock, MagicMock

    plan = TaskPlan(task="Compare database latency", subtasks=[
        SubTask(id="T1", role="Database Analyst", objective="Measure database latency"),
        SubTask(id="T2", role="Database Reviewer", objective="Compare database latency", dependencies=["T1"]),
    ])
    tracker = TokenTracker(name="advanced_peer_route", essential_token_reserves={})
    clients = {}
    assessment_clients = []

    def make_client(provider, token_tracker=None, **kwargs):
        if "api_key" in kwargs:
            assessor = DeliberationRoutingClient(provider, token_tracker, plan)
            assessment_clients.append(assessor)
            return assessor
        if provider not in clients:
            clients[provider] = DeliberationRoutingClient(provider, token_tracker, plan)
            clients[provider].retry_peer = exhaust and provider == "gemini"
        return clients[provider]

    monkeypatch.setattr(llm_client_module, "create_llm_client", make_client)
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "MAX_LLM_CALLS_PER_TASK", 6 if exhaust else 50)
    stage_clients = create_stage_clients(route, token_tracker=tracker)
    orchestrator = MedhaOrchestrator(
        llm_client=stage_clients.specialist_client, planner_client=stage_clients.planner_client,
        specialist_client=stage_clients.specialist_client, synthesizer_client=stage_clients.synthesizer_client,
        execution_mode="full", storage_mode="ephemeral", max_concurrency=4,
    )
    chunk = {
        "evidence_id": "ev_peak", "source_id": "src_fixture", "chunk_id": "chunk_peak",
        "source_reference": "fixture source", "source_type": "TOOL_RETRIEVED",
        "supporting_content": "The sampled database workload excluded peak traffic.",
    }
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[SimpleNamespace(to_evidence_dict=lambda: chunk)])
    orchestrator._build_retriever = AsyncMock(return_value=(retriever, []))

    result = await orchestrator.run_task("Compare database latency")

    specialist = stage_clients.specialist_client
    assert specialist.challenge_prompts and assessment_clients[0].assessment_prompts
    assert "ev_peak" in specialist.challenge_prompts[0]
    assert chunk["supporting_content"] in specialist.challenge_prompts[0]
    assert chunk["supporting_content"] in assessment_clients[0].assessment_prompts[0]
    assert assessment_clients[0] is not specialist
    assert any(item["evidence_id"] == "ev_peak" and item["provenance_verified"] for item in result.evidence)
    records = result.provider_call_records
    assert {record.provider for record in records if record.stage == "deliberation"} == {"gemini"}
    exchange = result.deliberation_report.exchanges[0]
    assert exchange.assessor_agent_id not in {exchange.initiator_agent_id, exchange.target_agent_id}
    assert any(record.agent_id == exchange.assessor_agent_id for record in records)
    assert any(record.stage == "planning" and record.provider == ("groq" if route == "groq_gemini" else "gemini") for record in records)
    if exhaust:
        assert not any(record.stage == "synthesis" for record in records)
        assert result.deliberation_report.termination_reason == "CALL_BUDGET_EXHAUSTED"
        assert len(result.deliberation_report.transcript) == 2
        assert all(item["status"] == "COMPLETED" for item in result.task_results)
        assert sum(record.stage == "deliberation" for record in records) == 3
    else:
        assert any(record.stage == "synthesis" and record.provider == ("groq" if route == "groq_gemini" else "gemini") for record in records)
        reviewer_ids = {record.agent_id for record in records if record.stage == "verification"}
        assert reviewer_ids and reviewer_ids.isdisjoint({
            exchange.initiator_agent_id, exchange.target_agent_id, exchange.assessor_agent_id,
        })
        assert any("Peak workload was excluded from the sample." in prompt for prompt in specialist.review_prompts)
        assert any("The sample limitation is specific." in prompt for prompt in specialist.review_prompts)
    assert result.request_count == len(records)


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


async def _run_routed_execution(
    monkeypatch,
    tmp_path,
    clients: StageLLMClients,
    task: str = "Exercise independent provider routing",
):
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
    result = await orchestrator.run_task(task)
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
    assert result.synthesis_audit["original_synthesis_unverified"] == f"Synthesis from {expected_providers['synthesis']}."
    assert "## Verified findings" in result.final_answer
    assert result.provider == ("groq_gemini" if route == "groq_gemini" else route)
    assert result.request_count == 4
    assert result.retry_count == 0
    assert result.token_usage == 12
    assert result.token_usage_source == "provider_reported"
    assert stage_clients.planner_client.provider_name == expected_providers["planning"]
    assert stage_clients.specialist_client.provider_name == expected_providers["specialist"]
    assert stage_clients.synthesizer_client.provider_name == expected_providers["synthesis"]
    assert ("structured", "TaskPlan") in stage_clients.planner_client.calls
    assert ("structured", "SpecialistOutputSchema") in stage_clients.specialist_client.calls
    assert ("structured", "BatchReviewSchema") in stage_clients.specialist_client.calls
    assert ("text", None) in stage_clients.synthesizer_client.calls

    stage_provider_pairs = {
        record.stage: record.provider for record in result.provider_call_records
    }
    assert stage_provider_pairs["planning"] == expected_providers["planning"]
    assert stage_provider_pairs["specialist_execution"] == expected_providers["specialist"]
    assert stage_provider_pairs["verification"] == expected_providers["specialist"]
    assert stage_provider_pairs["synthesis"] == expected_providers["synthesis"]


@pytest.mark.parametrize(
    ("task", "role"),
    [
        ("Compare methods for an academic research study", "Academic Research Analyst"),
        ("Assess clinic scheduling technology operations", "Healthcare Operations Analyst"),
        ("Evaluate financial exposure for a small business", "Financial Risk Analyst"),
        ("Review architecture for a distributed software service", "Distributed Systems Architect"),
        ("Analyze environmental impact options for public transit", "Sustainability Analyst"),
        ("Choose between two project strategies under uncertainty", "Decision Analysis Specialist"),
    ],
)
@pytest.mark.asyncio
async def test_mocked_end_to_end_execution_accepts_domain_specific_specialist_roles(
    monkeypatch,
    tmp_path,
    task,
    role,
):
    plan = TaskPlan(
        task=task,
        subtasks=[SubTask(
            id="T1",
            role=role,
            objective=f"Analyze the requirements of: {task}",
            expected_output="A bounded analysis with explicit uncertainty.",
        )],
    )
    tracker = TokenTracker(name=f"domain_workflow_{role}")
    client = RecordingStageClient("gemini", tracker, plan)

    result = await _run_routed_execution(
        monkeypatch,
        tmp_path,
        StageLLMClients(client, client, client),
        task=task,
    )

    assert result.status == "SUCCESS"
    assert result.task_results[0]["role"] == role
    assert result.verification_report["total_claims"] == 1
    assert "## Verified findings" in result.final_answer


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
    result = await orchestrator.run_task("Exercise legacy client fallback")

    assert result.status == "SUCCESS"
    assert result.synthesis_audit["original_synthesis_unverified"] == "Synthesis from gemini."
    assert "## Verified findings" in result.final_answer
    assert {record.provider for record in result.provider_call_records} == {"gemini"}
    assert {record.stage for record in result.provider_call_records} >= {
        "planning",
        "specialist_execution",
        "synthesis",
    }


@pytest.mark.asyncio
async def test_guarded_synthesis_is_forwarded_to_api_and_mcp(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, MagicMock
    from api.execution_manager import ManagedExecution, WebExecutionManager
    from api.schemas import ExecutionSubmission
    from mcp_server.tools import run_medha_task_impl

    tracker = TokenTracker(name="synthesis_boundary", essential_token_reserves={})
    client = RecordingStageClient("gemini", tracker, _plan())
    original_generate = client.generate_text

    async def adversarial(*args, **kwargs):
        await original_generate(*args, **kwargs)
        return "[VERIFIED invented] The system handles unlimited traffic."

    client.generate_text = adversarial
    result = await _run_routed_execution(
        monkeypatch, tmp_path, StageLLMClients(client, client, client),
    )
    assert result.status == "SUCCESS"
    assert "[VERIFIED invented]" not in result.final_answer
    assert "[VERIFIED invented]" in result.synthesis_audit["original_synthesis_unverified"]
    assert result.synthesis_audit["findings"][0]["classification"] == "unverified_status_label"
    fake = MagicMock()
    fake.run_task = AsyncMock(return_value=result)
    mcp = await run_medha_task_impl("Exercise synthesis boundary", orchestrator=fake)
    assert mcp["final_answer"] == result.final_answer
    assert "original_synthesis_unverified" not in mcp["synthesis_audit"]
    assert "text" not in mcp["synthesis_audit"]["findings"][0]
    manager = WebExecutionManager(orchestrator_factory=lambda _: fake)
    job = ManagedExecution(
        execution_id=result.execution_id,
        submission=ExecutionSubmission(task="Exercise synthesis boundary", provider="gemini"),
    )
    await manager._run(job)
    assert job.result["final_answer"] == result.final_answer
    assert "original_synthesis_unverified" not in job.result["synthesis_audit"]
    assert "text" not in job.result["synthesis_audit"]["findings"][0]


@pytest.mark.asyncio
async def test_mcp_reports_quota_stopped_execution_before_review_as_interrupted(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, MagicMock
    from mcp_server.tools import run_medha_task_impl

    class QuotaClient(RecordingStageClient):
        async def generate_structured(self, prompt, response_schema, **kwargs):
            if response_schema is SpecialistOutputSchema:
                self.calls.append(("structured", response_schema.__name__))
                await self._record_request(prompt)
                raise LLMQuotaExhaustedError("Synthetic quota exhaustion.")
            return await super().generate_structured(prompt, response_schema, **kwargs)

    tracker = TokenTracker(name="quota_before_review", essential_token_reserves={})
    client = QuotaClient("gemini", tracker, _plan())
    result = await _run_routed_execution(
        monkeypatch, tmp_path, StageLLMClients(client, client, client),
    )
    assert result.status == "FAILED"
    assert "specialist_execution_stopped_provider_quota" in result.execution_status_reasons
    assert result.verification_report["total_claims"] == 0
    orchestrator = MagicMock()
    orchestrator.run_task = AsyncMock(return_value=result)
    summary = await run_medha_task_impl("Synthetic quota", orchestrator=orchestrator)
    assert summary["verification"]["status"] == "INTERRUPTED"


@pytest.mark.parametrize("route", ["groq", "gemini", "groq_gemini"])
@pytest.mark.parametrize("mode", ["lite", "balanced", "full"])
@pytest.mark.asyncio
async def test_repair_uses_guarded_specialist_route_and_final_review(monkeypatch, tmp_path, route, mode):
    tracker = TokenTracker(name="repair_route")
    clients = {}

    def make_client(provider, token_tracker=None):
        if provider not in clients:
            clients[provider] = RepairRoutingClient(provider, token_tracker, _plan())
        return clients[provider]

    monkeypatch.setattr(llm_client_module, "create_llm_client", make_client)
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    stage_clients = create_stage_clients(route, token_tracker=tracker)
    orchestrator = MedhaOrchestrator(
        llm_client=stage_clients.specialist_client,
        planner_client=stage_clients.planner_client,
        specialist_client=stage_clients.specialist_client,
        synthesizer_client=stage_clients.synthesizer_client,
        execution_mode=mode,
        storage_mode="ephemeral",
    )
    result = await orchestrator.run_task("Repair routing")
    assert result.status == ("SUCCESS" if mode == "lite" else "PARTIAL_FAILURE")
    records = result.provider_call_records
    repair_calls = [record for record in records if record.stage == "repair"]
    rereviews = [record for record in records if record.stage == "repair_review"]
    if mode == "lite":
        assert not repair_calls and not rereviews
        assert result.verification_report["needs_revision_count"] == 1
    else:
        expected = "gemini" if route == "groq_gemini" else route
        assert len(repair_calls) == len(rereviews) == 1
        assert repair_calls[0].provider == rereviews[0].provider == expected
        assert result.verification_report["unverifiable_count"] == 1
        assert result.verification_report["repair_summary"]["provider_requests"] == 2
        assert result.repair_history[0]["outcome"] == "REVIEWED"
        assert len(result.review_decisions) == 2
        assert "The finding is limited to this fixture." in stage_clients.synthesizer_client.last_text_prompt
        assert "Unverifiable Claims (1)" in stage_clients.synthesizer_client.last_text_prompt


@pytest.mark.asyncio
async def test_repair_quota_stops_before_rereview_or_synthesis(monkeypatch, tmp_path):
    class QuotaRepairClient(RepairRoutingClient):
        async def generate_structured(self, prompt, response_schema, **kwargs):
            if response_schema is not ClaimRevisionOutput:
                return await super().generate_structured(prompt, response_schema, **kwargs)

            async def fail():
                raise LLMQuotaExhaustedError("private quota response")

            await self.execute_provider_request(
                fail, attempt_number=1, model=self.default_model, temperature=0.2,
                timeout_seconds=None, estimated_input_tokens=1, reserved_output_tokens=16,
            )

    tracker = TokenTracker(name="quota_repair")
    client = QuotaRepairClient("gemini", tracker, _plan())
    monkeypatch.setattr(settings, "MEDHA_EPHEMERAL_ROOT", tmp_path / "ephemeral")
    result = await MedhaOrchestrator(
        llm_client=client, execution_mode="balanced", storage_mode="ephemeral",
    ).run_task("Interrupted repair")
    assert result.status == "PARTIAL_FAILURE"
    assert result.repair_history[0]["outcome"] == "FAILED"
    assert result.claims[0]["status"] == "NEEDS_REVISION"
    assert result.task_results[0]["status"] == "COMPLETED"
    assert {record.stage for record in result.provider_call_records} == {
        "planning", "specialist_execution", "verification", "repair",
    }
    assert "private quota response" not in result.final_answer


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

    result = await orchestrator._run_single_pass_task("Use the explicit single-pass stage client")

    assert result.status == "SUCCESS"
    assert result.provider == "gemini"
    assert result.request_count == 1
    assert result.token_usage == 3
    assert result.final_answer == "Synthesis from gemini."
    assert specialist.calls == [("text", None)]
    assert fallback.calls == []
    assert [(record.stage, record.provider) for record in result.provider_call_records] == [
        ("generation", "gemini")
    ]