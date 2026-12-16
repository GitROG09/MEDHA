import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.app import create_app
from api.execution_manager import WebExecutionManager
from api import persisted_records
from api.security import redact_text, sanitize_payload
from config import settings


def _result():
    return {
        "execution_id": "exec_placeholder",
        "task": "Summarize the source",
        "status": "SUCCESS",
        "duration_seconds": 0.3,
        "execution_mode": "balanced",
        "provider": "gemini",
        "model": "gemini-test",
        "request_count": 1,
        "retry_count": 0,
        "provider_call_records": [
            {"provider": "gemini", "retry_number": 0, "status": "SUCCEEDED"}
        ],
        "final_answer": "# Summary\n\nActual mocked answer.",
        "task_plan": {
            "task": "Plan",
            "subtasks": [
                {
                    "id": "T1",
                    "role": "Analyst",
                    "objective": "Summarize source",
                    "dependencies": [],
                    "status": "COMPLETED",
                }
            ],
        },
        "task_results": [
            {
                "subtask_id": "T1",
                "agent_id": "agent_mock",
                "role": "Analyst",
                "status": "COMPLETED",
                "duration_seconds": 0.2,
                "output": "Finding",
                "findings": ["Finding"],
                "assumptions": [],
                "unresolved_questions": [],
            }
        ],
        "generated_agents": [],
        "message_history": [
            {
                "message_id": "msg_mock",
                "sender_id": "agent_mock",
                "recipient_id": "ALL",
                "message_type": "FINDING",
                "subtask_id": "T1",
                "content": "Finding",
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
        ],
        "claims": [
            {"claim_id": "claim_mock", "claim_text": "Finding", "status": "UNREVIEWED"}
        ],
        "evidence": [],
        "review_decisions": [],
        "repair_history": [],
        "verification_report": {"total_claims": 1, "support_rate": None},
        "workflow_stages": [],
        "unresolved_questions": [],
        "error": None,
    }


def _client(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_AGENTS", 4)
    monkeypatch.setattr(settings, "MAX_SPECIALISTS_PER_EXECUTION", 3)

    class Orchestrator:
        async def run_task(self, **kwargs):
            kwargs["event_callback"]({
                "event_type": "planning_started",
                "execution_id": kwargs["execution_id"],
                "details": {"stage": "planning"},
            })
            result = _result()
            result["execution_id"] = kwargs["execution_id"]
            result["task"] = kwargs["user_input"]
            return SimpleNamespace(model_dump=lambda mode: result)

    manager = WebExecutionManager(orchestrator_factory=lambda submission: Orchestrator())
    app = create_app(manager=manager)
    return TestClient(app), manager


def test_persisted_summary_retains_verification_report():
    report = {"total_claims": 2, "unreviewed_count": 1}
    summary = persisted_records._summary({
        "execution_id": "exec_partial",
        "status": "CANCELLED",
        "metadata": {
            "task_results": [{"subtask_id": "T1", "status": "COMPLETED"}],
            "verification_report": report,
        },
    })

    assert summary["status"] == "CANCELLED"
    assert summary["task_results"] == [{"subtask_id": "T1", "status": "COMPLETED"}]
    assert summary["verification_report"] == report


def _wait_for_terminal(client, execution_id):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        response = client.get(f"/api/executions/{execution_id}/status")
        if response.status_code == 200 and response.json()["status"] == "SUCCESS":
            return response.json()
        time.sleep(0.01)
    raise AssertionError("Mocked execution did not reach a terminal state.")


def test_execution_endpoints_and_sse_use_actual_manager_records(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        response = client.post(
            "/api/executions",
            json={
                "task": "Summarize the source",
                "provider": "gemini",
                "execution_mode": "balanced",
                "max_specialists": 2,
            },
        )
        assert response.status_code == 202
        accepted = response.json()
        execution_id = accepted["execution_id"]
        assert accepted["status"] == "QUEUED"
        assert _wait_for_terminal(client, execution_id)["status"] == "SUCCESS"

        detail = client.get(f"/api/executions/{execution_id}").json()
        assert detail["task_plan"]["subtasks"][0]["dependencies"] == []
        assert detail["message_history"][0]["message_id"] == "msg_mock"
        assert detail["final_answer"].startswith("# Summary")

        page = client.get("/api/executions", params={"q": "summarize", "limit": 10}).json()
        assert page["total"] == 1
        assert page["items"][0]["execution_id"] == execution_id
        assert page["items"][0]["token_usage"] is None
        assert page["items"][0]["execution_kind"] == "multi_agent"
        assert page["items"][0]["specialist_count"] == 1
        assert page["items"][0]["provider"] == "gemini"
        assert page["items"][0]["request_count"] == 1

        verification = client.get(f"/api/executions/{execution_id}/verification").json()
        assert verification["available"] is True
        assert verification["claims"][0]["status"] == "UNREVIEWED"

        stream = client.get(
            f"/api/executions/{execution_id}/events",
            headers={"Last-Event-ID": "1"},
        )
        assert stream.status_code == 200
        assert 'event: snapshot' in stream.text
        assert 'event: planning_started' in stream.text
        assert 'id: 2' in stream.text


def test_health_and_settings_never_expose_provider_keys(monkeypatch):
    client, _ = _client(monkeypatch)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test_secret_value_123456789")
    with client:
        health = client.get("/api/health").json()
        configuration = client.get("/api/settings").json()

    assert health["status"] == "ok"
    assert health["providers"][0]["configuration_status"] == "configured"
    assert health["providers"][0]["verification_status"] == "not_checked"
    assert "gsk_test_secret" not in str(health)
    assert "gsk_test_secret" not in str(configuration)
    assert configuration["token_usage_available"] is True
    assert configuration["max_specialists_per_execution"] == 3
    assert configuration["max_concurrency"] == 4
    assert configuration["max_input_tokens_per_task"] > 0
    assert configuration["max_output_tokens_per_call"] > 0


def test_api_payload_redacts_generic_tokens():
    assert redact_text("request token=private-value") == "request token=[REDACTED]"
    assert sanitize_payload({"refresh_token": "private-value"}) == {"refresh_token": "[REDACTED]"}


def test_execution_request_rejects_empty_task_and_credentialed_source_urls(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        empty_task = client.post("/api/executions", json={"task": "   "})
        credential_url = client.post(
            "/api/executions",
            json={"task": "Read source", "source_urls": ["https://example.com/doc?token=secret"]},
        )

    assert empty_task.status_code == 422
    assert credential_url.status_code == 422
    assert "token=secret" not in credential_url.text


def test_execution_request_rejects_advanced_runtime_overrides(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        responses = [
            client.post("/api/executions", json={"task": "Backend concurrency", "max_concurrency": 2}),
            client.post("/api/executions", json={"task": "Backend repairs", "max_repair_iterations": 2}),
            client.post("/api/executions", json={"task": "Backend timeout", "timeout_seconds": 60}),
            client.post("/api/executions", json={"task": "Backend local documents", "document_paths": ["policy.pdf"]}),
        ]
    assert all(response.status_code == 422 for response in responses)


def test_history_sorting_uses_requested_field_and_order(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        for task in ("Sort-key-Zulu", "Sort-key-Alpha"):
            response = client.post("/api/executions", json={"task": task})
            assert response.status_code == 202
            _wait_for_terminal(client, response.json()["execution_id"])

        ascending = client.get(
            "/api/executions",
            params={"q": "Sort-key-", "sort_by": "task", "sort_order": "asc"},
        ).json()
        descending = client.get(
            "/api/executions",
            params={"q": "Sort-key-", "sort_by": "task", "sort_order": "desc"},
        ).json()

    assert [item["task"] for item in ascending["items"]] == ["Sort-key-Alpha", "Sort-key-Zulu"]
    assert [item["task"] for item in descending["items"]] == ["Sort-key-Zulu", "Sort-key-Alpha"]


def test_production_frontend_fallback_does_not_mask_unknown_api_routes(monkeypatch, tmp_path):
    frontend_dist = tmp_path / "frontend" / "dist"
    frontend_dist.mkdir(parents=True)
    (frontend_dist / "index.html").write_text("<main>MEDHA app shell</main>", encoding="utf-8")
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    client, _ = _client(monkeypatch)

    with client:
        app_route = client.get("/executions/exec_saved?tab=answer")
        unknown_api = client.get("/api/does-not-exist")

    assert app_route.status_code == 200
    assert "MEDHA app shell" in app_route.text
    assert unknown_api.status_code == 404


def test_persisted_baseline_is_labeled_and_specialist_count_is_unavailable(monkeypatch, tmp_path):
    record = {
        "execution_id": "baseline_example",
        "task_description": "A baseline task",
        "status": "SUCCESS",
        "agent_records": [],
        "metadata": {},
    }
    (tmp_path / "execution_baseline_example.json").write_text(
        __import__("json").dumps(record),
        encoding="utf-8",
    )
    monkeypatch.setattr(persisted_records, "LOGS_DIR", tmp_path)

    items = persisted_records.read_persisted_executions()

    assert items[0]["execution_kind"] == "baseline"
    assert items[0]["specialist_count"] is None


def test_persisted_execution_keeps_raw_audit_private(monkeypatch, tmp_path):
    record = {
        "execution_id": "exec_audit",
        "task_description": "A task",
        "status": "SUCCESS",
        "metadata": {"synthesis_audit": {
            "original_synthesis_unverified": "Unvalidated assertion.",
            "findings": [{"text": "Unvalidated assertion.", "classification": "unmapped"}],
        }},
    }
    path = tmp_path / "execution_exec_audit.json"
    path.write_text(__import__("json").dumps(record), encoding="utf-8")
    monkeypatch.setattr(persisted_records, "LOGS_DIR", tmp_path)
    result = persisted_records.find_persisted_execution("exec_audit")
    assert result["synthesis_audit"]["findings"] == [{"classification": "unmapped"}]
    assert "original_synthesis_unverified" not in result["synthesis_audit"]
    assert "Unvalidated assertion." in path.read_text(encoding="utf-8")


def test_persisted_cancelled_execution_retains_sanitized_partial_results(monkeypatch, tmp_path):
    record = {
        "execution_id": "exec_cancelled_partial",
        "task_description": "A cancelled task",
        "status": "CANCELLED",
        "metadata": {
            "final_answer": "Execution cancelled; partial output is unverified.",
            "task_results": [{
                "subtask_id": "T1",
                "status": "COMPLETED",
                "output": "Completed result with gsk_123456789012345678901234.",
            }],
            "verification_report": {
                "total_claims": 1,
                "unreviewed_count": 1,
            },
        },
    }
    (tmp_path / "execution_exec_cancelled_partial.json").write_text(
        __import__("json").dumps(record),
        encoding="utf-8",
    )
    monkeypatch.setattr(persisted_records, "LOGS_DIR", tmp_path)

    result = persisted_records.find_persisted_execution("exec_cancelled_partial")

    assert result["status"] == "CANCELLED"
    assert result["task_results"][0]["output"] == "Completed result with [REDACTED]."
    assert result["verification_report"] == {
        "total_claims": 1,
        "unreviewed_count": 1,
    }
    assert "task_results" not in result["unavailable_fields"]


def test_persisted_status_route_returns_only_available_fields(monkeypatch, tmp_path):
    record = {
        "execution_id": "exec_persisted_status",
        "task_description": "A persisted task",
        "status": "SUCCESS",
        "duration_seconds": 1.25,
        "agent_records": [],
        "metadata": {},
    }
    (tmp_path / "execution_exec_persisted_status.json").write_text(
        __import__("json").dumps(record),
        encoding="utf-8",
    )
    monkeypatch.setattr(persisted_records, "LOGS_DIR", tmp_path)
    client, _ = _client(monkeypatch)

    with client:
        response = client.get("/api/executions/exec_persisted_status/status")

    assert response.status_code == 200
    assert response.json()["source"] == "persisted"
    assert response.json()["status"] == "SUCCESS"
