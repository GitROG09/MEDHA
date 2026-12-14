from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import ui_app
from core.llm_client import StageLLMClients


def test_provider_selection_maps_to_one_provider_client():
    assert ui_app.PROVIDER_LABELS["groq"] == "Groq"
    assert ui_app.PROVIDER_LABELS["gemini"] == "Gemini"
    assert ui_app.PROVIDER_LABELS["groq_gemini"] == "Groq planning + Gemini execution"


def test_run_project_task_uses_orchestrator_with_ephemeral_sources(monkeypatch):
    selected_client = object()
    monkeypatch.setattr(
        ui_app,
        "create_pipeline_clients",
        Mock(return_value=StageLLMClients(selected_client, selected_client, selected_client)),
    )
    orchestrator = Mock()
    orchestrator.run_task = AsyncMock(
        return_value=SimpleNamespace(model_dump=lambda mode: {"execution_id": "exec-test"})
    )
    orchestrator_factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(ui_app, "MedhaOrchestrator", orchestrator_factory)

    class Upload:
        name = "../project-notes.md"

        @staticmethod
        def getvalue():
            return b"project notes"

    result = ui_app.run_project_task(
        task="Summarize the project notes",
        provider="gemini",
        uploads=[Upload()],
        source_urls=["https://example.com/brief"],
    )

    assert result["execution_id"] == "exec-test"
    assert result["provider"] == "gemini"
    assert result["execution_kind"] == "single_pass"
    orchestrator_factory.assert_called_once_with(
        llm_client=selected_client,
        storage_mode="ephemeral",
    )
    run_kwargs = orchestrator.run_task.await_args.kwargs
    assert run_kwargs["user_input"] == "Summarize the project notes"
    assert run_kwargs["storage_mode"] == "ephemeral"
    assert run_kwargs["source_urls"] == ["https://example.com/brief"]
    assert Path(run_kwargs["documents"][0]).name == "0_project-notes.md"
    assert run_kwargs["allowed_document_root"] not in (None, "")


def test_combined_provider_uses_planner_and_orchestrated_runner(monkeypatch):
    monkeypatch.setattr(ui_app.settings, "MAX_CONCURRENT_AGENTS", 4)
    planner_client = object()
    execution_client = object()
    monkeypatch.setattr(
        ui_app,
        "create_pipeline_clients",
        Mock(return_value=StageLLMClients(planner_client, execution_client, planner_client)),
    )
    orchestrator = Mock()
    orchestrator._run_legacy_orchestrated_task = AsyncMock(
        return_value=SimpleNamespace(model_dump=lambda mode: {"execution_id": "exec-combined"})
    )
    orchestrator.run_task = AsyncMock(side_effect=AssertionError("single-pass runner should not be used"))
    orchestrator_factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(ui_app, "MedhaOrchestrator", orchestrator_factory)

    result = ui_app.run_project_task(
        task="Run the combined provider route",
        provider="groq_gemini",
        uploads=[],
        source_urls=[],
        max_specialists=2,
        execution_mode="lite",
    )

    assert result["execution_kind"] == "multi_agent"
    assert result["execution_mode"] == "lite"
    orchestrator_factory.assert_called_once_with(
        llm_client=execution_client,
        planner_client=planner_client,
        specialist_client=execution_client,
        synthesizer_client=planner_client,
        storage_mode="ephemeral",
        max_concurrency=2,
        execution_mode="lite",
    )
    orchestrator._run_legacy_orchestrated_task.assert_awaited_once()
    orchestrator.run_task.assert_not_awaited()
