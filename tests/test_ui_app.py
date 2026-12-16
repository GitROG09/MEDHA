from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import ui_app
from config import settings
from core.llm_client import StageLLMClients


def test_provider_selection_maps_to_one_provider_client():
    assert ui_app.PROVIDER_LABELS["groq"] == "Groq"
    assert ui_app.PROVIDER_LABELS["gemini"] == "Gemini"
    assert ui_app.PROVIDER_LABELS["groq_gemini"] == "Groq planning + Gemini execution"


def test_streamlit_readiness_uses_explicit_free_tier_policy(monkeypatch):
    monkeypatch.setattr(settings, "MEDHA_GROQ_FREE_TIER_CONFIRMED", False)

    ready, message = ui_app.provider_ready("groq")
    combined_ready, combined_message = ui_app.provider_ready("groq_gemini")

    assert ready is False
    assert "free-tier access has not been explicitly confirmed" in message
    assert combined_ready is False
    assert "groq:" in combined_message


def test_run_project_task_uses_orchestrator_with_ephemeral_sources(monkeypatch):
    monkeypatch.setattr(ui_app.settings, "MAX_CONCURRENT_AGENTS", 4)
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
        max_specialists=2,
        execution_mode="lite",
    )

    assert result["execution_id"] == "exec-test"
    assert result["provider"] == "gemini"
    assert result["execution_kind"] == "multi_agent"
    assert result["execution_mode"] == "lite"
    orchestrator_factory.assert_called_once_with(
        llm_client=selected_client,
        planner_client=selected_client,
        specialist_client=selected_client,
        synthesizer_client=selected_client,
        max_concurrency=4,
        max_specialists=2,
        execution_mode="lite",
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
    orchestrator.run_task = AsyncMock(
        return_value=SimpleNamespace(model_dump=lambda mode: {"execution_id": "exec-combined"})
    )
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
        max_concurrency=4,
        max_specialists=2,
        execution_mode="lite",
    )
    orchestrator.run_task.assert_awaited_once()


def test_run_project_task_preserves_cancelled_partial_results(monkeypatch):
    monkeypatch.setattr(ui_app.settings, "MAX_CONCURRENT_AGENTS", 1)
    monkeypatch.setattr(ui_app.settings, "MAX_SPECIALISTS_PER_EXECUTION", 3)
    cancellation = asyncio.CancelledError()
    cancellation.partial_result = {
        "execution_id": "exec-cancelled",
        "status": "CANCELLED",
        "final_answer": "Partial output",
        "task_results": [{"subtask_id": "T1", "status": "COMPLETED", "output": "Saved"}],
    }
    orchestrator = SimpleNamespace(run_task=AsyncMock(side_effect=cancellation))
    monkeypatch.setattr(
        ui_app,
        "create_pipeline_clients",
        Mock(return_value=StageLLMClients(object(), object(), object())),
    )
    monkeypatch.setattr(ui_app, "MedhaOrchestrator", Mock(return_value=orchestrator))

    result = ui_app.run_project_task("Task", "groq", [], [], max_specialists=2, execution_mode="balanced")

    assert result["status"] == "CANCELLED"
    assert result["execution_id"] == "exec-cancelled"
    assert result["task_results"][0]["output"] == "Saved"


def test_render_run_shows_partial_specialist_statuses_and_outputs(monkeypatch):
    st = Mock()
    st.expander.return_value.__enter__ = Mock(return_value=st)
    st.expander.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(ui_app, "st", st)

    ui_app.render_run({
        "execution_id": "exec-partial",
        "status": "CANCELLED",
        "execution_kind": "multi_agent",
        "task_results": [
            {"subtask_id": "T1", "status": "COMPLETED", "output": "Saved output"},
            {"subtask_id": "T2", "status": "CANCELLED"},
        ],
        "final_answer": "Execution stopped safely.",
    })

    writes = [str(call.args[0]) for call in st.write.call_args_list]
    markdown = [str(call.args[0]) for call in st.markdown.call_args_list]
    assert any("T1" in call and "COMPLETED" in call for call in writes)
    assert any("T2" in call and "CANCELLED" in call for call in writes)
    assert any("Saved output" in call for call in markdown)
