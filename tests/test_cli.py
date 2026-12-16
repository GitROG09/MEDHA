import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

import main
from core.orchestrator import MedhaResult


@pytest.mark.asyncio
async def test_cli_task_path_delegates_to_orchestrator_and_reports_verification(capsys, monkeypatch):
    monkeypatch.setattr(main, "validate_settings", Mock())
    result = MedhaResult(
        execution_id="exec_cli",
        task="Synthetic CLI task",
        final_answer="Verified findings. Bearer synthetic-cli-token",
        status="SUCCESS",
        provider="gemini",
        verification_report={"total_claims": 1, "accepted_claims": [{"claim_id": "c1"}]},
    )
    orchestrator = Mock()
    orchestrator.run_task = AsyncMock(return_value=result)
    factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(main, "MedhaOrchestrator", factory)

    await main.run_single_task(
        "Synthetic CLI task",
        execution_mode="balanced",
        source_urls=["https://example.invalid/fixture"],
    )

    factory.assert_called_once_with(
        storage_mode=main.settings.MEDHA_STORAGE_MODE,
        execution_mode="balanced",
    )
    kwargs = orchestrator.run_task.await_args.kwargs
    assert kwargs["source_urls"] == ["https://example.invalid/fixture"]
    assert kwargs["storage_mode"] == main.settings.MEDHA_STORAGE_MODE
    output = capsys.readouterr().out
    assert "Verified findings. Bearer [REDACTED]" in output
    assert "synthetic-cli-token" not in output
    assert "Execution Status:      SUCCESS" in output


@pytest.mark.asyncio
async def test_cli_cancellation_prints_partial_result_and_exits_130(capsys, monkeypatch):
    monkeypatch.setattr(main, "validate_settings", Mock())
    cancellation = asyncio.CancelledError()
    cancellation.partial_result = {
        "final_answer": "Completed specialist output is retained. Bearer synthetic-cancel-token",
        "task_results": [
            {"subtask_id": "T1", "status": "COMPLETED", "output": "Saved result"},
        ],
    }
    orchestrator = Mock()
    orchestrator.run_task = AsyncMock(side_effect=cancellation)
    monkeypatch.setattr(main, "MedhaOrchestrator", Mock(return_value=orchestrator))

    with pytest.raises(SystemExit) as error:
        await main.run_single_task("Cancel the CLI task")

    assert error.value.code == 130
    output = capsys.readouterr().out
    assert "Completed specialist output is retained. Bearer [REDACTED]" in output
    assert "synthetic-cancel-token" not in output
    assert "Saved result" in output
