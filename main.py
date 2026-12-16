import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlsplit

from api.security import sanitize_payload
from benchmark.baseline import SingleAgentBaseline
from benchmark.evaluator import BenchmarkEvaluator
from config import settings
from config.settings import BENCHMARK_DIR, LLM_PROVIDER, validate_settings
from core.orchestrator import MedhaOrchestrator
from models.execution_policy import ExecutionMode
from storage.workspace import cleanup_stale_workspaces
from utils.privacy import storage_mode_context
from utils.logger import get_logger
from utils.retry import SAFE_PROVIDER_ERROR_CODES

logger = get_logger("main")

BANNER = """
======================================================================
                 MEDHA SINGLE-PASS
======================================================================
             Direct, token-budgeted LLM execution
======================================================================
"""

# PowerShell 5.1 decodes redirected native output with the OEM code page, garbling typographic Unicode.
_TYPOGRAPHIC_TO_ASCII = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2026": "...",
    "\u2264": "<=", "\u2265": ">=", "\u2192": "->", "\u2022": "*",
})


def _console_text(text: Any) -> str:
    return str(text or "").translate(_TYPOGRAPHIC_TO_ASCII)


def _safe_answer_for_console(text: Any) -> str:
    return _console_text(sanitize_payload(text))


_DIRECT_ANSWER_HEADING = re.compile(r"^#{1,6}\s*direct answer\s*:?\s*$", re.IGNORECASE)
_SAFE_DIAGNOSTIC_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_SAFE_REFERENCE_IDENTIFIER = re.compile(
    r"^(?:claim|ev|evidence|chunk|src|source|ref|msg|message|doc|file|benchmark)[_:.-]"
    r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
)
_SAFE_DIAGNOSTIC_STAGES = frozenset({
    "baseline",
    "claim_extraction",
    "deliberation",
    "general",
    "planning",
    "repair",
    "specialist",
    "specialist_execution",
    "synthesis",
    "verification",
})
_SENSITIVE_REFERENCE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)bearer\s+\S+"),
)


def _print_cancelled_partial_result(error: asyncio.CancelledError) -> None:
    partial_result = getattr(error, "partial_result", None)
    if not isinstance(partial_result, dict):
        print("\nExecution was cancelled before partial results could be recovered.")
        return
    print("\n" + _safe_answer_for_console(
        partial_result.get("final_answer", "Execution cancelled.")
    ))
    for result in partial_result.get("task_results", []):
        if not isinstance(result, dict):
            continue
        safe_result = sanitize_payload(result, max_length=4_000)
        status = _console_text(safe_result.get("status", "UNKNOWN"))
        print(
            f"\n--- Specialist task {status} "
            "(partial execution; synthesis/review may be incomplete) ---"
        )
        print(f"Subtask: {_console_text(safe_result.get('subtask_id', 'unknown'))}")
        if status == "COMPLETED":
            print(_console_text(safe_result.get("output", "")))
        elif safe_result.get("error"):
            print(_console_text(safe_result["error"]))


def _direct_answer(report: str) -> Optional[str]:
    """Return the body of the report's 'Direct Answer' section, or None if absent."""
    lines = (report or "").splitlines()
    for index, line in enumerate(lines):
        if _DIRECT_ANSWER_HEADING.match(line.strip()):
            body: List[str] = []
            for following in lines[index + 1:]:
                stripped = following.strip()
                if stripped.startswith("#") or stripped == "---":
                    break
                body.append(following.rstrip())
            text = "\n".join(body).strip()
            return text or None
    return None


def _answer_for_console(report: str, full: bool) -> str:
    if full:
        return _safe_answer_for_console(report)
    return _safe_answer_for_console(_direct_answer(report) or report)


def _safe_diagnostic_label(value: Any) -> str:
    text = str(value or "")
    return text if _SAFE_DIAGNOSTIC_LABEL.fullmatch(text) else "unknown"


def _safe_reference_identifier(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value or len(value) > 256 or any(char.isspace() for char in value):
        return None
    lowered = value.lower()
    if any(secret_marker in lowered for secret_marker in (
        "api_key", "apikey", "token=", "password", "secret", "bearer", "authorization",
    )):
        return None
    if any(pattern.search(value) for pattern in _SENSITIVE_REFERENCE_PATTERNS):
        return None
    if _SAFE_REFERENCE_IDENTIFIER.fullmatch(value):
        return value
    parsed = urlsplit(value)
    if (
        parsed.scheme in {"https", "local"}
        and not parsed.username
        and not parsed.password
        and not parsed.query
        and not parsed.fragment
        and (parsed.scheme == "local" or bool(parsed.hostname))
    ):
        return value
    return None


def _print_deliberation_diagnostics(summary: dict) -> None:
    reason = _safe_diagnostic_label(summary.get("termination_reason"))
    print(
        "Deliberation: "
        f"termination={reason}, claims_considered={summary.get('claims_considered', 0)}, "
        f"triggers={summary.get('trigger_count', 0)}, "
        f"suppressed={summary.get('suppressed_trigger_count', 0)}, "
        f"coalesced_duplicates={summary.get('coalesced_duplicate_trigger_count', 0)}, "
        f"challenges={summary.get('challenge_count', 0)}, "
        f"exchanges={summary.get('exchange_count', 0)}, "
        f"completed_exchanges={summary.get('completed_exchange_count', 0)}, "
        f"completed_rounds={summary.get('completed_round_count', 0)}, "
        f"messages={summary.get('total_messages', 0)}"
    )
    for round_record in summary.get("rounds", []):
        print(
            f"  Deliberation round {round_record.get('round_number', '?')}: "
            f"exchanges={round_record.get('exchange_count', 0)}, "
            f"messages={round_record.get('message_count', 0)}, "
            f"completed={'yes' if round_record.get('completed') else 'no'}, "
            f"termination={_safe_diagnostic_label(round_record.get('termination_reason'))}"
        )
    for exchange in summary.get("exchanges", []):
        print(
            f"  Deliberation exchange: round={exchange.get('round_number', '?')}, "
            f"type={_safe_diagnostic_label(exchange.get('trigger_type'))}, "
            f"claim_ref={_safe_diagnostic_label(exchange.get('claim_reference'))}, "
            f"related_claim_refs={','.join(filter(None, (_safe_diagnostic_label(ref) for ref in exchange.get('related_claim_references', [])))) or 'none'}, "
            f"source_refs={','.join(filter(None, (_safe_reference_identifier(ref) for ref in exchange.get('source_references', [])))) or 'redacted/none'}"
        )
        for attempt in exchange.get("attempts", []):
            code = attempt.get("provider_error_code")
            code = code if code in SAFE_PROVIDER_ERROR_CODES else "N/A"
            status_code = attempt.get("http_status_code")
            status_code = status_code if isinstance(status_code, int) and 100 <= status_code <= 599 else "N/A"
            print(
                f"    Deliberation attempt {attempt.get('attempt_number', '?')}: "
                f"retry={attempt.get('retry_number', 0)}/"
                f"{attempt.get('max_retry_attempts', '?')}, "
                f"status={_safe_diagnostic_label(attempt.get('status'))}, "
                f"exception={_safe_diagnostic_label(attempt.get('error_category'))}, "
                f"http_status={status_code}, provider_code={code}, "
                f"retry_classification={_safe_diagnostic_label(attempt.get('retry_classification'))}"
            )


def _print_execution_diagnostics(snapshot: dict) -> None:
    """Print payload-free telemetry before the execution workspace is cleaned up."""
    if snapshot.get("diagnostic_phase") == "after_cleanup":
        mode = _safe_diagnostic_label(snapshot.get("cleanup_mode"))
        verified = snapshot.get("cleanup_verified")
        removed = snapshot.get("cleanup_removed")
        print(
            f"Post-interruption cleanup: mode={mode}, "
            f"verified={'yes' if verified is True else 'no' if verified is False else 'unknown'}, "
            f"removed={'yes' if removed is True else 'no' if removed is False else 'unknown'}"
        )
        return
    print("\n--- Execution Diagnostics (before workspace cleanup) ---")
    print(f"Execution mode: {_safe_diagnostic_label(snapshot.get('execution_mode'))}")
    print(f"Pre-cleanup status: {_safe_diagnostic_label(snapshot.get('status'))}")
    reasons = [
        _safe_diagnostic_label(reason)
        for reason in snapshot.get("status_reasons", [])
        if _SAFE_DIAGNOSTIC_LABEL.fullmatch(str(reason or ""))
    ]
    print(f"Status reason(s): {', '.join(reasons) if reasons else 'none recorded'}")

    records = snapshot.get("provider_call_records") or []
    counts = {"SUCCEEDED": 0, "FAILED": 0, "TIMED_OUT": 0, "CANCELLED": 0, "IN_PROGRESS": 0}
    for record in records:
        status_value = getattr(record.status, "value", record.status)
        if status_value in counts:
            counts[status_value] += 1
    retry_count = sum(
        1 for record in records
        if isinstance(getattr(record, "retry_number", None), int) and record.retry_number > 0
    )
    dropped = snapshot.get("provider_call_records_dropped", 0)
    print(
        f"Provider calls: total={len(records)}, succeeded={counts['SUCCEEDED']}, "
        f"failed={counts['FAILED']}, timed_out={counts['TIMED_OUT']}, "
        f"cancelled={counts['CANCELLED']}, retried_attempts={retry_count}, "
        f"dropped_records={dropped}"
    )

    for record in records:
        status_value = getattr(record.status, "value", record.status)
        is_retry = isinstance(record.retry_number, int) and record.retry_number > 0
        if status_value == "SUCCEEDED" and not is_retry:
            continue
        exception_class = _safe_diagnostic_label(record.error_category) if record.error_category else "none"
        provider_code = (
            record.provider_error_code
            if record.provider_error_code in SAFE_PROVIDER_ERROR_CODES
            else "N/A"
        )
        status_code = record.http_status_code
        status_code_text = str(status_code) if isinstance(status_code, int) and 100 <= status_code <= 599 else "N/A"
        retry_limit = record.max_retry_attempts if isinstance(record.max_retry_attempts, int) else "?"
        retry_classification = _safe_diagnostic_label(record.retry_classification) if record.retry_classification else "N/A"
        stage = record.stage if record.stage in _SAFE_DIAGNOSTIC_STAGES else "unknown"
        print(
            f"  Provider attempt: stage={stage}, status={_safe_diagnostic_label(status_value)}, "
            f"attempt={record.attempt_number}, retry_attempt={record.retry_number + 1}/{retry_limit}, "
            f"exception={exception_class}, http_status={status_code_text}, "
            f"provider_code={provider_code}, retry_classification={retry_classification}"
        )
    deliberation = snapshot.get("deliberation")
    if deliberation is not None:
        _print_deliberation_diagnostics(deliberation)


def _format_rate(val: Any) -> str:
    """Format rate as percentage string, safely handling both fraction (0.0-1.0) and percentage (0.0-100.0)."""
    if val is None:
        return "N/A (no claims reviewed)"
    try:
        f = float(val or 0.0)
        pct = f * 100.0 if (0.0 < f <= 1.0) else f
        return f"{pct:.1f}%"
    except (ValueError, TypeError):
        return "N/A"


def _print_result_summary(result) -> None:
    print(f"Execution ID:          {result.execution_id}")
    print(f"Execution Status:      {result.status}")
    print(f"Provider / Model:      {result.provider} / {result.model or 'unknown'}")
    print(f"Duration:              {result.duration_seconds:.3f}s")
    print(f"Provider requests:     {result.request_count} ({result.retry_count} retries)")
    if result.token_usage is None:
        usage = "Unavailable"
    else:
        source = {
            "provider_reported": "provider-reported",
            "partially_reported": "partially reported",
            "estimated": "estimated",
        }.get(result.token_usage_source, "unknown source")
        usage = f"{result.token_usage} ({source})"
    print(f"Token usage:           {usage}")
    if result.error:
        print(f"Error:                 {result.error}")


async def run_interactive_session(
    full_report: bool = False,
    persistent: bool = False,
    execution_mode: Optional[str] = None,
):
    """Run interactive terminal session for MEDHA."""
    print(BANNER)
    try:
        validate_settings()
        print(f"[OK] Configuration and {LLM_PROVIDER.upper()} API credentials verified.")
    except Exception as e:
        print(f"[ERROR] Configuration error: {e}")
        sys.exit(1)

    storage_mode = "persistent" if persistent else settings.MEDHA_STORAGE_MODE
    orchestrator = MedhaOrchestrator(
        storage_mode=storage_mode,
        execution_mode=execution_mode,
    )

    while True:
        try:
            print("\nEnter your task (or type 'exit' to quit):")
            user_input = input("> ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("\nShutting down MEDHA AI. Goodbye!")
                break

            print("\nSending task to the configured provider...\n")
            result = await orchestrator.run_task(
                user_input,
                diagnostics_callback=_print_execution_diagnostics,
            )

            print("======================================================================")
            print("                           FINAL ANSWER                               ")
            print("======================================================================\n")
            print(_safe_answer_for_console(result.final_answer))
            print("\n======================================================================")
            print("                       EXECUTION SUMMARY                              ")
            print("======================================================================")
            _print_result_summary(result)

            print("======================================================================\n")

        except asyncio.CancelledError as cancellation:
            _print_cancelled_partial_result(cancellation)
            print("\nExecution stopped safely.")
            break
        except (KeyboardInterrupt, EOFError):
            print("\n\nOperation interrupted by user. Gracefully shutting down...")
            break
        except Exception as e:
            print(f"\n[ERROR] An error occurred: {e}")


async def run_single_task(
    task_text: str,
    full_report: bool = False,
    documents: Optional[List[str]] = None,
    source_urls: Optional[List[str]] = None,
    persistent: bool = False,
    execution_mode: Optional[str] = None,
):
    """Run a single task passed via command line."""
    validate_settings()
    storage_mode = "persistent" if persistent else settings.MEDHA_STORAGE_MODE
    orchestrator = MedhaOrchestrator(
        storage_mode=storage_mode,
        execution_mode=execution_mode,
    )
    print("Executing MEDHA task...\n")
    try:
        result = await orchestrator.run_task(
            task_text,
            documents=documents,
            source_urls=source_urls,
            storage_mode=storage_mode,
            diagnostics_callback=_print_execution_diagnostics,
        )
    except asyncio.CancelledError as cancellation:
        _print_cancelled_partial_result(cancellation)
        raise SystemExit(130) from None
    print(_safe_answer_for_console(result.final_answer))
    print("\n--- Summary ---")
    _print_result_summary(result)
    if not full_report and result.storage_mode == "persistent":
        print(f"Full report: logs/execution_{result.execution_id}.json (or rerun with --full)")
    elif not full_report:
        if result.cleanup_verified:
            print("Ephemeral Mode: workspace cleanup verified after result delivery.")
        else:
            print(f"Ephemeral Mode cleanup was not verified: {result.cleanup_error or 'unknown cleanup error'}")


async def run_benchmark_cli(
    max_cases: Optional[int] = None,
    repetitions: int = 1,
    experiment_id: Optional[str] = None,
    output_directory: Optional[Path] = None,
    persistent_authorized: bool = False,
):
    """Run the explicit four-arm benchmark experiment."""
    validate_settings()
    from config import settings

    if settings.VERIFICATION_MODE != "strict":
        print("Benchmark requires VERIFICATION_MODE=strict; set it in .env and rerun.")
        sys.exit(2)
    if not persistent_authorized:
        print("Benchmark exports require explicit persistence authorization; rerun with --persistent.")
        sys.exit(2)
    print("\nStarting MEDHA four-arm benchmark experiment...")
    evaluator = BenchmarkEvaluator()
    with storage_mode_context("persistent"):
        result = await evaluator.run_experiment(
            max_cases=max_cases,
            repetitions=repetitions,
            experiment_id=experiment_id,
            output_directory=output_directory,
        )
    print(json.dumps({
        "experiment_id": result.experiment.experiment_id,
        "aggregate_results": result.aggregate_results,
        "actual_experiment_cost": result.actual_experiment_cost,
        "exports": result.export_paths,
    }, indent=2))


async def run_paired_evaluation_cli(
    *,
    task: Optional[str] = None,
    task_ids: Optional[List[str]] = None,
    persistent_authorized: bool = False,
    dry_run: bool = False,
) -> None:
    """Run the opt-in paired baseline/MEDHA workflow without altering four-arm runs."""
    if dry_run:
        from benchmark.paired_evaluation import PairedEvaluationRunner

        runner = PairedEvaluationRunner()
        result = runner.preflight(task=task, task_ids=task_ids)
        print(json.dumps(result, indent=2))
        if result["status"] == "FAIL":
            sys.exit(2)
        return
    if not persistent_authorized:
        print("Paired evaluation artifacts require explicit persistence authorization; rerun with --persistent.")
        sys.exit(2)
    from benchmark.paired_evaluation import PairedEvaluationRunner

    runner = PairedEvaluationRunner()

    with storage_mode_context("persistent"):
        result = await runner.run(task=task, task_ids=task_ids)
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "readiness": result["readiness"],
        "budget_usage": result["budget_usage"],
        "artifact_paths": result["artifact_paths"],
    }, indent=2))
    if result["status"] == "BLOCKED":
        sys.exit(2)


def main():
    """CLI Entry point with flag parsing."""
    # Windows consoles default to cp1252, which cannot print many model-generated characters.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="MEDHA: Multi-agent execution with configurable provider routing"
    )
    parser.add_argument(
        "--task",
        "-t",
        type=str,
        help="Execute a specific task directly without entering interactive mode",
    )
    parser.add_argument(
        "--benchmark",
        "-b",
        action="store_true",
        help="Run the four-arm frozen-plan benchmark experiment",
    )
    parser.add_argument("--benchmark-cases", type=int, help="Limit the number of dataset cases")
    parser.add_argument("--benchmark-repetitions", type=int, default=1, help="Positive repetitions per case")
    parser.add_argument("--experiment-id", type=str, help="Safe explicit ID used in benchmark export filenames")
    parser.add_argument("--benchmark-output", type=Path, help="Output directory for experiment JSON and CSV")
    parser.add_argument(
        "--paired-evaluation",
        action="store_true",
        help="Run one explicitly selected baseline/MEDHA pair under a shared evaluation budget",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preflight a paired evaluation without creating artifacts or dispatching requests",
    )
    parser.add_argument("--paired-task", type=str, help="Explicit prompt for one paired evaluation task")
    parser.add_argument(
        "--paired-task-id",
        action="append",
        dest="paired_task_ids",
        help="Benchmark dataset task ID to include in a paired evaluation; may be repeated",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        help="Run a task through the single-agent baseline directly",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Start the MEDHA MCP server over stdio",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Deprecated compatibility flag; MEDHA always prints the generated answer",
    )
    parser.add_argument(
        "--persistent",
        action="store_true",
        help="Explicitly retain execution records (required for benchmark exports)",
    )
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in ExecutionMode],
        help="Execution policy for the multi-agent workflow (defaults to MEDHA_EXECUTION_MODE)",
    )
    parser.add_argument("--document", action="append", dest="documents", help="Local PDF/DOCX/text source; may be repeated")
    parser.add_argument("--source-url", action="append", dest="source_urls", help="Approved HTTPS source URL; may be repeated")

    args = parser.parse_args()

    if args.benchmark_repetitions < 1:
        parser.error("--benchmark-repetitions must be positive")
    if args.benchmark_cases is not None and args.benchmark_cases < 1:
        parser.error("--benchmark-cases must be positive when supplied")
    if args.experiment_id and (
        not args.experiment_id[0].isalnum()
        or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in args.experiment_id)
        or ".." in args.experiment_id
        or len(args.experiment_id) > 128
    ):
        parser.error("--experiment-id must be a safe filename component (letters, digits, dot, underscore, hyphen)")
    if args.benchmark_output is not None:
        if ".." in args.benchmark_output.parts:
            parser.error("--benchmark-output cannot contain parent-directory traversal")
        if not args.benchmark_output.is_absolute():
            args.benchmark_output = BENCHMARK_DIR / args.benchmark_output
        try:
            args.benchmark_output.resolve().relative_to(BENCHMARK_DIR.resolve())
        except ValueError:
            parser.error("--benchmark-output must remain inside the benchmark output directory")
    if not args.benchmark and any((args.benchmark_cases is not None, args.experiment_id, args.benchmark_output is not None, args.benchmark_repetitions != 1)):
        parser.error("benchmark options require --benchmark")
    paired_selection_supplied = args.paired_task is not None or args.paired_task_ids is not None
    if args.dry_run and not args.paired_evaluation:
        parser.error("--dry-run is only supported with --paired-evaluation")
    if args.paired_evaluation:
        if args.benchmark or args.baseline or args.mcp or args.task or args.documents or args.source_urls:
            parser.error("--paired-evaluation cannot be combined with other execution modes")
        if (args.paired_task is None) == (args.paired_task_ids is None):
            parser.error("Choose exactly one of --paired-task or --paired-task-id")
        if args.paired_task is not None and not args.paired_task.strip():
            parser.error("--paired-task cannot be empty")
        if args.paired_task_ids is not None and len(args.paired_task_ids) > 2:
            parser.error("--paired-evaluation accepts at most two task IDs")
        if args.dry_run and args.persistent:
            parser.error("--persistent is not needed or allowed for a no-artifact preflight")
        if not args.persistent and not args.dry_run:
            parser.error("--paired-evaluation requires --persistent to authorize artifact retention")
    elif paired_selection_supplied:
        parser.error("--paired-task and --paired-task-id require --paired-evaluation")
    if (args.documents or args.source_urls) and not args.task:
        parser.error("--document and --source-url require --task")
    if args.mcp and args.persistent:
        parser.error("For MCP Persistent Mode, set MEDHA_STORAGE_MODE=persistent before starting the server.")
    if args.mode and (args.mcp or args.benchmark or args.baseline or args.paired_evaluation):
        parser.error("--mode applies only to orchestrated task or interactive runs.")

    if not args.dry_run:
        startup_mode = "persistent" if args.persistent else settings.MEDHA_STORAGE_MODE
        cleanup_report = cleanup_stale_workspaces(startup_mode)
        if cleanup_report["failed"]:
            logger.warning("Startup cleanup could not remove %d expired execution workspace(s).", cleanup_report["failed"])

    if args.mcp:
        from mcp_server.server import main as mcp_main
        mcp_main()
    elif args.benchmark:
        asyncio.run(run_benchmark_cli(
            max_cases=args.benchmark_cases,
            repetitions=args.benchmark_repetitions,
            experiment_id=args.experiment_id,
            output_directory=args.benchmark_output,
            persistent_authorized=args.persistent,
        ))
    elif args.paired_evaluation:
        asyncio.run(run_paired_evaluation_cli(
            task=args.paired_task,
            task_ids=args.paired_task_ids,
            persistent_authorized=args.persistent,
            dry_run=args.dry_run,
        ))
    elif args.baseline:
        validate_settings()
        baseline = SingleAgentBaseline(storage_mode="persistent" if args.persistent else settings.MEDHA_STORAGE_MODE)
        res = asyncio.run(baseline.run(args.baseline))
        print("Single-agent baseline: independent verification was not performed.")
        print(_safe_answer_for_console(res.answer))
    elif args.task:
        asyncio.run(run_single_task(
            args.task,
            full_report=args.full,
            documents=args.documents,
            source_urls=args.source_urls,
            persistent=args.persistent,
            execution_mode=args.mode,
        ))
    else:
        asyncio.run(run_interactive_session(
            full_report=args.full,
            persistent=args.persistent,
            execution_mode=args.mode,
        ))


if __name__ == "__main__":
    main()
