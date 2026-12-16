import csv
import inspect
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from api.security import sanitize_payload
from benchmark.baseline import SingleAgentBaseline
from benchmark.medha_runner import MedhaBenchmarkRunner
from config import settings
from config.settings import BENCHMARK_DIR
from core.llm_client import create_llm_client
from models.execution_policy import get_execution_mode_profile
from utils.cost_policy import (
    ExecutionBudget,
    ProviderReadiness,
    evaluation_budget_scope,
    provider_readiness,
)


class PairedEvaluationRunner:
    """Run one explicitly selected baseline/MEDHA evaluation under one shared budget."""

    def __init__(
        self,
        *,
        dataset_path: Optional[Path] = None,
        output_root: Optional[Path] = None,
        baseline_runner: Optional[Any] = None,
        medha_runner: Optional[Any] = None,
    ) -> None:
        self.dataset_path = dataset_path or (BENCHMARK_DIR / "benchmark_dataset.json")
        self.output_root = output_root or (BENCHMARK_DIR / "runs")
        self.baseline_runner = baseline_runner
        self.medha_runner = medha_runner

    def preflight(
        self,
        *,
        task: Optional[str] = None,
        task_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Validate a paired evaluation without constructing clients or dispatching work."""
        errors: list[str] = []
        tasks: list[dict[str, str]] = []
        task_error: Optional[str] = None
        try:
            tasks = self._resolve_tasks(task=task, task_ids=task_ids)
        except (OSError, ValueError) as error:
            task_error = f"{type(error).__name__}: {error}"
            errors.append(f"Task selection failed: {task_error}")

        model = settings.GROQ_MODEL
        readiness = self._groq_readiness(model)
        if not readiness.ready:
            errors.append(readiness.message)

        try:
            budget = ExecutionBudget.for_evaluation()
        except ValueError as error:
            budget = None
            errors.append(f"Evaluation budget configuration failed: {error}")
        budget_valid = budget is not None and (
            budget.require_reported_usage
            and 1 <= budget.max_requests <= 16
            and 1 <= budget.max_total_tokens <= 12_000
        )
        if not budget_valid:
            errors.append(
                "Evaluation budget does not enforce the required maximum of "
                "16 requests and 12,000 total tokens."
            )

        profile = get_execution_mode_profile("lite")
        max_specialists = min(2, profile.max_specialists)
        max_concurrency = min(1, profile.specialist_concurrency_cap)
        lite_valid = (
            profile.mode.value == "lite"
            and 1 <= max_specialists <= 2
            and max_concurrency == 1
            and not profile.contract.deliberation_enabled
            and not profile.contract.repair_enabled
        )
        if not lite_valid:
            errors.append("MEDHA Lite does not satisfy the paired evaluation limits.")

        configuration_error = self._configuration_error(
            self.baseline_runner,
            self.medha_runner,
            model,
        )
        if configuration_error is not None:
            errors.append(configuration_error)
        if self.medha_runner is not None and getattr(
            self.medha_runner, "orchestrator", None
        ) is None:
            errors.append("MEDHA stage routing cannot be validated without its orchestrator.")

        baseline_target = self.baseline_runner or SingleAgentBaseline
        medha_target = self.medha_runner or MedhaBenchmarkRunner
        runners_accept_budget = (
            self._accepts_evaluation_budget(baseline_target)
            and self._accepts_evaluation_budget(medha_target)
        )
        shared_budget_contract = budget is not None and runners_accept_budget
        if not runners_accept_budget:
            errors.append("Both runners must accept the shared evaluation budget.")

        output_ok, output_message = self._validate_output_root()
        if not output_ok:
            errors.append(output_message)

        if self.medha_runner is None:
            stage_routing = {
                "planner": {"provider": "groq", "model": model},
                "specialist": {"provider": "groq", "model": model},
                "synthesizer": {"provider": "groq", "model": model},
            }
        else:
            stage_routing = self._stage_routing(self.medha_runner, model)

        return {
            "status": "PASS" if not errors else "FAIL",
            "preflight_only": True,
            "provider_requests_dispatched": 0,
            "provider_dispatch_attempted": False,
            "artifacts_created": False,
            "provider": "groq",
            "model": model,
            "readiness": readiness.as_dict(),
            "checks": {
                "provider_selected": settings.LLM_PROVIDER.strip().lower() == "groq",
                "credential_present": bool(settings.GROQ_API_KEY),
                "zero_cost_policy_enabled": settings.MEDHA_ZERO_COST_POLICY_ENABLED,
                "free_tier_confirmed": settings.MEDHA_GROQ_FREE_TIER_CONFIRMED,
                "model_allowlisted": model in settings.MEDHA_GROQ_FREE_MODELS,
                "task_selection": {
                    "passed": task_error is None,
                    "task_count": len(tasks),
                    "task_ids": [sanitize_payload(item["task_id"]) for item in tasks],
                },
                "shared_budget": {
                    "valid": budget_valid,
                    "instances_created": int(budget is not None),
                    "same_instance_passed_to_baseline_and_medha": shared_budget_contract,
                    "max_requests": budget.max_requests if budget is not None else None,
                    "max_total_tokens": budget.max_total_tokens if budget is not None else None,
                    "requires_provider_reported_usage": (
                        budget.require_reported_usage if budget is not None else False
                    ),
                },
                "medha_lite": {
                    "valid": lite_valid,
                    "execution_mode": profile.mode.value,
                    "max_specialists": max_specialists,
                    "max_concurrency": max_concurrency,
                    "max_repair_iterations": 0,
                },
                "stage_routing": stage_routing,
                "output_directory": {
                    "valid": output_ok,
                    "path": str(self.output_root),
                    "message": output_message,
                },
                "four_arm_benchmark": {
                    "separate": True,
                    "invoked": False,
                },
            },
            "errors": [sanitize_payload(error) for error in errors],
        }

    @staticmethod
    def _accepts_evaluation_budget(runner: Any) -> bool:
        run_method = getattr(runner, "run", None)
        if not callable(run_method):
            return False
        try:
            parameters = inspect.signature(run_method).parameters
        except (TypeError, ValueError):
            return False
        budget_parameter = parameters.get("evaluation_budget")
        return (
            budget_parameter is not None
            and budget_parameter.kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        ) or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )

    def _validate_output_root(self) -> tuple[bool, str]:
        root = Path(self.output_root)
        if root.exists():
            if not root.is_dir():
                return False, "The paired evaluation output path exists and is not a directory."
            writable_directory = root
        else:
            writable_directory = root.parent
            while not writable_directory.exists():
                parent = writable_directory.parent
                if parent == writable_directory:
                    return False, "No existing parent directory is available for paired outputs."
                writable_directory = parent
            if not writable_directory.is_dir():
                return False, "The paired evaluation output parent is not a directory."
        if not os.access(writable_directory, os.W_OK | os.X_OK):
            return False, "The paired evaluation output directory is not writable."
        return True, "Output directory is writable or can be created; preflight created nothing."

    @staticmethod
    def _stage_routing(medha_runner: Any, model: str) -> dict[str, Any]:
        orchestrator = getattr(medha_runner, "orchestrator", None)
        if orchestrator is None:
            return {}
        routing = {}
        for stage, client_attribute in (
            ("planner", "planner_client"),
            ("specialist", "specialist_client"),
            ("synthesizer", "synthesizer_client"),
        ):
            client = getattr(orchestrator, client_attribute, None)
            provider = getattr(
                client,
                "provider_name",
                client.__class__.__name__.removesuffix("Client").lower()
                if client is not None
                else "unconfigured",
            )
            routing[stage] = {
                "provider": provider,
                "model": getattr(client, "default_model", None),
                "matches_expected": provider == "groq"
                and getattr(client, "default_model", None) == model,
            }
        return routing

    async def run(
        self,
        *,
        task: Optional[str] = None,
        task_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        tasks = self._resolve_tasks(task=task, task_ids=task_ids)
        budget = ExecutionBudget.for_evaluation()
        timestamp = datetime.now(timezone.utc)
        experiment_id = (
            f"paired_{timestamp.strftime('%Y%m%dT%H%M%S_%fZ')}_{uuid.uuid4().hex[:8]}"
        )
        output_directory = self.output_root / experiment_id
        output_directory.mkdir(parents=True, exist_ok=False)

        model = settings.GROQ_MODEL
        readiness = self._groq_readiness(model)
        result: dict[str, Any] = {
            "experiment_id": experiment_id,
            "created_at": timestamp.isoformat(),
            "status": "BLOCKED",
            "exploratory": True,
            "statistically_significant": False,
            "factual_correctness": "NOT_EVALUATED",
            "evaluation_method": (
                "No model-as-judge or keyword scoring; independent manual review is required."
            ),
            "provider": "groq",
            "model": model,
            "readiness": readiness.as_dict(),
            "budget_limits": {
                "max_requests": budget.max_requests,
                "max_input_tokens": budget.max_input_tokens,
                "max_output_tokens_per_call": budget.max_output_tokens_per_call,
                "max_total_tokens": budget.max_total_tokens,
            },
            "tasks": [
                {
                    "task_id": item["task_id"],
                    "domain": item["domain"],
                    "prompt": sanitize_payload(item["prompt"]),
                    "baseline": self._not_run("Evaluation preflight did not pass."),
                    "medha": self._not_run("Evaluation preflight did not pass."),
                }
                for item in tasks
            ],
        }

        preflight_error = None
        if not readiness.ready:
            preflight_error = readiness.message
        else:
            try:
                baseline_runner, medha_runner = self._get_runners(model)
                preflight_error = self._configuration_error(
                    baseline_runner,
                    medha_runner,
                    model,
                )
            except Exception as error:
                preflight_error = f"Runner setup failed ({type(error).__name__})."

        if preflight_error is not None:
            result["readiness"]["readiness_message"] = preflight_error
            if readiness.ready:
                result["readiness"]["ready"] = False
                result["readiness"]["readiness_status"] = "evaluation_preflight_failed"
            for task_result in result["tasks"]:
                task_result["baseline"] = self._not_run(preflight_error)
                task_result["medha"] = self._not_run(preflight_error)
        else:
            result["status"] = "COMPLETED"
            async with evaluation_budget_scope(budget):
                halt_reason: Optional[str] = None
                for task_result, task_info in zip(result["tasks"], tasks):
                    for system, runner in (
                        ("baseline", baseline_runner),
                        ("medha", medha_runner),
                    ):
                        if halt_reason is not None:
                            task_result[system] = self._not_run(halt_reason)
                            continue

                        before = await budget.usage_snapshot()
                        try:
                            raw = await runner.run(
                                task_info["prompt"],
                                evaluation_budget=budget,
                            )
                        except Exception as error:
                            after = await budget.usage_snapshot()
                            task_result[system] = self._exception_result(
                                error,
                                before,
                                after,
                            )
                            halt_reason = (
                                f"{system.capitalize()} execution failed "
                                f"({type(error).__name__}); later runs were skipped."
                            )
                        else:
                            after = await budget.usage_snapshot()
                            task_result[system] = self._system_result(
                                system,
                                raw,
                                before,
                                after,
                            )
                            remaining_requests, remaining_tokens = await budget.remaining()
                            if after["stopped_reason"]:
                                halt_reason = after["stopped_reason"]
                            elif remaining_requests == 0 or remaining_tokens == 0:
                                halt_reason = "The shared evaluation budget is exhausted."
                            elif task_result[system]["status"] != "SUCCESS":
                                halt_reason = (
                                    f"{system.capitalize()} did not complete successfully; "
                                    "later runs were skipped."
                                )
                final_usage = await budget.usage_snapshot()
                result["budget_usage"] = final_usage
                if halt_reason is not None or any(
                    task_result[system]["status"] != "SUCCESS"
                    for task_result in result["tasks"]
                    for system in ("baseline", "medha")
                ):
                    result["status"] = "PARTIAL"

        if "budget_usage" not in result:
            result["budget_usage"] = await budget.usage_snapshot()
        result["artifact_paths"] = {
            "json": str(output_directory / "results.json"),
            "csv": str(output_directory / "results.csv"),
            "summary": str(output_directory / "evaluation_summary.md"),
        }
        self._write_artifacts(output_directory, result)
        return result

    def _resolve_tasks(
        self,
        *,
        task: Optional[str],
        task_ids: Optional[Sequence[str]],
    ) -> list[dict[str, str]]:
        if (task is None) == (task_ids is None):
            raise ValueError("Supply exactly one explicit task or a non-empty task_ids list.")
        if task is not None:
            if not task.strip():
                raise ValueError("The explicit evaluation task cannot be empty.")
            return [{"task_id": "explicit_task", "domain": "user supplied", "prompt": task}]
        if not task_ids:
            raise ValueError("task_ids must contain at least one task ID.")
        if any(not isinstance(task_id, str) or not task_id.strip() for task_id in task_ids):
            raise ValueError("Every selected task ID must be a non-empty string.")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("Selected task IDs must be unique.")
        if len(task_ids) > 2:
            raise ValueError("A paired evaluation may include at most two tasks.")

        with self.dataset_path.open("r", encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)
        by_id = {
            str(item.get("id")): item
            for item in dataset
            if isinstance(item, dict) and item.get("id") is not None
        }
        missing = [task_id for task_id in task_ids if task_id not in by_id]
        if missing:
            raise ValueError(f"Unknown benchmark task ID(s): {', '.join(missing)}")
        selected = []
        for task_id in task_ids:
            item = by_id[task_id]
            prompt = item.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Benchmark task {task_id} has no usable prompt.")
            selected.append({
                "task_id": task_id,
                "domain": str(item.get("domain") or "unspecified"),
                "prompt": prompt,
            })
        return selected

    @staticmethod
    def _groq_readiness(model: Optional[str]) -> ProviderReadiness:
        if settings.LLM_PROVIDER.strip().lower() != "groq":
            return ProviderReadiness(
                "groq",
                False,
                "groq_only_route_required",
                "Paired evaluation requires the configured provider to be Groq; no provider switch was made.",
            )
        return provider_readiness(
            "groq",
            model=model,
            api_key=settings.GROQ_API_KEY,
        )

    def _get_runners(self, model: str) -> tuple[Any, Any]:
        shared_client = None
        if self.baseline_runner is None or self.medha_runner is None:
            shared_client = create_llm_client(
                provider="groq",
                default_model=model,
            )
        baseline_runner = self.baseline_runner or SingleAgentBaseline(
            llm_client=shared_client,
            model=model,
        )
        profile = get_execution_mode_profile("lite")
        medha_runner = self.medha_runner or MedhaBenchmarkRunner(
            llm_client=shared_client,
            max_concurrency=min(1, profile.specialist_concurrency_cap),
            max_repair_iterations=0,
            execution_mode="lite",
            max_specialists=min(2, profile.max_specialists),
        )
        return baseline_runner, medha_runner

    @staticmethod
    def _configuration_error(
        baseline_runner: Optional[Any],
        medha_runner: Optional[Any],
        model: str,
    ) -> Optional[str]:
        configurations: dict[str, dict[str, Any]] = {}
        for name, runner in (("baseline", baseline_runner), ("MEDHA", medha_runner)):
            if runner is None:
                continue
            method = getattr(runner, "benchmark_configuration", None)
            configuration = method() if callable(method) else {}
            if not isinstance(configuration, dict):
                return f"{name} runner configuration is unavailable."
            if configuration.get("provider") != "groq" or configuration.get("model") != model:
                return f"{name} provider/model does not match the Groq evaluation configuration."
            configurations[name] = configuration

        if medha_runner is None:
            return None
        medha = configurations["MEDHA"]
        if (
            medha.get("execution_mode") != "lite"
            or not isinstance(medha.get("max_specialists"), int)
            or not 1 <= medha["max_specialists"] <= 2
            or not isinstance(medha.get("max_concurrency"), int)
            or not 1 <= medha["max_concurrency"] <= 1
            or medha.get("max_repair_iterations") != 0
        ):
            return "MEDHA runner does not satisfy the paired evaluation's Lite resource limits."

        orchestrator = getattr(medha_runner, "orchestrator", None)
        if orchestrator is not None:
            for stage in (
                "client",
                "planner_client",
                "specialist_client",
                "synthesizer_client",
            ):
                client = getattr(orchestrator, stage, None)
                if client is None:
                    return f"MEDHA {stage} is not configured for the paired Groq evaluation."
                provider = getattr(
                    client,
                    "provider_name",
                    client.__class__.__name__.removesuffix("Client").lower(),
                )
                if provider != "groq" or getattr(client, "default_model", None) != model:
                    return (
                        f"MEDHA {stage} provider/model does not match the paired "
                        "Groq evaluation configuration."
                    )
        profile = getattr(orchestrator, "execution_mode_profile", None)
        contract = getattr(profile, "contract", None)
        if (
            profile is None
            or getattr(getattr(profile, "mode", None), "value", None) != "lite"
            or contract is None
        ):
            return "MEDHA Lite execution contract is unavailable."
        if contract.deliberation_enabled or contract.repair_enabled:
            return "MEDHA Lite contract enables deliberation or repair unexpectedly."
        return None

    @staticmethod
    def _not_run(reason: str) -> dict[str, Any]:
        return {
            "status": "NOT_RUN",
            "answer": "",
            "error": sanitize_payload(reason),
            "verification": "NOT_AVAILABLE",
        }

    @staticmethod
    def _provider_calls(raw: Any) -> list[dict[str, Any]]:
        calls = []
        for call in getattr(raw, "provider_call_records", []) or []:
            calls.append({
                "provider": getattr(call, "provider", None),
                "model": getattr(call, "model", None),
                "stage": getattr(call, "stage", None),
                "status": str(getattr(getattr(call, "status", None), "value", getattr(call, "status", ""))),
                "attempt_number": getattr(call, "attempt_number", None),
                "retry_number": getattr(call, "retry_number", 0),
                "input_tokens": getattr(call, "input_tokens", None),
                "output_tokens": getattr(call, "output_tokens", None),
                "total_tokens": getattr(call, "total_tokens", None),
                "token_usage_source": getattr(call, "token_usage_source", "unavailable"),
                "sanitized_error": getattr(call, "sanitized_error", None),
            })
        return sanitize_payload(calls)

    @classmethod
    def _system_result(
        cls,
        system: str,
        raw: Any,
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> dict[str, Any]:
        if system == "baseline":
            answer = getattr(raw, "answer", "")
            success = getattr(raw, "success", False) is True and not getattr(raw, "error", None)
            status = "SUCCESS" if success and str(answer).strip() else "FAILED"
            verification: Any = "NOT_AVAILABLE"
            error = getattr(raw, "error", None)
            duration = getattr(raw, "duration_seconds", 0.0)
            extra: dict[str, Any] = {}
        else:
            answer = getattr(raw, "final_answer", "")
            status = str(getattr(getattr(raw, "status", None), "value", getattr(raw, "status", "UNKNOWN"))).upper()
            error = getattr(raw, "error", None)
            duration = getattr(raw, "duration_seconds", 0.0)
            verification = sanitize_payload(getattr(raw, "verification_report", {}))
            task_results = getattr(raw, "task_results", []) or []
            extra = {
                "specialist_count": len(getattr(raw, "generated_agents", []) or []),
                "completed_specialist_count": sum(
                    cls._result_status(item) == "COMPLETED"
                    for item in task_results
                ),
                "task_results": cls._json_safe(task_results),
                "claims": cls._json_safe(getattr(raw, "claims", []) or []),
                "evidence": cls._json_safe(getattr(raw, "evidence", []) or []),
                "unresolved_questions": sanitize_payload(
                    getattr(raw, "unresolved_questions", []) or []
                ),
            }
            if status not in {"SUCCESS", "PARTIAL_FAILURE", "FAILED", "CANCELLED", "INTERRUPTED"}:
                status = "UNKNOWN"

        return {
            "status": status,
            "answer": sanitize_payload(str(answer or "")),
            "error": sanitize_payload(str(error)) if error else None,
            "duration_seconds": float(duration or 0.0),
            "provider_request_count": max(0, after["requests"] - before["requests"]),
            "input_tokens": max(0, after["input_tokens"] - before["input_tokens"]),
            "total_tokens": max(0, after["total_tokens"] - before["total_tokens"]),
            "token_usage_source": cls._usage_source(cls._provider_calls(raw)),
            "retry_count": sum(
                int(call.get("retry_number") or 0) > 0
                for call in cls._provider_calls(raw)
            ),
            "provider_call_records": cls._provider_calls(raw),
            "verification": verification,
            "factual_correctness": "NOT_EVALUATED",
            **extra,
        }

    @staticmethod
    def _result_status(item: Any) -> str:
        value = item.get("status", "") if isinstance(item, dict) else getattr(item, "status", "")
        return str(getattr(value, "value", value)).upper()

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return cls._json_safe(value.model_dump(mode="json"))
        if isinstance(value, dict):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return sanitize_payload(value)
        if hasattr(value, "value"):
            return cls._json_safe(value.value)
        if hasattr(value, "isoformat"):
            return sanitize_payload(value.isoformat())
        return sanitize_payload(str(value))

    @staticmethod
    def _usage_source(calls: list[dict[str, Any]]) -> str:
        sources = {call.get("token_usage_source") for call in calls}
        if not sources or sources == {"unavailable"}:
            return "unavailable"
        if sources == {"provider_reported"}:
            return "provider_reported"
        if "provider_reported" in sources:
            return "partially_reported"
        return "estimated"

    @classmethod
    def _exception_result(
        cls,
        error: Exception,
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "status": "FAILED",
            "answer": "",
            "error": type(error).__name__,
            "duration_seconds": 0.0,
            "provider_request_count": max(0, after["requests"] - before["requests"]),
            "input_tokens": max(0, after["input_tokens"] - before["input_tokens"]),
            "total_tokens": max(0, after["total_tokens"] - before["total_tokens"]),
            "token_usage_source": "estimated",
            "retry_count": 0,
            "provider_call_records": [],
            "verification": "NOT_AVAILABLE",
            "factual_correctness": "NOT_EVALUATED",
        }

    @staticmethod
    def _write_artifacts(output_directory: Path, result: dict[str, Any]) -> None:
        safe_result = sanitize_payload(result)
        with (output_directory / "results.json").open("w", encoding="utf-8") as result_file:
            json.dump(safe_result, result_file, indent=2, ensure_ascii=False)

        csv_fields = (
            "task_id",
            "system",
            "status",
            "duration_seconds",
            "provider_request_count",
            "retry_count",
            "input_tokens",
            "total_tokens",
            "token_usage_source",
            "verification",
            "factual_correctness",
            "answer",
            "error",
        )
        with (output_directory / "results.csv").open(
            "w",
            encoding="utf-8",
            newline="",
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
            writer.writeheader()
            for task in result["tasks"]:
                for system in ("baseline", "medha"):
                    outcome = task[system]
                    verification = outcome.get("verification")
                    writer.writerow({
                        "task_id": task["task_id"],
                        "system": system.upper(),
                        "status": outcome["status"],
                        "duration_seconds": outcome.get("duration_seconds"),
                        "provider_request_count": outcome.get("provider_request_count", 0),
                        "retry_count": outcome.get("retry_count", 0),
                        "input_tokens": outcome.get("input_tokens"),
                        "total_tokens": outcome.get("total_tokens"),
                        "token_usage_source": outcome.get("token_usage_source", "unavailable"),
                        "verification": (
                            verification
                            if isinstance(verification, str)
                            else json.dumps(verification, ensure_ascii=False)
                        ),
                        "factual_correctness": outcome.get("factual_correctness", "NOT_EVALUATED"),
                        "answer": outcome.get("answer", ""),
                        "error": outcome.get("error"),
                    })

        lines = [
            "# Paired MEDHA Evaluation",
            "",
            "**Exploratory only; not statistically significant.**",
            "",
            "Factual correctness was not evaluated automatically. No model-as-judge or keyword matching was used; independent manual review is required.",
            "",
            f"- Status: {result['status']}",
            f"- Provider/model: {result['provider']} / {result['model']}",
            f"- Readiness: {result['readiness']['readiness_status']} — {result['readiness']['readiness_message']}",
            f"- Aggregate requests: {result['budget_usage']['requests']}/{result['budget_limits']['max_requests']}",
            f"- Aggregate reserved/reconciled tokens: {result['budget_usage']['total_tokens']}/{result['budget_limits']['max_total_tokens']}",
            f"- Budget stop reason: {result['budget_usage'].get('stopped_reason') or 'None'}",
            "",
            "## Task outcomes",
            "",
        ]
        for task in result["tasks"]:
            lines.extend([
                f"### {task['task_id']}",
                "",
                f"- Baseline: {task['baseline']['status']} "
                f"({task['baseline'].get('provider_request_count', 0)} requests)",
                f"- MEDHA: {task['medha']['status']} "
                f"({task['medha'].get('provider_request_count', 0)} requests)",
                "- Baseline verification: NOT AVAILABLE",
                "- Factual correctness: NOT EVALUATED",
                "",
            ])
        (output_directory / "evaluation_summary.md").write_text(
            "\n".join(lines),
            encoding="utf-8",
        )
