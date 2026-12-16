import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import BENCHMARK_DIR, LOGS_DIR
from api.security import sanitize_payload


def _summary(record: Dict[str, Any]) -> Dict[str, Any]:
    metadata = record.get("metadata") or {}
    task_results = metadata.get("task_results")
    if not isinstance(task_results, list):
        task_results = None
    execution_mode = metadata.get("execution_mode")
    execution_kind = (
        "baseline"
        if str(record.get("execution_id", "")).startswith("baseline_")
        else "single_pass" if execution_mode == "single_pass" else "multi_agent"
    )
    return {
        "execution_id": record.get("execution_id", ""),
        "task": record.get("task_description", ""),
        "status": record.get("status", "UNKNOWN"),
        "created_at": record.get("start_time"),
        "started_at": record.get("start_time"),
        "finished_at": record.get("end_time"),
        "duration_seconds": record.get("duration_seconds"),
        "specialist_count": (
            None
            if execution_kind in {"baseline", "single_pass"}
            else len(record.get("agent_records") or [])
        ),
        "provider": metadata.get("provider"),
        "model": metadata.get("model"),
        "execution_mode": execution_mode,
        "request_count": metadata.get("request_count"),
        "retry_count": metadata.get("retry_count"),
        "claim_support_rate": None,
        "token_usage": metadata.get("token_usage"),
        "token_usage_source": metadata.get("token_usage_source", "unavailable"),
        "source": "persisted",
        "execution_kind": execution_kind,
        "unavailable_fields": (
            ["claims", "evidence", "review_decisions", "repair_history"]
            + (["task_results"] if task_results is None else [])
            + (["token_usage"] if metadata.get("token_usage") is None else [])
        ),
        "final_answer": metadata.get("final_answer"),
        "synthesis_audit": metadata.get("synthesis_audit"),
        "task_plan": metadata.get("task_plan"),
        "generated_agents": record.get("agent_records") or [],
        "message_history": record.get("message_records") or [],
        "workflow_stages": [],
        "verification_report": metadata.get("verification_report"),
        "claims": None,
        "evidence": None,
        "review_decisions": None,
        "repair_history": None,
        "task_results": task_results,
        "events": [],
    }


def read_persisted_executions(
    limit: int = 100,
    query: Optional[str] = None,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    records = []
    for path in LOGS_DIR.glob("execution_*.json"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        summary = _summary(record)
        records.append(summary)

    normalized_status = status.upper() if status else None
    normalized_query = query.casefold() if query else None
    if normalized_status:
        records = [item for item in records if item["status"].upper() == normalized_status]
    if normalized_query:
        records = [
            item for item in records
            if normalized_query in item["task"].casefold()
            or normalized_query in item["execution_id"].casefold()
        ]
    records.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return [sanitize_payload(item) for item in records[:limit]]


def find_persisted_execution(execution_id: str) -> Optional[Dict[str, Any]]:
    path = LOGS_DIR / f"execution_{execution_id}.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return sanitize_payload(_summary(record))


def available_benchmark_reports() -> Dict[str, Any]:
    candidates = []
    for pattern in ("*report*.json", "experiment_*.json", "four_arm_*.json"):
        candidates.extend(BENCHMARK_DIR.glob(pattern))
    reports = []
    for path in sorted(set(candidates), key=lambda item: item.stat().st_mtime, reverse=True):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        reports.append({"name": path.name, "report": sanitize_payload(payload)})
    if not reports:
        return {"available": False, "reports": [], "message": "No benchmark report files are available."}
    return {"available": True, "reports": reports}
