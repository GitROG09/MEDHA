import { Link } from "react-router-dom";
import { ArrowUpRight } from "lucide-react";
import { StatusBadge } from "./StatusBadge";
import type { ExecutionSummary } from "../types";

function formatDuration(value?: number | null) {
  return value == null ? "Unavailable" : `${value.toFixed(2)} s`;
}

export function ExecutionTable({ items, emptyTitle = "No executions yet", emptyText = "Submit a task to create the first execution." }: {
  items: ExecutionSummary[];
  emptyTitle?: string;
  emptyText?: string;
}) {
  if (!items.length) {
    return <div className="empty-state"><strong>{emptyTitle}</strong><span>{emptyText}</span></div>;
  }
  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead><tr>
          <th>Execution</th><th>Status</th><th>Provider / calls</th><th>Duration</th><th>Tokens</th><th>Open</th>
        </tr></thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.execution_id}>
              <td>
                <Link className="task-cell" to={`/executions/${encodeURIComponent(item.execution_id)}`} title={item.task}>{item.task || "Task text unavailable"}</Link>
                <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 7, marginTop: 4 }}>
                  <span className="mono" style={{ color: "var(--subtle)" }}>{item.execution_id}</span>
                  {item.execution_kind === "baseline" && <span className="status-badge">SINGLE-AGENT BASELINE</span>}
                </div>
              </td>
              <td><StatusBadge status={item.status} /></td>
              <td>
                {item.provider ?? "Unavailable"}
                {item.request_count != null && <span className="metric-note">{` · ${item.request_count} requests`}</span>}
                {item.execution_kind === "multi_agent" && item.specialist_count != null && <span className="metric-note">{` · ${item.specialist_count} specialists`}</span>}
              </td>
              <td>{formatDuration(item.duration_seconds)}</td>
              <td>{item.token_usage == null ? "Unavailable" : <>{item.token_usage.toLocaleString()} <span className="metric-note">{item.token_usage_source ?? "source unavailable"}</span></>}</td>
              <td><Link className="icon-button" to={`/executions/${encodeURIComponent(item.execution_id)}`} aria-label={`Open execution ${item.execution_id}`}><ArrowUpRight size={15} /></Link></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
