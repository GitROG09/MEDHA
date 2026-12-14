import { useEffect, useMemo, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { Activity, CircleAlert, Clock3, Layers3, Plus, ShieldCheck } from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { api } from "../api";
import { ExecutionTable } from "../components/ExecutionTable";
import { StatusBadge } from "../components/StatusBadge";
import type { ExecutionPage, ExecutionStatus } from "../types";
import type { WorkspaceContext } from "../components/AppShell";

const chartColors: Record<string, string> = {
  SUCCESS: "#65c7a2",
  PARTIAL_FAILURE: "#deb563",
  FAILED: "#e17d8d",
  RUNNING: "#78a8f4",
  QUEUED: "#78829b",
  CANCELLED: "#a48cce",
};

function Metric({ label, value, note, icon: Icon }: { label: string; value: string; note: string; icon: typeof Activity }) {
  return <article className="metric-card"><div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}><span className="metric-label">{label}</span><Icon size={16} color="var(--subtle)" aria-hidden="true" /></div><div className="metric-value">{value}</div><div className="metric-note">{note}</div></article>;
}

export default function OverviewPage() {
  const { backendConnected } = useOutletContext<WorkspaceContext>();
  const [page, setPage] = useState<ExecutionPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    api.executions(new URLSearchParams({ limit: "100" }))
      .then((value) => { if (active) setPage(value); })
      .catch((cause: unknown) => { if (active) setError(cause instanceof Error ? cause.message : "Execution history unavailable."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  const items = page?.items ?? [];
  const completed = items.filter((item) => item.status === "SUCCESS").length;
  const failures = items.filter((item) => item.status === "FAILED" || item.status === "PARTIAL_FAILURE").length;
  const durations = items.map((item) => item.duration_seconds).filter((value): value is number => value != null);
  const avgDuration = durations.length ? `${(durations.reduce((sum, value) => sum + value, 0) / durations.length).toFixed(2)} s` : "Unavailable";
  const tokenDataAvailable = items.length > 0 && items.every((item) => item.token_usage != null);
  const tokenTotal = tokenDataAvailable ? items.reduce((sum, item) => sum + (item.token_usage ?? 0), 0).toLocaleString() : "Unavailable";
  const usageRecords = items.filter((item) => item.token_usage != null).length;
  const requestRecords = items.filter((item) => item.request_count != null);
  const requestTotal = requestRecords.length === items.length && items.length > 0
    ? String(requestRecords.reduce((sum, item) => sum + (item.request_count ?? 0), 0))
    : "Unavailable";
  const distribution = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of items) counts.set(item.status, (counts.get(item.status) ?? 0) + 1);
    return [...counts].map(([name, value]) => ({ name, value }));
  }, [items]);

  return (
    <>
      <div className="page-heading">
        <div><div className="eyebrow">SYSTEM OVERVIEW</div><h2>Execution intelligence</h2><p>Live workload and recorded outcomes from MEDHA. Metrics reflect the available execution history only.</p></div>
        <Link className="button-primary" to="/new"><Plus size={16} /> New execution</Link>
      </div>
      {error && !page && <div className="error-panel" role="alert">{error}</div>}
      {loading && !page ? <div className="loading-state"><Activity className="spin" size={17} /> Loading stored executions…</div> : null}
      {page && (
        <>
          <section className="metrics-grid" aria-label="Execution metrics">
            <Metric label="Total executions" value={String(page?.total ?? 0)} note="Records available to this workspace" icon={Layers3} />
            <Metric label="Completed" value={String(completed)} note="Successful recorded executions" icon={ShieldCheck} />
            <Metric label="Failed / partial" value={String(failures)} note="Failed or incomplete outcomes" icon={CircleAlert} />
            <Metric label="Average duration" value={avgDuration} note={`${durations.length} records include duration`} icon={Clock3} />
            <Metric label="Total tokens" value={tokenTotal} note={`${usageRecords} of ${items.length} records include usage data`} icon={Activity} />
            <Metric label="Provider requests" value={requestTotal} note={`${requestRecords.length} of ${items.length} records include request counts`} icon={Activity} />
          </section>
          {!backendConnected && <p className="form-note" style={{ marginTop: 14 }}>Backend connection is unavailable. Stored records shown here may be stale until it reconnects.</p>}
          <div className="dashboard-grid">
            <section className="panel">
              <div className="panel-header"><h3>Recent executions</h3><Link className="inline-link" to="/executions">View history</Link></div>
              {items.length ? <ExecutionTable items={items.slice(0, 6)} /> : <div className="empty-state"><Activity size={20} /><strong>No execution history</strong><span>MEDHA has no stored records to summarize yet. Start an execution to populate this view.</span><Link className="button-secondary" to="/new"><Plus size={14} /> Create execution</Link></div>}
            </section>
            <section className="panel">
              <div className="panel-header"><h3>Status distribution</h3><span className="eyebrow">RECORDED</span></div>
              {distribution.length ? (
                <div className="chart-wrap" role="img" aria-label="Execution counts by actual status">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={distribution} dataKey="value" nameKey="name" innerRadius={55} outerRadius={82} paddingAngle={3} stroke="none">
                        {distribution.map((entry) => <Cell key={entry.name} fill={chartColors[entry.name] ?? "#78829b"} />)}
                      </Pie>
                      <Tooltip contentStyle={{ background: "#1b2030", border: "1px solid #343b50", borderRadius: 6, color: "#e8eaf2" }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              ) : <div className="empty-state"><strong>No status data</strong><span>A chart will appear when real execution records exist.</span></div>}
              {distribution.length > 0 && <div style={{ display: "flex", flexWrap: "wrap", gap: 12, padding: "0 17px 16px" }}>
                {distribution.map((item) => <span key={item.name} className="metric-note" style={{ color: "#b7bed0" }}><span style={{ display: "inline-block", width: 7, height: 7, marginRight: 6, borderRadius: 8, background: chartColors[item.name] ?? "#78829b" }} />{item.name.replaceAll("_", " ")} · {item.value}</span>)}
              </div>}
            </section>
          </div>
          <section className="panel" style={{ marginTop: 14 }}>
            <div className="panel-header"><h3>Recent activity</h3><span className="eyebrow">EXECUTION RECORDS</span></div>
            {items.length ? <div className="timeline" style={{ padding: "17px 18px 4px" }}>
              {items.slice(0, 5).map((item) => <div className="timeline-item" key={item.execution_id}>
                <span className="timeline-dot" />
                <div className="timeline-content"><strong>{item.task || "Task text unavailable"}</strong><span className="timeline-time">{item.created_at ? new Date(item.created_at).toLocaleString() : "Timestamp unavailable"}</span><p><StatusBadge status={item.status as ExecutionStatus} /> <span className="mono">{item.execution_id}</span></p></div>
              </div>)}
            </div> : <div className="empty-state"><strong>No recent activity</strong><span>Activity appears only after real executions are recorded.</span></div>}
          </section>
        </>
      )}
    </>
  );
}
