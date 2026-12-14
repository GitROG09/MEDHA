import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, Search } from "lucide-react";
import { api } from "../api";
import { ExecutionTable } from "../components/ExecutionTable";
import type { ExecutionPage } from "../types";

const PAGE_SIZE = 15;

export default function HistoryPage() {
  const [page, setPage] = useState<ExecutionPage | null>(null);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [sortBy, setSortBy] = useState("created_at");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (query.trim()) params.set("q", query.trim());
    if (status) params.set("status", status);
    params.set("sort_by", sortBy);
    params.set("sort_order", sortOrder);
    setLoading(true);
    api.executions(params)
      .then((value) => { if (active) { setPage(value); setError(null); } })
      .catch((cause: unknown) => { if (active) setError(cause instanceof Error ? cause.message : "Execution history unavailable."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [query, status, sortBy, sortOrder, offset]);

  function setFilter(action: () => void) {
    setOffset(0);
    action();
  }

  return (
    <>
      <div className="page-heading">
        <div><div className="eyebrow">RECORDED WORK</div><h2>Executions history</h2><p>Search and filter live-session results and available persistent JSON execution logs.</p></div>
        <Link className="button-primary" to="/new">New execution</Link>
      </div>
      <div className="filter-row">
        <label className="sr-only" htmlFor="history-search">Search executions</label>
        <div style={{ position: "relative", flex: "1 1 270px", maxWidth: 390 }}><Search size={15} style={{ position: "absolute", top: 13, left: 12, color: "var(--subtle)" }} /><input id="history-search" className="text-input" style={{ paddingLeft: 36 }} value={query} onChange={(event) => setFilter(() => setQuery(event.target.value))} placeholder="Search task or execution ID" /></div>
        <label className="sr-only" htmlFor="history-status">Filter by status</label>
        <select id="history-status" className="select-input" value={status} onChange={(event) => setFilter(() => setStatus(event.target.value))}>
          <option value="">All statuses</option><option value="RUNNING">Running</option><option value="QUEUED">Queued</option><option value="SUCCESS">Success</option><option value="PARTIAL_FAILURE">Partial failure</option><option value="FAILED">Failed</option><option value="CANCELLED">Cancelled</option>
        </select>
        <label className="sr-only" htmlFor="history-sort">Sort executions</label>
        <select id="history-sort" className="select-input" value={sortBy} onChange={(event) => setFilter(() => setSortBy(event.target.value))}>
          <option value="created_at">Start time</option><option value="status">Status</option><option value="duration_seconds">Duration</option><option value="task">Task</option>
        </select>
        <button className="button-secondary" onClick={() => setSortOrder((value) => value === "desc" ? "asc" : "desc")} aria-label={`Current order ${sortOrder}, toggle sort order`}>
          {sortOrder === "desc" ? "Descending" : "Ascending"}
        </button>
        <span className="metric-note">{page?.total ?? 0} records</span>
      </div>
      {error && <div className="error-panel" role="alert">{error}</div>}
      <section className="panel">
        {loading ? <div className="loading-state"><Activity className="spin" size={16} /> Loading execution records…</div> : <ExecutionTable items={page?.items ?? []} emptyTitle="No matching executions" emptyText="There are no stored records for this filter. No demo records are included." />}
        <div className="pagination">
          <span>{page ? `${Math.min(offset + 1, page.total)}–${Math.min(offset + (page?.items.length ?? 0), page.total)} of ${page.total}` : "History unavailable"}</span>
          <div className="pagination-actions">
            <button disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))} aria-label="Previous page">‹</button>
            <button disabled={!page || offset + PAGE_SIZE >= page.total || loading} onClick={() => setOffset(offset + PAGE_SIZE)} aria-label="Next page">›</button>
          </div>
        </div>
      </section>
    </>
  );
}
