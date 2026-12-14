import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { Activity, CircleAlert, Copy, RotateCw, X } from "lucide-react";
import { api } from "../api";
import { StatusBadge } from "../components/StatusBadge";
import type { ExecutionDetail, ExecutionEvent } from "../types";

const AgentGraph = lazy(() => import("../components/AgentGraph").then((module) => ({ default: module.AgentGraph })));
const MarkdownReport = lazy(() => import("../components/MarkdownReport").then((module) => ({ default: module.MarkdownReport })));

const tabs = [
  ["overview", "Overview"],
  ["graph", "Agent graph"],
  ["results", "Agent results"],
  ["answer", "Final answer"],
] as const;

type TabId = (typeof tabs)[number][0];
const eventNames = [
  "execution_started", "planning_started", "planning_completed", "subtask_queued",
  "subtask_ready", "subtask_blocked", "agent_started", "agent_completed", "agent_failed",
  "synthesis_started",
  "synthesis_completed", "execution_completed", "execution_failed", "execution_cancelled",
];

function formatTimestamp(value?: string | null) {
  if (!value) return "Timestamp unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatExecutionMode(value?: string | null) {
  if (!value) return "Unavailable";
  return value === "full" ? "Advanced" : value[0].toUpperCase() + value.slice(1);
}

function unavailable(title: string, text: string) {
  return <div className="empty-state"><CircleAlert size={18} /><strong>{title}</strong><span>{text}</span></div>;
}

export default function ExecutionDetailPage() {
  const { executionId = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const rawTab = searchParams.get("tab") as TabId | null;
  const [detail, setDetail] = useState<ExecutionDetail | null>(null);
  const [events, setEvents] = useState<ExecutionEvent[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [streamState, setStreamState] = useState("Connecting to event stream");
  const [cancelError, setCancelError] = useState<string | null>(null);
  const seenSequences = useRef(new Set<number>());
  const visibleTabs = detail?.execution_kind === "single_pass"
    ? tabs.filter(([id]) => id === "overview" || id === "answer")
    : tabs;
  const activeTab: TabId = visibleTabs.some(([id]) => id === rawTab) ? rawTab! : "overview";

  const refresh = useCallback(async () => {
    const next = await api.execution(executionId);
    setDetail(next);
    if (Array.isArray(next.events)) {
      setEvents((current) => {
        const merged = new Map<number, ExecutionEvent>();
        for (const event of [...next.events!, ...current]) merged.set(event.sequence, event);
        seenSequences.current = new Set(merged.keys());
        return [...merged.values()].sort((left, right) => left.sequence - right.sequence);
      });
    }
    return next;
  }, [executionId]);

  useEffect(() => {
    let disposed = false;
    let stream: EventSource | null = null;
    const loadAndConnect = async () => {
      try {
        const initial = await api.execution(executionId);
        if (disposed) return;
        setDetail(initial);
        const initialEvents = Array.isArray(initial.events) ? initial.events : [];
        setEvents(initialEvents);
        seenSequences.current = new Set(initialEvents.map((event) => event.sequence));
        setLoadError(null);
        if (initial.source === "persisted") {
          setStreamState("Live events unavailable for persisted records");
          return;
        }
        stream = new EventSource(`/api/executions/${encodeURIComponent(executionId)}/events`);
        stream.onopen = () => setStreamState("Event stream connected");
        stream.onerror = () => setStreamState("Reconnecting to event stream");
        stream.addEventListener("snapshot", (raw) => {
          const event = raw as MessageEvent<string>;
          try {
            const snapshot = JSON.parse(event.data) as { status?: string; result_available?: boolean };
            setStreamState(snapshot.status && ["SUCCESS", "PARTIAL_FAILURE", "FAILED", "CANCELLED"].includes(snapshot.status)
              ? "Execution is terminal; state synchronized"
              : "State synchronized; listening for execution events");
            void refresh().catch(() => undefined);
            if (snapshot.result_available) stream?.close();
          } catch {
            setStreamState("Received an invalid state snapshot");
          }
        });
        for (const eventName of eventNames) {
          stream.addEventListener(eventName, (raw) => {
            const event = raw as MessageEvent<string>;
            try {
              const payload = JSON.parse(event.data) as ExecutionEvent;
              if (seenSequences.current.has(payload.sequence)) return;
              seenSequences.current.add(payload.sequence);
              setEvents((current) => [...current, payload].sort((left, right) => left.sequence - right.sequence));
              if (payload.event_type === "planning_completed" && Array.isArray(payload.details.subtasks)) {
                const subtasks = payload.details.subtasks as NonNullable<ExecutionDetail["task_plan"]>["subtasks"];
                setDetail((current) => current && !current.task_plan ? {
                  ...current,
                  task_plan: { task: current.task, subtasks },
                } : current);
              }
              if (payload.subtask_id && ["subtask_ready", "agent_started", "agent_completed", "agent_failed", "subtask_blocked"].includes(payload.event_type)) {
                const status = payload.event_type === "subtask_ready"
                  ? "READY"
                  : payload.event_type === "agent_started"
                    ? "IN_PROGRESS"
                    : String(payload.details.status ?? (payload.event_type === "agent_completed" ? "COMPLETED" : payload.event_type === "subtask_blocked" ? "BLOCKED" : "FAILED"));
                setDetail((current) => {
                  if (!current?.task_plan) return current;
                  return {
                    ...current,
                    task_plan: {
                      ...current.task_plan,
                      subtasks: current.task_plan.subtasks.map((subtask) =>
                        subtask.id === payload.subtask_id ? { ...subtask, status } : subtask,
                      ),
                    },
                  };
                });
              }
              if (["execution_completed", "execution_failed", "execution_cancelled"].includes(payload.event_type)) {
                setStreamState("Execution finished; refreshing authoritative result");
                void refresh().finally(() => stream?.close());
              }
            } catch {
              setStreamState("Received an invalid execution event");
            }
          });
        }
      } catch (cause) {
        if (!disposed) setLoadError(cause instanceof Error ? cause.message : "Execution record could not be loaded.");
      }
    };
    void loadAndConnect();
    return () => {
      disposed = true;
      stream?.close();
    };
  }, [executionId, refresh]);

  const results = detail?.task_results ?? [];

  async function cancelExecution() {
    setCancelError(null);
    try {
      await api.cancel(executionId);
      await refresh();
    } catch (cause) {
      setCancelError(cause instanceof Error ? cause.message : "Execution could not be cancelled.");
    }
  }

  function selectTab(tab: TabId) {
    setSearchParams(tab === "overview" ? {} : { tab });
  }

  function renderResults() {
    if (detail?.task_results == null) return unavailable("Specialist results unavailable", "This persisted record does not include complete specialist task results.");
    if (!results.length) return unavailable("No specialist results", "The execution record contains no specialist results.");
    return <div className="panel">{results.map((result) => <article className="message-card" key={result.subtask_id}>
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8 }}><strong style={{ color: "#e2e5ef", font: "600 12px Manrope, sans-serif" }}>{result.role}</strong><div style={{ display: "flex", gap: 7, alignItems: "center" }}><span className="mono">{result.subtask_id}</span><StatusBadge status={result.status} /></div></div>
      <p className="message-content">{result.output || result.error || "No output returned"}</p>
      {result.findings?.length ? <><h4>Findings</h4><ul className="result-list">{result.findings.map((finding, index) => <li key={`${result.subtask_id}-finding-${index}`}>{finding}</li>)}</ul></> : null}
      {result.assumptions?.length ? <><h4>Assumptions</h4><ul className="result-list">{result.assumptions.map((item, index) => <li key={`${result.subtask_id}-assumption-${index}`}>{item}</li>)}</ul></> : null}
      {result.unresolved_questions?.length ? <><h4>Unresolved questions</h4><ul className="result-list">{result.unresolved_questions.map((item, index) => <li key={`${result.subtask_id}-question-${index}`}>{item}</li>)}</ul></> : null}
    </article>)}</div>;
  }

  function renderFinalAnswer() {
    if (!detail?.final_answer) {
      return unavailable("Final answer not available", "The synthesis has not completed or this record does not contain its output.");
    }
    const assumptions = [...new Set([
      ...(detail.claims?.filter((claim) => claim.claim_kind === "ASSUMPTION").map((claim) => claim.claim_text) ?? []),
      ...results.flatMap((result) => result.assumptions ?? []),
    ])];
    const recommendations = detail.claims?.filter((claim) => claim.claim_kind === "RECOMMENDATION") ?? [];
    const questions = detail.unresolved_questions ?? [];
    return <>
      <div className="panel"><Suspense fallback={<div className="loading-state"><Activity className="spin" size={17} /> Loading report renderer…</div>}><MarkdownReport markdown={detail.final_answer} executionId={executionId} /></Suspense></div>
      <div className="dashboard-grid" style={{ marginTop: 14 }}>
        <section className="panel"><div className="panel-header"><h3>Assumptions</h3></div>
          {assumptions.length ? <div className="panel-body">{assumptions.map((item, index) => <p className="message-content" key={`assumption-${index}`}>{item}</p>)}</div> : unavailable("No assumptions recorded", "MEDHA did not return structured assumptions for this execution.")}
        </section>
        <section className="panel"><div className="panel-header"><h3>Recommendations</h3></div>
          {detail.claims == null ? unavailable("Recommendation data unavailable", "This record does not include structured claim kinds.") : recommendations.length ? <div className="panel-body">{recommendations.map((claim) => <p className="message-content" key={claim.claim_id}>{claim.claim_text}</p>)}</div> : unavailable("No structured recommendations", "The claim ledger contains no recommendation-kind claims.")}
        </section>
        <section className="panel"><div className="panel-header"><h3>Unresolved questions</h3></div>
          {questions.length ? <div className="panel-body">{questions.map((question, index) => <p className="message-content" key={`question-${index}`}>{question}</p>)}</div> : unavailable("No unresolved questions recorded", "MEDHA returned no open questions for this execution.")}
        </section>
      </div>
    </>;
  }

  function renderTab() {
    if (!detail) return null;
    if (activeTab === "graph") return detail.task_plan ? <Suspense fallback={<div className="loading-state"><Activity className="spin" size={17} /> Loading task graph…</div>}><AgentGraph plan={detail.task_plan} results={results} /></Suspense> : unavailable("Task plan not available yet", "The planner has not completed or this record does not expose a plan.");
    if (activeTab === "results") return renderResults();
    if (activeTab === "answer") return renderFinalAnswer();
    return <>
      {detail.task_plan ? <Suspense fallback={<div className="panel loading-state"><Activity className="spin" size={17} /> Loading task graph…</div>}><AgentGraph plan={detail.task_plan} results={results} /></Suspense> : <div className="panel">{detail.execution_kind === "single_pass" ? unavailable("No task plan", "Single-pass execution sends the task directly to the selected provider.") : detail.status === "QUEUED" || detail.status === "RUNNING" ? <div className="loading-state"><Activity className="spin" size={17} /> Waiting for planning to complete…</div> : unavailable("Task plan unavailable", "This execution record does not contain its original task plan.")}</div>}
      {detail.final_answer && <section className="panel" style={{ marginTop: 14 }}><div className="panel-header"><h3>Final synthesis</h3><button className="icon-button" onClick={() => selectTab("answer")} aria-label="Open final answer"><Copy size={15} /></button></div><div className="markdown-body"><p>{detail.final_answer.length > 420 ? `${detail.final_answer.slice(0, 420)}…` : detail.final_answer}</p><button className="button-secondary" onClick={() => selectTab("answer")}>Open full answer</button></div></section>}
    </>;
  }

  if (loadError) return <div className="error-panel" role="alert">{loadError} <Link className="inline-link" to="/executions">Return to history</Link></div>;
  if (!detail) return <div className="loading-state"><Activity className="spin" size={17} /> Loading execution…</div>;

  const terminal = ["SUCCESS", "PARTIAL_FAILURE", "FAILED", "CANCELLED"].includes(detail.status);
  const eventTimeline = events.length ? events : [];

  return (
    <>
      <div className="execution-top">
        <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 11 }}><StatusBadge status={detail.status} /><span className="execution-id">{detail.execution_id}</span><span className="metric-note">{detail.source === "persisted" ? "Persisted JSON record" : streamState}</span></div>
        <div style={{ display: "flex", gap: 8 }}>
          {detail.status === "QUEUED" || detail.status === "RUNNING" ? <button className="button-danger" onClick={() => void cancelExecution()}><X size={14} /> Cancel execution</button> : null}
          {terminal && <button className="button-secondary" onClick={() => void refresh()}><RotateCw size={14} /> Refresh</button>}
        </div>
      </div>
      {cancelError && <div className="form-error" role="alert" style={{ marginBottom: 12 }}>{cancelError}</div>}
      <div className="page-heading" style={{ marginBottom: 16 }}><div><div className="eyebrow">EXECUTION BRIEF</div><h2>{detail.task || "Task text unavailable"}</h2><p>{detail.created_at ? `Created ${formatTimestamp(detail.created_at)}` : "Creation time unavailable"}{detail.duration_seconds != null ? ` · ${detail.duration_seconds.toFixed(2)} seconds` : ""}</p></div></div>
      <div className="execution-tabs" role="tablist" aria-label="Execution detail sections">
        {visibleTabs.map(([id, label]) => <button key={id} role="tab" aria-selected={activeTab === id} className={`execution-tab ${activeTab === id ? "active" : ""}`} onClick={() => selectTab(id)}>{label}</button>)}
      </div>
      <div className="execution-layout">
        <section aria-label={`${visibleTabs.find(([id]) => id === activeTab)?.[1]} view`}>{renderTab()}</section>
        <aside className="execution-side" aria-label="Execution metrics">
          {detail.execution_kind === "multi_agent" && <div className="side-stat"><span>Execution mode</span><strong>{formatExecutionMode(detail.execution_mode)}</strong></div>}
          {detail.execution_kind === "multi_agent" && <div className="side-stat"><span>Specialists</span><strong>{detail.specialist_count ?? (detail.task_results ? detail.task_results.length : "Unavailable")}</strong></div>}
          <div className="side-stat"><span>Provider</span><strong>{detail.provider ?? "Unavailable"}</strong><span>{detail.model ?? "Model unavailable"}</span></div>
          <div className="side-stat"><span>Requests / retries</span><strong>{detail.request_count ?? "Unavailable"}</strong><span>{detail.retry_count == null ? "Retry count unavailable" : `${detail.retry_count} retries`}</span></div>
          <div className="side-stat"><span>Duration</span><strong>{detail.duration_seconds == null ? "Unavailable" : `${detail.duration_seconds.toFixed(2)} s`}</strong></div>
          <div className="side-stat"><span>Token usage</span><strong>{detail.token_usage == null ? "Unavailable" : detail.token_usage.toLocaleString()}</strong><span>{detail.token_usage_source ?? "source unavailable"}</span></div>
          <div className="side-stat"><span>Event stream</span><strong style={{ fontSize: 10 }}>{detail.source === "persisted" ? "Not available" : streamState}</strong></div>
          {detail.error && <div className="form-error">{detail.error}</div>}
        </aside>
      </div>
      <section className="panel" style={{ marginTop: 16 }}>
        <div className="panel-header"><h3>Execution timeline</h3><span className="eyebrow">{eventTimeline.length} captured events</span></div>
        {eventTimeline.length ? <div className="timeline" style={{ padding: "18px 18px 4px" }}>{eventTimeline.map((event) => <div className="timeline-item" key={event.event_id}>
          <span className="timeline-dot" />
          <div className="timeline-content"><strong>{event.event_type.replaceAll("_", " ")}</strong><span className="timeline-time">{formatTimestamp(event.timestamp)}</span><p>{event.subtask_id ? `${event.subtask_id} · ` : ""}{event.details.role ? String(event.details.role) : ""}{event.details.status ? ` · ${String(event.details.status)}` : ""}{event.details.error ? ` · ${String(event.details.error)}` : ""}</p></div>
        </div>)}</div> : unavailable("No captured event history", detail.source === "persisted" ? "This older persisted record predates structured event capture." : "No lifecycle events have been emitted yet.")}
      </section>
    </>
  );
}
