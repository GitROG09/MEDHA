import { useEffect, useState } from "react";
import { Activity, BarChart3, CircleHelp } from "lucide-react";
import { api } from "../api";
import type { WorkspaceContext } from "../components/AppShell";
import { useOutletContext } from "react-router-dom";

export function BenchmarkPage() {
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.benchmark>> | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.benchmark().then(setResult).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : "Benchmark data unavailable."));
  }, []);
  return <>
    <div className="page-heading"><div><div className="eyebrow">MEASURED OUTCOMES</div><h2>Benchmark</h2><p>Only saved benchmark reports appear here. Opening this page never starts a benchmark run.</p></div></div>
    {error && <div className="error-panel" role="alert">{error}</div>}
    {!result && !error && <div className="loading-state"><Activity className="spin" size={17} /> Looking for saved reports…</div>}
    {result && !result.available && <div className="panel"><div className="empty-state"><CircleHelp size={20} /><strong>No benchmark report available</strong><span>{result.message || "No report has been saved. This view does not run benchmark experiments."}</span></div></div>}
    {result?.available && result.reports.map((item) => <section className="panel report-card" key={item.name} style={{ marginBottom: 14 }}><div className="panel-header"><h3>{item.name}</h3><span className="eyebrow">SAVED REPORT</span></div><pre className="markdown-body" style={{ maxHeight: 560, overflow: "auto", margin: 0, whiteSpace: "pre-wrap" }}>{JSON.stringify(item.report, null, 2)}</pre></section>)}
  </>;
}

export function SettingsPage() {
  const { systemSettings, systemError } = useOutletContext<WorkspaceContext>();
  if (!systemSettings) return <>{systemError ? <div className="error-panel" role="alert">Safe settings metadata is unavailable: {systemError}</div> : <div className="loading-state"><Activity className="spin" size={17} /> Loading backend settings…</div>}</>;
  return <>
    <div className="page-heading"><div><div className="eyebrow">BACKEND-AUTHORITATIVE</div><h2>Settings</h2><p>Read-only runtime metadata. Provider keys are never sent to or displayed by the frontend.</p></div></div>
    <div className="dashboard-grid">
      <section className="panel"><div className="panel-header"><h3>Execution configuration</h3></div><div className="panel-body settings-list">
        <div className="settings-row"><span>MEDHA version</span><strong>{systemSettings.version}</strong></div>
        <div className="settings-row"><span>Default provider</span><strong>{systemSettings.default_provider.toUpperCase()}</strong></div>
        <div className="settings-row"><span>Default task path</span><strong>Single pass</strong></div>
        <div className="settings-row"><span>Combined orchestration modes</span><strong>Lite · Balanced · Advanced</strong></div>
        <div className="settings-row"><span>Combined default mode</span><strong>{systemSettings.execution_mode === "full" ? "Advanced" : systemSettings.execution_mode}</strong></div>
        <div className="settings-row"><span>Specialist ceiling (combined mode)</span><strong>{systemSettings.max_concurrency}</strong></div>
        <div className="settings-row"><span>Execution timeout</span><strong>{systemSettings.execution_timeout_seconds} s</strong></div>
        <div className="settings-row"><span>Storage mode</span><strong>{systemSettings.storage_mode}</strong></div>
        <div className="settings-row"><span>Logging level</span><strong>{systemSettings.logging_level}</strong></div>
        <div className="settings-row"><span>Input token admission</span><strong>Estimated · {systemSettings.max_input_tokens_per_task}</strong></div>
        <div className="settings-row"><span>Maximum output tokens</span><strong>{systemSettings.max_output_tokens_per_call}</strong></div>
        <div className="settings-row"><span>Usage reporting</span><strong>{systemSettings.token_usage_available ? "Provider-reported or estimated fallback" : "Unavailable"}</strong></div>
      </div></section>
      <section className="panel"><div className="panel-header"><h3>Supported providers</h3><span className="eyebrow">NO LIVE PROBE</span></div><div className="panel-body">
        <p className="metric-note" style={{ lineHeight: 1.65, margin: "0 0 12px" }}>“Configured” reflects safe backend configuration metadata only. It does not claim that a provider is reachable or verified.</p>
        {systemSettings.providers.map((provider) => <div className="side-stat" key={provider.id} style={{ marginBottom: 9 }}><div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}><strong style={{ margin: 0 }}>{provider.id === "groq" ? "Groq" : "Google Gemini"}</strong><span className={`status-badge ${provider.configured ? "status-success" : "status-pending"}`}>{provider.configuration_status}</span></div><div className="settings-row"><span>Configured model</span><strong>{provider.model || "Unavailable"}</strong></div><div className="settings-row"><span>Verification state</span><strong>Not checked</strong></div></div>)}
      </div></section>
    </div>
  </>;
}
