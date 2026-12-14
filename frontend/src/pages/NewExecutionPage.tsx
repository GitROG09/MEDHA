import { FormEvent, useEffect, useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router-dom";
import { ArrowRight, LoaderCircle, Paperclip } from "lucide-react";
import { api } from "../api";
import type { WorkspaceContext } from "../components/AppShell";
import type { ExecutionProvider, SystemSettings } from "../types";

export default function NewExecutionPage() {
  const { systemSettings, backendConnected } = useOutletContext<WorkspaceContext>();
  const navigate = useNavigate();
  const configuredProviders = systemSettings?.providers.filter((provider) => provider.configured) ?? [];
  const combinedProviderAvailable = configuredProviders.some((item) => item.id === "groq")
    && configuredProviders.some((item) => item.id === "gemini");
  const initialProvider = systemSettings?.default_provider && configuredProviders.some((item) => item.id === systemSettings.default_provider)
    ? systemSettings.default_provider
    : configuredProviders[0]?.id ?? "groq";
  const [task, setTask] = useState("");
  const [provider, setProvider] = useState<ExecutionProvider>(initialProvider);
  const combinedSelected = provider === "groq_gemini";
  const [executionMode, setExecutionMode] = useState<SystemSettings["execution_mode"]>(
    systemSettings?.execution_mode ?? "balanced",
  );
  const [modeTouched, setModeTouched] = useState(false);
  const [specialistCount, setSpecialistCount] = useState(3);
  const specialistLimit = Math.max(1, systemSettings?.max_concurrency ?? 1);
  const modeSpecialistLimit = executionMode === "lite"
    ? 2
    : executionMode === "balanced" ? 3 : specialistLimit;
  const effectiveSpecialistLimit = Math.max(1, Math.min(specialistLimit, modeSpecialistLimit));
  const selectedSpecialistCount = Math.max(1, Math.min(specialistCount, effectiveSpecialistLimit));
  const [sources, setSources] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!systemSettings) return;
    if (!modeTouched) setExecutionMode(systemSettings.execution_mode);
    const available = systemSettings.providers.filter((item) => item.configured);
    const providerAvailable = provider === "groq_gemini"
      ? available.some((item) => item.id === "groq") && available.some((item) => item.id === "gemini")
      : available.some((item) => item.id === provider);
    if (!providerAvailable) {
      const defaultProvider = available.find((item) => item.id === systemSettings.default_provider) ?? available[0];
      if (defaultProvider) setProvider(defaultProvider.id);
    }
  }, [systemSettings, provider, modeTouched]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting) return;
    if (!task.trim()) {
      setError("Enter a task brief before submitting.");
      return;
    }
    if (task.length > 20_000) {
      setError("Task briefs are limited to 20,000 characters.");
      return;
    }
    if (!systemSettings || !backendConnected) {
      setError("The MEDHA API is unavailable. No execution was submitted.");
      return;
    }
    const providerConfigured = provider === "groq_gemini"
      ? combinedProviderAvailable
      : configuredProviders.some((item) => item.id === provider);
    if (!providerConfigured) {
      setError("Select a provider that is configured on the backend.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const accepted = await api.submit({
        task: task.trim(),
        provider,
        source_urls: sources.split(/\r?\n/).map((url) => url.trim()).filter(Boolean),
        ...(combinedSelected ? {
          max_specialists: selectedSpecialistCount,
          execution_mode: executionMode,
        } : {}),
      });
      navigate(`/executions/${encodeURIComponent(accepted.execution_id)}`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Execution submission failed.");
      setSubmitting(false);
    }
  }

  return (
    <>
      <div className="page-heading">
        <div><div className="eyebrow">TASK SUBMISSION</div><h2>Start an execution</h2><p>{combinedSelected ? "Groq plans the work; Gemini executes it through the orchestrated workflow." : "Describe the outcome and constraints. MEDHA will generate a direct answer from the selected provider."}</p></div>
      </div>
      {!systemSettings && <div className="form-note" style={{ marginBottom: 14 }}>Backend settings are loading or unavailable. Execution settings are not guessed.</div>}
      {systemSettings && configuredProviders.length === 0 && <div className="form-error" style={{ marginBottom: 14 }}>No supported provider is configured on the backend. Configure Groq or Gemini before submitting a task.</div>}
      <form className="panel" onSubmit={submit}>
        <div className="panel-header"><h3>Task brief</h3><span className="mono">{task.length.toLocaleString()} / 20,000</span></div>
        <div className="panel-body">
          <div className="form-grid">
            <div className="form-field full">
              <label htmlFor="task-brief">What should MEDHA work on?</label>
              <textarea id="task-brief" className="text-area" value={task} maxLength={20_000} onChange={(event) => setTask(event.target.value)} placeholder="Describe the task, context, desired outcome, and any constraints…" aria-describedby="task-guidance" />
              <small id="task-guidance">Input is checked against an estimated token budget of {systemSettings?.max_input_tokens_per_task ?? "Unavailable"}; exact usage comes from provider metadata when available.</small>
            </div>
            <div className="form-field">
              <label htmlFor="provider">Provider</label>
              <select id="provider" className="select-input" value={provider} onChange={(event) => setProvider(event.target.value as ExecutionProvider)} disabled={!configuredProviders.length}>
                {configuredProviders.map((item) => <option value={item.id} key={item.id}>{item.id === "groq" ? "Groq" : "Google Gemini"} · {item.model}</option>)}
                {combinedProviderAvailable && <option value="groq_gemini">Groq planning + Gemini execution</option>}
              </select>
              <small>{combinedSelected ? "Uses multiple provider requests for planning and execution. Both providers must be configured." : "Only providers with backend configuration are selectable. Credentials are never returned to the browser."}</small>
            </div>
              {combinedSelected && <div className="form-field">
                <label htmlFor="execution-mode">Execution mode</label>
                <select
                  id="execution-mode"
                  className="select-input"
                  value={executionMode}
                  onChange={(event) => {
                    setModeTouched(true);
                    setExecutionMode(event.target.value as SystemSettings["execution_mode"]);
                  }}
                >
                  <option value="lite">Lite</option>
                  <option value="balanced">Balanced</option>
                  <option value="full">Advanced</option>
                </select>
                <small>The selected mode sets specialist and orchestration limits.</small>
              </div>}
            {combinedSelected && <div className="form-field">
              <label htmlFor="max-specialists">Number of specialists</label>
              <input
                id="max-specialists"
                className="select-input"
                type="number"
                min={1}
                max={effectiveSpecialistLimit}
                step={1}
                value={selectedSpecialistCount}
                onChange={(event) => setSpecialistCount(Number(event.target.value))}
              />
              <small>The planner can create up to this many specialists; mode/backend limit: {effectiveSpecialistLimit}.</small>
            </div>}
            <div className="form-field full">
              <label htmlFor="source-urls"><span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}><Paperclip size={14} /> Approved source URLs</span></label>
              <textarea id="source-urls" className="text-area" style={{ minHeight: 75 }} value={sources} onChange={(event) => setSources(event.target.value)} placeholder="https://… (one credential-free HTTPS URL per line)" />
              <small>Each host must already be allowlisted in backend settings. Source retrieval can be unavailable if local embeddings are not installed.</small>
            </div>
          </div>
          {error && <div className="form-error" role="alert" style={{ marginTop: 16 }}>{error}</div>}
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12, marginTop: 20 }}>
            <span className="metric-note">Execution storage mode: {systemSettings?.storage_mode ?? "Unavailable"}.</span>
            <button type="submit" className="button-primary" disabled={submitting || !backendConnected || configuredProviders.length === 0}>
              {submitting ? <><LoaderCircle size={15} className="spin" /> Submitting…</> : <>Submit execution <ArrowRight size={15} /></>}
            </button>
          </div>
        </div>
      </form>
      <p className="metric-note" style={{ marginTop: 12 }}>A returned execution ID opens the live record. <Link className="inline-link" to="/executions">Browse history</Link></p>
    </>
  );
}
