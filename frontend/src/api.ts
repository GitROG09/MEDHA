import type {
  ExecutionModeValue,
  ExecutionProvider,
  ExecutionDetail,
  ExecutionPage,
  ExecutionSummary,
  SystemSettings,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) message = payload.detail;
    } catch {
      // Keep the status-only diagnostic when the server response is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<{ status: "ok"; version: string; providers: SystemSettings["providers"] }>("/api/health"),
  settings: () => request<SystemSettings>("/api/settings"),
  executions: (params: URLSearchParams = new URLSearchParams()) =>
    request<ExecutionPage>(`/api/executions?${params.toString()}`),
  execution: (id: string) => request<ExecutionDetail>(`/api/executions/${encodeURIComponent(id)}`),
  submit: (payload: {
    task: string;
    provider: ExecutionProvider;
    source_urls: string[];
    max_specialists?: number;
    execution_mode?: ExecutionModeValue;
  }) => request<{ execution_id: string; status: string }>("/api/executions", {
    method: "POST",
    body: JSON.stringify(payload),
  }),
  cancel: (id: string) => request<void>(`/api/executions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  benchmark: () => request<{ available: boolean; message?: string; reports: { name: string; report: Record<string, unknown> }[] }>("/api/benchmark"),
};
