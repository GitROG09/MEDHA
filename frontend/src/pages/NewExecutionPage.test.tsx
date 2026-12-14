import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Outlet, Route, Routes } from "react-router-dom";
import { api } from "../api";
import NewExecutionPage from "./NewExecutionPage";
import type { WorkspaceContext } from "../components/AppShell";
import type { SystemSettings } from "../types";

const baseSettings: SystemSettings = {
  version: "1.0.0",
  default_provider: "groq",
  execution_mode: "full",
  max_concurrency: 4,
  max_repair_iterations: 2,
  effective_repair_iterations: 0,
  execution_timeout_seconds: 180,
  max_input_tokens_per_task: 12000,
  max_output_tokens_per_call: 2048,
  storage_mode: "ephemeral",
  logging_level: "INFO",
  token_usage_available: true,
  providers: [
    { id: "groq", model: "groq-test-model", configured: true, configuration_status: "configured", verification_status: "not_checked" },
    { id: "gemini", model: "gemini-test-model", configured: true, configuration_status: "configured", verification_status: "not_checked" },
  ],
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function renderForm(systemSettings: SystemSettings) {
  const context: WorkspaceContext = {
    backendConnected: true,
    systemSettings,
    systemError: null,
    refreshSystem: () => undefined,
  };
  return render(
    <MemoryRouter>
      <Routes>
        <Route element={<Outlet context={context} />}>
          <Route path="/" element={<NewExecutionPage />} />
          <Route path="/executions/:executionId" element={<div>Execution accepted</div>} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
}

describe("NewExecutionPage provider selection", () => {
  it("submits the selected provider for direct generation", async () => {
    const submit = vi.spyOn(api, "submit").mockResolvedValue({ execution_id: "exec_gemini", status: "QUEUED" });
    renderForm(baseSettings);

    const providerSelect = screen.getByLabelText("Provider");
    expect(screen.queryByText("Advanced settings")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Execution mode")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Number of specialists")).not.toBeInTheDocument();
    fireEvent.change(providerSelect, { target: { value: "gemini" } });
    fireEvent.change(screen.getByLabelText("What should MEDHA work on?"), { target: { value: "Summarize the system design" } });
    fireEvent.click(screen.getByRole("button", { name: /Submit execution/ }));

    await waitFor(() => expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      provider: "gemini",
      task: "Summarize the system design",
    })));
    expect(submit.mock.calls[0][0]).not.toHaveProperty("max_specialists");
    expect(submit.mock.calls[0][0]).not.toHaveProperty("execution_mode");
    expect(submit.mock.calls[0][0]).not.toHaveProperty("max_concurrency");
    expect(submit.mock.calls[0][0]).not.toHaveProperty("max_repair_iterations");
    expect(submit.mock.calls[0][0]).not.toHaveProperty("timeout_seconds");
    expect(submit.mock.calls[0][0]).not.toHaveProperty("document_paths");
    expect(await screen.findByText("Execution accepted")).toBeInTheDocument();
  });

  it("offers and submits combined Groq planning with Gemini execution", async () => {
    const submit = vi.spyOn(api, "submit").mockResolvedValue({ execution_id: "exec_combined", status: "QUEUED" });
    renderForm(baseSettings);

    const providerSelect = screen.getByLabelText("Provider");
    expect(screen.getByRole("option", { name: "Groq planning + Gemini execution" })).toBeInTheDocument();
    fireEvent.change(providerSelect, { target: { value: "groq_gemini" } });
    expect(screen.getByText(/Groq plans the work; Gemini executes it/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Execution mode"), { target: { value: "lite" } });
    expect(screen.getByLabelText("Number of specialists")).toHaveAttribute("max", "2");
    fireEvent.change(screen.getByLabelText("Number of specialists"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("What should MEDHA work on?"), { target: { value: "Compare both model stages" } });
    fireEvent.click(screen.getByRole("button", { name: /Submit execution/ }));

    await waitFor(() => expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      provider: "groq_gemini",
      task: "Compare both model stages",
      max_specialists: 2,
      execution_mode: "lite",
    })));
    expect(await screen.findByText("Execution accepted")).toBeInTheDocument();
  });

  it("offers only providers configured on the backend", () => {
    const settings = {
      ...baseSettings,
      providers: [baseSettings.providers[0], { ...baseSettings.providers[1], configured: false, configuration_status: "missing" as const }],
    };
    renderForm(settings);
    expect(screen.queryByRole("option", { name: /Google Gemini/ })).not.toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Groq/ })).toBeInTheDocument();
  });
});
