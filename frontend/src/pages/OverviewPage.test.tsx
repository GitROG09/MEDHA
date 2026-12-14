import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter, Outlet, Route, Routes } from "react-router-dom";
import { api } from "../api";
import type { WorkspaceContext } from "../components/AppShell";
import type { ExecutionPage } from "../types";
import OverviewPage from "./OverviewPage";

const emptyPage: ExecutionPage = { items: [], total: 0, limit: 100, offset: 0 };
const context = {
  backendConnected: true,
  systemSettings: null,
  systemError: null,
  refreshSystem: () => undefined,
} satisfies WorkspaceContext;

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function renderOverview() {
  return render(
    <MemoryRouter>
      <Routes>
        <Route element={<Outlet context={context} />}>
          <Route path="/" element={<OverviewPage />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
}

describe("OverviewPage", () => {
  it("shows a truthful empty state when there are no execution records", async () => {
    vi.spyOn(api, "executions").mockResolvedValue(emptyPage);
    renderOverview();

    expect(await screen.findByText("No execution history")).toBeInTheDocument();
    expect(screen.getAllByText("Unavailable", { selector: ".metric-value" })).toHaveLength(3);
    expect(screen.getByText("No status data")).toBeInTheDocument();
  });

  it("surfaces backend errors instead of fabricating dashboard data", async () => {
    vi.spyOn(api, "executions").mockRejectedValue(new Error("API unavailable"));
    renderOverview();

    expect(await screen.findByRole("alert")).toHaveTextContent("API unavailable");
    expect(screen.queryByText("No execution history")).not.toBeInTheDocument();
  });

  it("does not report missing token or request data as zero", async () => {
    vi.spyOn(api, "executions").mockResolvedValue({
      items: [{
        execution_id: "exec_test",
        task: "An unreviewed task",
        status: "SUCCESS",
        token_usage: null,
        claim_support_rate: null,
        specialist_count: 1,
      }],
      total: 1,
      limit: 100,
      offset: 0,
    });
    renderOverview();

    expect(await screen.findAllByText("Unavailable", { selector: ".metric-value" })).toHaveLength(3);
    expect(screen.getByText("Provider requests")).toBeInTheDocument();
    expect(screen.getByText("0 of 1 records include request counts")).toBeInTheDocument();
    expect(screen.getAllByText("An unreviewed task")).toHaveLength(2);
  });
});
