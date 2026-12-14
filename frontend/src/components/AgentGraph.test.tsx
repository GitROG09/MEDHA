import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { AgentGraph } from "./AgentGraph";
import type { TaskPlan } from "../types";

const plan: TaskPlan = {
  task: "Map a novel compliance process",
  subtasks: [
    {
      id: "T-A",
      role: "Regional Compliance Mapper",
      objective: "Identify regional obligations",
      instructions: "Compare the supplied policies",
      expected_output: "An obligation matrix",
      dependencies: [],
      status: "PENDING",
    },
    {
      id: "T-B",
      role: "Operations Synthesizer",
      objective: "Combine the obligations",
      instructions: "Resolve overlaps",
      expected_output: "A final operating checklist",
      dependencies: ["T-A"],
      status: "COMPLETED",
    },
  ],
};

afterEach(cleanup);

describe("AgentGraph", () => {
  it("renders dynamic task roles and selected subtask details from the plan", async () => {
    render(<AgentGraph plan={plan} results={[]} />);

    expect(await screen.findAllByText("Regional Compliance Mapper")).toHaveLength(2);
    expect(screen.getAllByText("Identify regional obligations")).toHaveLength(2);
    expect(screen.getByText("Compare the supplied policies")).toBeInTheDocument();
    expect(screen.getByText("An obligation matrix")).toBeInTheDocument();
  });

  it("shows a truthful empty state when the task plan has no subtasks", () => {
    render(<AgentGraph plan={{ task: "No plan", subtasks: [] }} results={[]} />);
    expect(screen.getByText("No planned subtasks")).toBeInTheDocument();
  });
});
