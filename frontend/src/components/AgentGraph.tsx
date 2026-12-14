import { useMemo, useState } from "react";
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
  type NodeTypes,
} from "@xyflow/react";
import { StatusBadge } from "./StatusBadge";
import type { Subtask, TaskPlan, TaskResult } from "../types";

type AgentNodeData = {
  subtask: Subtask;
  status: string;
  duration?: number;
  selected: boolean;
};
type AgentNode = Node<AgentNodeData, "agent">;

function AgentCard({ data }: NodeProps<AgentNode>) {
  return (
    <div className={`agent-node ${data.selected ? "selected" : ""}`}>
      <Handle type="target" position={Position.Left} aria-hidden="true" />
      <div className="agent-node-top">
        <strong title={data.subtask.role}>{data.subtask.role}</strong>
        <StatusBadge status={data.status} />
      </div>
      <div className="mono">{data.subtask.id}{data.duration != null ? ` · ${data.duration.toFixed(2)}s` : ""}</div>
      <p>{data.subtask.objective}</p>
      <Handle type="source" position={Position.Right} aria-hidden="true" />
    </div>
  );
}

const nodeTypes: NodeTypes = { agent: AgentCard };

function deriveGraph(plan: TaskPlan, results: TaskResult[], selectedId: string | null) {
  const resultById = new Map(results.map((result) => [result.subtask_id, result]));
  const rank = new Map<string, number>();
  for (let pass = 0; pass < plan.subtasks.length; pass += 1) {
    for (const subtask of plan.subtasks) {
      const dependencyRanks = subtask.dependencies.map((id) => rank.get(id)).filter((value): value is number => value != null);
      rank.set(subtask.id, dependencyRanks.length ? Math.max(...dependencyRanks) + 1 : 0);
    }
  }
  const byRank = new Map<number, Subtask[]>();
  for (const subtask of plan.subtasks) {
    const level = rank.get(subtask.id) ?? 0;
    byRank.set(level, [...(byRank.get(level) ?? []), subtask]);
  }
  const rowById = new Map<string, number>();
  for (const subtasks of byRank.values()) subtasks.forEach((subtask, index) => rowById.set(subtask.id, index));

  const nodes: AgentNode[] = plan.subtasks.map((subtask) => {
    const result = resultById.get(subtask.id);
    return {
      id: subtask.id,
      type: "agent",
      position: { x: (rank.get(subtask.id) ?? 0) * 285, y: (rowById.get(subtask.id) ?? 0) * 130 },
      data: {
        subtask,
        status: result?.status ?? subtask.status ?? "PENDING",
        duration: result?.duration_seconds,
        selected: subtask.id === selectedId,
      },
    };
  });
  const edges: Edge[] = plan.subtasks.flatMap((subtask) =>
    subtask.dependencies
      .filter((dependency) => plan.subtasks.some((candidate) => candidate.id === dependency))
      .map((dependency) => ({
        id: `${dependency}-${subtask.id}`,
        source: dependency,
        target: subtask.id,
        animated: false,
        style: { stroke: "#5c6480", strokeWidth: 1.4 },
      })),
  );
  return { nodes, edges, resultById };
}

export function AgentGraph({ plan, results }: { plan: TaskPlan; results: TaskResult[] }) {
  const [selectedId, setSelectedId] = useState<string | null>(plan.subtasks[0]?.id ?? null);
  const graph = useMemo(() => deriveGraph(plan, results, selectedId), [plan, results, selectedId]);
  const selectedSubtask = plan.subtasks.find((subtask) => subtask.id === selectedId);
  const selectedResult = selectedId ? graph.resultById.get(selectedId) : undefined;

  if (!plan.subtasks.length) {
    return <div className="empty-state"><strong>No planned subtasks</strong><span>The execution did not return a task plan.</span></div>;
  }

  return (
    <div className="graph-shell">
      <div className="graph-canvas" aria-label="Task dependency graph">
        <ReactFlow
          nodes={graph.nodes}
          edges={graph.edges}
          nodeTypes={nodeTypes}
          onNodeClick={(_, node) => setSelectedId(node.id)}
          fitView
          fitViewOptions={{ padding: 0.18 }}
          minZoom={0.25}
          maxZoom={1.5}
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#30364a" gap={22} size={1} />
          <Controls showInteractive={false} />
          <MiniMap nodeColor={(node) => {
            const status = String((node.data as AgentNodeData).status).toUpperCase();
            return status === "COMPLETED" ? "#60bd9b" : status === "FAILED" ? "#d87585" : "#7770c6";
          }} maskColor="rgb(9 12 20 / 75%)" />
        </ReactFlow>
      </div>
      <aside className="node-detail" aria-live="polite">
        {selectedSubtask ? (
          <>
            <div className="mono">{selectedSubtask.id}</div>
            <h3>{selectedSubtask.role}</h3>
            <StatusBadge status={selectedResult?.status ?? selectedSubtask.status ?? "PENDING"} />
            <h4>Objective</h4><p>{selectedSubtask.objective || "Not supplied"}</p>
            <h4>Instructions</h4><p>{selectedSubtask.instructions || "Not supplied"}</p>
            <h4>Expected output</h4><p>{selectedSubtask.expected_output || "Not supplied"}</p>
            {selectedResult && <>
              <h4>Result</h4><p>{selectedResult.output || selectedResult.error || "No output returned"}</p>
              {selectedResult.findings?.length ? <><h4>Findings</h4><p>{selectedResult.findings.join("\n")}</p></> : null}
              {selectedResult.assumptions?.length ? <><h4>Assumptions</h4><p>{selectedResult.assumptions.join("\n")}</p></> : null}
              {selectedResult.unresolved_questions?.length ? <><h4>Open questions</h4><p>{selectedResult.unresolved_questions.join("\n")}</p></> : null}
            </>}
          </>
        ) : <p>Select a task node to inspect its details.</p>}
      </aside>
    </div>
  );
}
