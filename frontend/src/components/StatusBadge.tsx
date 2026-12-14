import { Circle, CircleCheck, CircleDashed, CircleX, LoaderCircle } from "lucide-react";
import type { ExecutionStatus } from "../types";

const statusIcons = {
  SUCCESS: CircleCheck,
  PARTIAL_FAILURE: CircleDashed,
  FAILED: CircleX,
  CANCELLED: CircleX,
  RUNNING: LoaderCircle,
  QUEUED: Circle,
  UNKNOWN: CircleDashed,
} satisfies Record<ExecutionStatus, typeof Circle>;

export function StatusBadge({ status }: { status: string }) {
  const normalized = status.toUpperCase() as ExecutionStatus;
  const Icon = statusIcons[normalized] ?? CircleDashed;
  const className = normalized.toLowerCase().replaceAll("_", "-");
  return (
    <span className={`status-badge status-${className}`} role="status">
      <Icon aria-hidden="true" size={14} className={normalized === "RUNNING" ? "spin" : undefined} />
      {normalized.replaceAll("_", " ")}
    </span>
  );
}
