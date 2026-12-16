export type ExecutionStatus =
  | "QUEUED"
  | "RUNNING"
  | "SUCCESS"
  | "PARTIAL_FAILURE"
  | "FAILED"
  | "CANCELLED"
  | "UNKNOWN";

export type ExecutionProvider = "groq" | "gemini" | "groq_gemini";
export type ExecutionModeValue = "lite" | "balanced" | "full";

export interface ProviderInfo {
  id: "groq" | "gemini";
  model: string;
  configured: boolean;
  configuration_status: "configured" | "missing";
  verification_status: "not_checked";
  free_tier_confirmed: boolean;
  model_free_tier_approved: boolean;
  ready: boolean;
  readiness_status: string;
  readiness_message: string;
}

export interface SystemSettings {
  version: string;
  default_provider: "groq" | "gemini";
  execution_mode: ExecutionModeValue;
  max_specialists_per_execution: number;
  max_concurrency: number;
  max_repair_iterations: number;
  effective_repair_iterations: number;
  execution_timeout_seconds: number;
  max_input_tokens_per_task: number;
  max_output_tokens_per_call: number;
  max_total_tokens_per_task: number;
  zero_cost_policy_enabled: boolean;
  storage_mode: string;
  logging_level: string;
  token_usage_available: boolean;
  providers: ProviderInfo[];
}

export interface ExecutionSummary {
  execution_id: string;
  task: string;
  status: ExecutionStatus;
  created_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  duration_seconds?: number | null;
  specialist_count?: number | null;
  provider?: string | null;
  model?: string | null;
  execution_mode?: "single_pass" | ExecutionModeValue;
  request_count?: number | null;
  retry_count?: number | null;
  claim_support_rate?: number | null;
  token_usage?: number | null;
  token_usage_source?: "provider_reported" | "partially_reported" | "estimated" | "unavailable";
  source?: "live" | "persisted";
  execution_kind?: "single_pass" | "multi_agent" | "baseline";
  unavailable_fields?: string[];
}

export interface ExecutionPage {
  items: ExecutionSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface Subtask {
  id: string;
  role: string;
  objective: string;
  instructions?: string;
  expected_output?: string;
  dependencies: string[];
  status?: string;
}

export interface TaskPlan {
  task: string;
  subtasks: Subtask[];
  rationale?: string | null;
  completion_criteria?: string[];
}

export interface TaskResult {
  subtask_id: string;
  agent_id: string;
  role: string;
  status: string;
  output?: string;
  findings?: string[];
  assumptions?: string[];
  unresolved_questions?: string[];
  duration_seconds?: number;
  error?: string | null;
  evidence_items?: Record<string, unknown>[];
}

export interface Claim {
  claim_id: string;
  claim_text: string;
  originating_agent?: string;
  originating_role?: string;
  subtask_id?: string;
  claim_kind?: string;
  status: string;
  supporting_reasoning?: string;
  assumptions?: string[];
  evidence_references?: string[];
  reviewer_feedback?: string | null;
  verification_history?: Record<string, unknown>[];
}

export interface Evidence {
  evidence_id: string;
  source_type: string;
  source_reference: string;
  supporting_content: string;
  originating_agent: string;
  associated_claim_ids?: string[];
  evidence_location?: string | null;
}

export interface AgentMessage {
  message_id: string;
  sender_id: string;
  recipient_id: string;
  message_type: string;
  timestamp: string;
  subtask_id?: string | null;
  content: string;
}

export interface ExecutionEvent {
  event_id: string;
  sequence: number;
  execution_id: string;
  event_type: string;
  timestamp: string;
  entity_id?: string | null;
  agent_id?: string | null;
  subtask_id?: string | null;
  details: Record<string, unknown>;
}

export interface ExecutionDetail extends ExecutionSummary {
  final_answer?: string | null;
  task_plan?: TaskPlan | null;
  task_results?: TaskResult[] | null;
  generated_agents?: Record<string, unknown>[] | null;
  message_history?: AgentMessage[] | null;
  claims?: Claim[] | null;
  evidence?: Evidence[] | null;
  review_decisions?: Record<string, unknown>[] | null;
  repair_history?: Record<string, unknown>[] | null;
  verification_report?: Record<string, unknown> | null;
  workflow_stages?: Record<string, unknown>[] | null;
  unresolved_questions?: string[] | null;
  error?: string | null;
  events?: ExecutionEvent[];
}
