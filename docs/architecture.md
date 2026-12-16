# MEDHA Technical Architecture

This document describes the implementation currently present in this repository. It distinguishes runtime behavior from model-generated assessments and from facts supported by traceable external evidence.

## 1. System overview

MEDHA is an asynchronous Python orchestration application. `MedhaOrchestrator` coordinates planning, dynamic specialist execution, evidence and claim handling, review, optional repair and deliberation, synthesis, and result persistence. Provider SDK clients are isolated behind `BaseLLMClient`; request readiness and resource enforcement are shared across the orchestration stages.

The main component boundaries are:

| Component | Responsibility |
|---|---|
| `main.py` | CLI parsing and dispatch to task, baseline, benchmark, paired-evaluation, and MCP entry points. |
| `core/orchestrator.py` | Owns an execution lifecycle, mode policy, provider clients, per-execution state, and final `MedhaResult`. |
| `core/planner.py` | `TaskPlanner` converts task input into a validated `TaskPlan`. |
| `core/agent_factory.py` | `AgentFactory` maps planned roles to agent implementations and creates reviewer/synthesizer agents. |
| `core/execution_engine.py`, `core/task_manager.py` | Schedules subtasks, tracks dependency readiness and terminal outcomes, enforces concurrency and deadlines, and preserves results. |
| `communication/` | Execution-scoped agent messaging, shared findings, and optional deliberation coordination. |
| `verification/` | Claim extraction, evidence/claim lifecycle, reviewer decisions, deterministic checks, and targeted repair. |
| `core/providers/` | Groq and Gemini SDK adapters implementing the common provider interface. |
| `utils/cost_policy.py`, `utils/token_tracker.py` | Provider readiness, execution budgets, request reservations, token accounting, and provider-call telemetry. |
| `retrieval/`, `storage/` | Optional task-scoped document retrieval and execution workspace lifecycle. |
| `api/`, `ui_app.py`, `frontend/`, `mcp_server/` | HTTP, Streamlit, React, and MCP entry points into the same orchestrator. |
| `benchmark/` | Direct single-agent baseline, four-arm benchmark, and dedicated paired evaluation. |

### Overall architecture

```mermaid
flowchart TD
    Clients[CLI / FastAPI + React / Streamlit / MCP] --> Orchestrator[MedhaOrchestrator]
    Orchestrator --> Workspace[Execution workspace and optional retrieval]
    Orchestrator --> Planner[TaskPlanner]
    Planner --> Plan[TaskPlan]
    Plan --> Factory[AgentFactory]
    Factory --> Engine[ExecutionEngine + TaskManager]
    Engine --> Specialists[Dynamic specialist agents]
    Specialists <--> Bus[MessageBus]
    Specialists <--> Context[SharedContext]
    Specialists --> EvidenceIn[Evidence registration]
    EvidenceIn --> Ledger[EvidenceLedger]
    Ledger --> Deliberation[Optional Full-mode deliberation]
    EvidenceIn --> Extractor[ClaimExtractor]
    Deliberation --> Extractor
    Extractor --> Ledger
    Ledger --> Reviewer[AdversarialReviewer + deterministic checks]
    Reviewer --> Repair[Optional bounded RepairEngine]
    Repair --> Ledger
    Ledger --> Synthesizer[SynthesizerAgent]
    Specialists --> Synthesizer
    Synthesizer --> Result[MedhaResult / partial result]
    Result --> Storage[Execution record and configured storage]

    Planner -. provider call .-> Guard[Readiness + request/token budget guard]
    Specialists -. provider call .-> Guard
    Extractor -. provider call .-> Guard
    Reviewer -. provider call .-> Guard
    Repair -. provider call .-> Guard
    Deliberation -. provider call .-> Guard
    Synthesizer -. provider call .-> Guard
    Guard --> Providers[GroqClient / GeminiClient]
```

## 2. End-to-end execution lifecycle

The normal multi-agent entry point is `MedhaOrchestrator.run_task()`. It is wrapped by `budgeted_execution`; the decorator creates a settings-based `ExecutionBudget` only when there is no active budget scope. The orchestrator creates or uses an execution workspace, ingests supplied sources if enabled, and calls `_run_task()` with the active execution-mode policy and bounded resources.

`_run_task()` performs the following high-level sequence:

1. **Plan.** `TaskPlanner.create_plan()` creates or validates the `TaskPlan`. A caller may instead provide a frozen plan through `run_planned_task()`.
2. **Prepare coordination.** The orchestrator creates a `MessageBus`, `SharedContext`, `AgentFactory`, and `ExecutionEngine` for this execution.
3. **Run subtasks.** The engine creates agents for planned subtasks, schedules runnable work, passes dependency results where policy allows, and returns terminal `TaskResult` records.
4. **Preserve specialist evidence.** Evidence supplied by completed specialist results is registered in the execution's `EvidenceLedger`.
5. **Deliberate when enabled.** Full mode may run bounded, targeted deliberation over completed specialist results and registered evidence. Failed or incomplete specialist outcomes stop deliberation rather than being treated as completed work.
6. **Extract and register claims.** `ClaimExtractor` uses structured claims already supplied by an agent when available; otherwise it may make a structured provider request to extract claims from the agent's output. Deliberation proposals are also registered as pending claims.
7. **Review and optionally repair.** Pending claims are reviewed in batches. Eligible `NEEDS_REVISION` claims may go through bounded repair and a further review.
8. **Synthesize and finalize.** The system builds a `VerificationReport`, collects unresolved questions, renders or generates the final answer, applies verification-aware output enforcement, records status and diagnostics, and then applies workspace cleanup rules.

Retrieval is activated only when a caller supplies documents or approved URLs and retrieval is enabled. It is an input to specialist work, not a general-purpose web search service.

### Execution lifecycle diagram

```mermaid
flowchart TD
    Input[Task and optional sources] --> Run[MedhaOrchestrator.run_task]
    Run --> Setup[Workspace and optional HybridRetriever]
    Setup --> Plan[TaskPlanner.create_plan or frozen plan]
    Plan --> Create[AgentFactory creates role-specific agents]
    Create --> Schedule[ExecutionEngine.execute_plan]
    Schedule --> Outcomes[TaskManager results: completed / failed / blocked / timed out / cancelled]
    Outcomes --> Evidence[Register evidence from completed results]
    Evidence --> Mode{Full-mode deliberation enabled?}
    Mode -->|Yes and provider available| Deliberate[DeliberationCoordinator.run]
    Mode -->|No or safely stopped| Claims[ClaimExtractor and ledger registration]
    Deliberate --> Claims
    Claims --> Review[AdversarialReviewer and deterministic checks]
    Review --> RepairCheck{Repair enabled and eligible?}
    RepairCheck -->|Yes| Repair[RepairEngine and follow-up review]
    RepairCheck -->|No| SynthesisCheck
    Repair --> SynthesisCheck{Provider stopped or no specialist completed?}
    SynthesisCheck -->|Provider stopped| Partial[Build safe partial answer without another provider call]
    SynthesisCheck -->|No specialist completed| Failure[Build FAILED report]
    SynthesisCheck -->|Otherwise| Synthesize[SynthesizerAgent.synthesize]
    Partial --> Final[Verification-aware finalization and result persistence]
    Failure --> Final
    Synthesize --> Final
```

## 3. Planning and dynamic agent creation

### `TaskPlanner`

`TaskPlanner.create_plan()` requests structured output conforming to `models.task_models.TaskPlan`. A plan contains:

- The planner's restatement of the task.
- Ordered `SubTask` records with an ID, role, objective, instructions, dependencies, expected output, and status.
- A planning rationale and completion criteria.

The planner validates that the plan is non-empty and within its specialist ceiling. If structured output fails for a recoverable formatting reason, it attempts a text/JSON format fallback through the **same provider client**. If that also fails, it can create a local heuristic emergency plan. This is plan-format recovery, not cross-provider failover. Provider, quota, budget, authentication, and similar classified errors are re-raised rather than converted into a free-looking plan.

### `AgentFactory`

`AgentFactory.create_from_subtask()` chooses an implementation from the planned role:

- Research/literature roles → `ResearchAgent`.
- Analyst/quantitative/performance roles → `AnalystAgent`.
- Technical/engineering/architecture/developer roles → `TechnicalAgent`.
- Critic/audit/security roles → `CriticAgent`.
- Other roles → general `SpecialistAgent`.

The planner supplies the role and task-specific instructions; the factory does not maintain a fixed set of domain specialist names. It registers agents by ID and prevents duplicate role/subtask creation within that factory.

The factory also creates `ReviewerAgent` and `SynthesizerAgent` instances. Deliberation may create a separate semantic-assessment client, but it uses the same provider and model as the specialist route and shares the token tracker. A separate agent role or client does not make the assessment an external or human verification.

## 4. Dependency-aware execution

`ExecutionEngine.execute_plan()` delegates state to `TaskManager`:

- `TaskManager.get_ready_subtasks()` returns pending subtasks whose dependencies completed successfully.
- Unknown dependencies, failed dependencies, dependency cycles, and otherwise unrunnable work are marked `BLOCKED`.
- Completed dependency outputs can be supplied as upstream context according to `ExecutionPolicy`.
- Ready subtasks are scheduled as asyncio tasks and constrained by the configured execution concurrency and timeout.
- Completed, failed, blocked, timed-out, and cancelled results are retained; terminal results cannot be silently replaced.

On timeout or cancellation, active workers are cancelled and awaited before terminal states are recorded. The engine raises `ExecutionCancelledError` with copied partial results when parent execution is cancelled. This allows the orchestrator and front ends to retain completed specialist outputs.

The default `.env.example` uses `MAX_CONCURRENT_AGENTS=1`; the selected mode and request settings also impose caps. `TokenTracker` separately bounds concurrent provider requests using `MAX_PARALLEL_LLM_REQUESTS`.

## 5. Agent communication and shared context

Each orchestrated task creates:

- **`MessageBus`** (`communication/message_bus.py`): private asyncio inboxes, message history, message-ID deduplication, execution/agent message limits, sender/recipient and execution checks, and bounded reply depth. It emits events through an optional callback. Deliberation messages additionally require a coordinator-issued capability and a validated participant/protocol envelope.
- **`SharedContext`** (`communication/shared_context.py`): lock-protected findings, notes, agent statuses, and attributable communications, plus snapshots and a formatted summary for prompt context.

The bus carries questions, findings, challenges, responses, evidence references, status, and deliberation protocol messages. Message contents help agents coordinate; they do not become evidence solely because another agent repeated or agreed with them. Evidence claims must be registered with provenance in the ledger.

## 6. Claims and evidence

### `ClaimExtractor`

`ClaimExtractor.extract_claims_with_diagnostics()` handles specialist results as follows:

1. If the result already contains structured claim strings, it turns those into pending `Claim` records without another extraction call.
2. If there are no structured claims but there is output text, it asks the configured client for structured claims and assumptions.
3. If output is empty, it returns no claims.
4. If extraction fails, it returns an explicit diagnostic while preserving claims already available to it.

Each claim records its role/agent, task/subtask, kind, assumptions, supporting reasoning, provenance, uncertainty, limitations, and status. Claim kinds distinguish factual assertions, empirical results, assumptions, recommendations, and proposed targets. Classification is framing metadata, not proof.

### `EvidenceLedger`

`EvidenceLedger` is per execution and uses an async lock to manage claims, evidence, evidence links, and review history. It normalizes claim text for duplicate merging, checks IDs and references, enforces the configured claim cap, and tracks unverified evidence references separately from registered evidence.

Evidence includes source type, source reference, content, originating agent, and optional artifact/location metadata. `Evidence.externally_verifiable` is true only for traceable evidence from an accepted artifact/retrieval/benchmark source **and** a trusted provenance marker. User assertions, model reasoning, and model domain knowledge do not qualify as external evidence. The ledger also prevents a claim from being registered as `SUPPORTED` without a separate accepting reviewer decision; deliberation proposals must enter as pending.

### Claim verification lifecycle

```mermaid
flowchart TD
    Specialist[Specialist output and structured claims] --> Evidence[Register supplied evidence and provenance]
    Evidence --> Deliberation{Full-mode discussion introduces claims?}
    Specialist --> Deliberation
    Deliberation -->|Responses / proposals| Extract[ClaimExtractor]
    Deliberation -->|No discussion or no proposals| Extract
    Extract --> Pending[EvidenceLedger: PENDING claims]
    Pending --> Review[AdversarialReviewer batches]
    Review --> Checks[ClaimValidator and deterministic policy checks]
    Checks --> Decision{Review outcome}
    Decision -->|Supported by the configured review| Supported[SUPPORTED]
    Decision -->|Rejected| Rejected[REJECTED]
    Decision -->|Not verifiable| Unverifiable[UNVERIFIABLE]
    Decision -->|Revision requested| NeedsRevision[NEEDS_REVISION]
    NeedsRevision --> RepairCheck{Repair enabled and budget available?}
    RepairCheck -->|Yes| Repair[RepairEngine revises a bounded claim set]
    Repair --> PendingAgain[Revised and introduced claims return to PENDING]
    PendingAgain --> Review
    RepairCheck -->|No / interrupted| Unreviewed[UNREVIEWED or retained revision state]
    Pending -->|Review interrupted or skipped| Unreviewed
```

The review path combines a model-generated decision with deterministic checks. Checks include claim structure/provenance, claim-kind policy, numeric claims without external evidence, and acceptance requirements for relevant evidence and logical support. These are safeguards against known failure modes, not a general fact-checking oracle.

`VERIFICATION_MODE=strict` requires registered external evidence for acceptance. `general` can accept well-established general knowledge for suitable factual assertions, with a label; this remains a model assessment. Reviewer strategies are selected by execution mode. The runtime contract currently supports one reviewer.

## 7. Deliberation, repair, and synthesis

### Deliberation

`DeliberationCoordinator.run()` runs only when both the orchestration policy and Full-mode contract enable it. It requires the active execution budget and bounds rounds, exchanges, message counts, token use, and duration. Trigger and participant rules are enforced through `DeliberationPolicy` and `MessageBus`. If a specialist failed, deliberation is skipped as an agent failure. A deliberation response or agreement is not evidence; introduced claims are subsequently registered as pending and sent through review.

### Targeted repair

`RepairEngine.execute_repair_loop()` considers claims in `NEEDS_REVISION`, applies configured iteration and per-iteration claim caps, and asks the original specialist for a narrowly scoped correction using registered evidence and reviewer feedback. New claims are registered separately. The reviewer re-reviews revised and introduced claims; repair itself cannot set them to supported. Lite mode disables repair; Balanced and Full can enable it within their contracts and configured limits.

### Synthesis and status enforcement

`SynthesizerAgent.synthesize()` receives specialist results, the verification report, unresolved questions, optional deliberation details, and partial-execution notice. `SynthesizerAgent.enforce_verification()` then constructs final sections from ledger statuses, labels recommendations and assumptions as proposals, exposes unresolved questions, excludes rejected wording where safely identifiable, and records an audit of the model synthesis.

The audit uses text matching to compare output lines with ledger claims. It explicitly does **not** establish semantic equivalence or truth. Remaining unverified model text is identified as unverified; supported status means “supported by MEDHA's configured review,” not proven true.

When provider execution has stopped, the orchestrator uses a deterministic interrupted-execution answer rather than making another provider call for synthesis. It preserves completed specialist outputs and marks unreviewed claims. When no specialist completed, it returns a failure report. Cancellation is re-raised with a `partial_result`; callers can present the partial result as `CANCELLED`, not as a completed answer.

Relevant outer execution statuses are:

| Status | Meaning |
|---|---|
| `SUCCESS` | The configured workflow completed without a condition that marks it partial or failed; not a correctness certificate. |
| `PARTIAL_FAILURE` | Some work completed, but specialist execution, retrieval, claim extraction, review, repair, deliberation, synthesis, or budget/provider availability was incomplete. |
| `FAILED` | No usable specialist completion or a fatal execution error prevented a successful workflow. |
| `CANCELLED` | Caller or host cancelled execution. Partial records may be attached, and may be unsynthesized or unreviewed. |

Subtasks have their own `PENDING`, `IN_PROGRESS`, `COMPLETED`, `FAILED`, `BLOCKED`, `TIMED_OUT`, and `CANCELLED` states. HTTP/MCP registries add queue and delivery lifecycle states outside the orchestrator result.

## 8. Provider clients and stage routing

`core/llm_client.py` defines `StageLLMClients` and `create_stage_clients()`. The route table is:

| Selected route | Planner | Specialist pipeline* | Synthesizer |
|---|---|---|---|
| `groq` | Groq | Groq | Groq |
| `gemini` | Gemini | Gemini | Gemini |
| `groq_gemini` | Groq | Gemini | Groq |

\*The specialist pipeline includes dynamic specialists, deliberation, claim extraction, reviewer, and repair clients in the standard auto-routed orchestrator setup. The planner and synthesizer use their stage-specific clients.

`GroqClient` and `GeminiClient` implement `BaseLLMClient` with the respective async SDKs. Both structured and unstructured provider requests enter `BaseLLMClient.execute_provider_request()`; provider-specific prompt formatting and response parsing remain in the concrete clients.

`LLM_PROVIDER` configuration validation accepts `groq` or `gemini`. The `groq_gemini` route is selected through API/Streamlit request routing (or by programmatic stage-client construction), not as a valid `LLM_PROVIDER` environment value. The separate paired evaluator is Groq-only and deliberately does not inherit Combined routing.

### Provider routing diagram

```mermaid
flowchart LR
    Selection[CLI setting / API or Streamlit provider selection] --> Route{Stage route}
    Route -->|groq| GPlanner[Groq planner]
    Route -->|groq| GWork[Groq specialist pipeline]
    Route -->|groq| GSynth[Groq synthesizer]
    Route -->|gemini| MPlanner[Gemini planner]
    Route -->|gemini| MWork[Gemini specialist pipeline]
    Route -->|gemini| MSynth[Gemini synthesizer]
    Route -->|groq_gemini| CPlanner[Groq planner]
    Route -->|groq_gemini| CWork[Gemini specialist pipeline]
    Route -->|groq_gemini| CSynth[Groq synthesizer]

    GPlanner --> Boundary[BaseLLMClient.execute_provider_request]
    GWork --> Boundary
    GSynth --> Boundary
    MPlanner --> Boundary
    MWork --> Boundary
    MSynth --> Boundary
    CPlanner --> Boundary
    CWork --> Boundary
    CSynth --> Boundary
    Boundary --> Readiness[require_provider_readiness]
    Readiness --> Reserve[ExecutionBudget.reserve]
    Reserve --> Dispatch[Provider transport attempt]
    Dispatch --> Reconcile[Record status and reconcile usage when available]
```

## 9. Provider readiness and zero-cost enforcement

The shared gate is implemented in `utils/cost_policy.py`:

- `provider_readiness()` returns safe readiness status for Groq or Gemini.
- `require_provider_readiness()` raises `LLMCostPolicyError` when the request is not locally permitted.
- The concrete transport calls enter `BaseLLMClient.execute_provider_request()`, which checks readiness and budget immediately before dispatch.

Readiness requires the global policy to be enabled, a credential and model to be configured, operator free-tier confirmation for the provider, and an exact model match in that provider's allowlist. Relevant variable names from `.env.example` are:

- `MEDHA_ZERO_COST_POLICY_ENABLED`
- `MEDHA_GROQ_FREE_TIER_CONFIRMED`, `MEDHA_GROQ_FREE_MODELS`
- `MEDHA_GEMINI_FREE_TIER_CONFIRMED`, `MEDHA_GEMINI_FREE_MODELS`
- `GROQ_API_KEY`, `GROQ_MODEL`, `GEMINI_API_KEY`, `GEMINI_MODEL`

The credential variables are names only; secrets must remain in local configuration and are not included here. Free-tier confirmation is an operator attestation. MEDHA does not query provider account billing status, and successful local readiness does not guarantee that the provider will charge zero.

Combined routes check both providers. If either is unready, the route is rejected; there is no automatic switch or paid fallback. API and Streamlit readiness checks are useful prechecks, but the provider request boundary repeats readiness enforcement for every transport attempt.

## 10. Request budgets, accounting, and failure handling

### Request boundary

`BaseLLMClient.execute_provider_request()` is the common enforcement point for Groq and Gemini requests. It:

1. Acquires the `TokenTracker` parallel-request slot.
2. Calls `require_provider_readiness(provider, model, api_key)`.
3. Estimates input and reserves input/output tokens and one request through `ExecutionBudget.reserve()`.
4. Opens provider-call telemetry and commits the reservation immediately before calling the transport.
5. Records response model and reported usage when supplied; paired evaluation reconciles usage when both input and output values are present.
6. Releases the reservation only if it was never committed. A failed dispatched attempt remains charged.

The estimate uses `conservative_token_estimate()` (`ceil(UTF-8 byte count / 4)`), not a provider tokenizer. `ExecutionBudget` uses an asyncio lock to make reservations atomic across concurrent requests. It tracks aggregate and per-provider usage; a provider's headroom does not increase the aggregate budget.

Provider adapters retry only classified retryable failures through the same provider client, with `MAX_RETRIES`, exponential backoff, jitter, and bounded `Retry-After` delay. Each attempt re-enters the request boundary and consumes budget if dispatched. There is no cross-provider retry.

### Local execution budget

`ExecutionBudget.from_settings()` creates the normal settings-based limits. The example configuration names include:

- `MAX_LLM_CALLS_PER_TASK`
- `MAX_INPUT_TOKENS_PER_TASK`
- `MAX_OUTPUT_TOKENS_PER_CALL`
- `MAX_TOTAL_TOKENS_PER_TASK`
- `MAX_RETRIES`, `MAX_PARALLEL_LLM_REQUESTS`

`budgeted_execution` creates an execution budget when no active one exists. Nested orchestrator calls use the active scope rather than resetting it. The budget limits MEDHA's own request/token admission; provider-side quotas and billing are independent.

### Evaluation-scoped shared budget

`PairedEvaluationRunner.run()` creates one `ExecutionBudget.for_evaluation()` for the selected evaluation, then establishes `evaluation_budget_scope()` around the baseline and MEDHA calls and explicitly passes the same object to both runners. The default ceilings are 16 requests and 12,000 total reserved tokens, reduced if the configured global limits are lower. `require_reported_usage=True` is set for this budget.

`SingleAgentBaseline.run()` and `MedhaBenchmarkRunner.run()` accept the budget and establish the same scope. The budget is also available through context-local state (`ContextVar`) at the request boundary, so independently constructed clients and nested `budgeted_execution` decorators use the active object. `ExecutionBudget` reservations are synchronized; async tasks spawned in the active context inherit that context. The scope resets when the paired execution exits; this is not a process-global evaluation singleton.

For the paired path, successful provider usage reconciles reserved estimates to reported usage. Missing required usage metadata or an overrun stops further requests. A post-dispatch overrun cannot reverse the request already sent. Baseline and MEDHA outputs and usage snapshots remain separately recorded; if a system or the shared budget fails, later stages/tasks are skipped and the evaluation is marked partial.

### Failure categories

`utils/retry.py` distinguishes, where provider signals allow:

- **Transient rate limiting:** retryable within bounded same-provider retries.
- **Daily/account quota exhaustion:** non-retryable; stop the affected execution.
- **Unknown quota state:** non-retryable; fail safely instead of guessing that quota remains.
- **Local request/token budget exhaustion or cost-policy block:** stop before a new request is dispatched.
- **Authentication/model configuration failure:** non-retryable.
- **Timeout, network, or temporary server failure:** bounded retry where classified retryable, then stop.

Provider error text and response bodies are not exposed as user-safe diagnostics. `ProviderCallRecord` stores bounded metadata, status, token usage source, retry classification, and sanitized error category; it excludes request and response content. Execution results and persistent records can contain task/result data and should be handled according to the configured storage lifecycle.

## 11. Runtime interfaces

| Interface | Entry point and responsibilities |
|---|---|
| CLI | `main.py` routes `--task` and interactive execution to `MedhaOrchestrator`, `--baseline` to `SingleAgentBaseline`, `--benchmark` to the four-arm evaluator, `--paired-evaluation` to the paired runner, and `--mcp` to the stdio server. `--dry-run` is the paired no-dispatch preflight. |
| FastAPI | `api.app:app` exposes health/settings, execution submission/list/detail/status/events, cancellation, verification, and benchmark-report routes. `WebExecutionManager` performs provider readiness checks before queuing work, bounds active jobs, and delegates to `MedhaOrchestrator`. Live events are streamed by the API. |
| React frontend | `frontend/` is the TypeScript/Vite workspace. It reads provider readiness/settings from the API, submits task/provider/mode/source selections, and presents execution events, results, and verification state. It is a client of the API, not an alternate provider transport. |
| Streamlit | `ui_app.py` selects stage clients and execution mode, validates provider readiness, stores uploads in a temporary directory, invokes `MedhaOrchestrator.run_task()`, and displays results/status/verification counts. |
| MCP | `mcp_server/server.py` registers stdio tools backed by `mcp_server/tools.py` and `ExecutionRegistry`: `run_medha_task`, `start_medha_task`, `get_execution_status`, `get_execution_result`, `get_verification_report`, and `run_baseline`. The registry maintains bounded job records and optional persistence. |

All multi-agent interfaces ultimately invoke the same orchestrator and provider clients. API/UI provider selection is validated by backend readiness and again at the provider boundary. The baseline interface remains a separate direct generation path.

## 12. Baseline and benchmark architecture

### Single-agent baseline

`SingleAgentBaseline.run()` sends the task directly to one configured `BaseLLMClient.generate_text()` call with a baseline system instruction. Provider-level retries can still cause multiple transport attempts. The baseline does not plan specialist subtasks, run MEDHA's claim verification lifecycle, or synthesize specialist outputs. It records a `BaselineResult` and provider-call accounting.

### Four-arm benchmark

`BenchmarkEvaluator.run_experiment()` delegates to `FourArmBenchmark`. For each trial, the runner prepares a frozen MEDHA plan and then executes the canonical arms from `benchmark/treatments.py`:

| Arm | Execution |
|---|---|
| `BASELINE` | Direct `SingleAgentBaseline`; no plan or specialist orchestration. |
| `INDEPENDENT_PARALLEL` | Frozen plan with dependency scheduling, upstream injection, and message routing disabled; verification and synthesis enabled. |
| `DEPENDENCY_AWARE` | Frozen plan with dependency-aware scheduling, upstream context, and message routing; verification and synthesis enabled, deliberation disabled. |
| `FULL_MEDHA` | Full orchestration policy, including configured deliberation, verification, synthesis, and enabled repair. |

The three planned arms reuse the prepared plan and run through `MedhaOrchestrator.run_planned_task()`. The evaluator records configuration snapshots, trial ordering, provider-call telemetry, result statuses, and metric eligibility/missingness. The four-arm workflow is separate from the paired evaluation and does not create or inherit its 16-request/12,000-token shared evaluation budget.

Automated reference-criteria and pitfall matching are lexical proxies. Factual correctness is left unset unless separate human scores are supplied; internal review is not the independent human scoring mentioned by the evaluator.

### Paired evaluation

`PairedEvaluationRunner` is a distinct, explicitly selected baseline-versus-MEDHA workflow:

- Accepts one explicit task or up to two selected dataset task IDs.
- Uses the same prompt and Groq model for both systems; paired routing is Groq-only.
- Runs `SingleAgentBaseline` directly and then `MedhaBenchmarkRunner` with MEDHA Lite.
- Constrains MEDHA to at most two specialists, concurrency one, and zero repair iterations; Lite also disables deliberation.
- Shares one evaluation budget object over both runners and task selections.
- Writes new JSON/CSV/Markdown artifacts beneath a timestamped `benchmark/runs/paired_*` directory; partial results and usage are retained.
- Provides `preflight()` and CLI `--dry-run` for no-dispatch readiness and configuration validation without creating evaluation artifacts.

Paired output is exploratory and explicitly not statistically significant by itself. It does not use a model-as-judge or keyword match as proof of correctness; manual or independent expert assessment is required.

## 13. Configuration references

The repository's `.env.example` is the safe source of configuration names and defaults. Relevant variables include:

| Concern | Configuration |
|---|---|
| Default provider/models | `LLM_PROVIDER`, `GROQ_MODEL`, `GEMINI_MODEL` |
| Zero-cost readiness | `MEDHA_ZERO_COST_POLICY_ENABLED`, provider-specific `*_FREE_TIER_CONFIRMED` and `*_FREE_MODELS` variables |
| Mode and specialists | `MEDHA_EXECUTION_MODE`, `MAX_SPECIALISTS_PER_EXECUTION`, `MAX_CONCURRENT_AGENTS` |
| Requests/tokens/retries | `MAX_LLM_CALLS_PER_TASK`, `MAX_INPUT_TOKENS_PER_TASK`, `MAX_OUTPUT_TOKENS_PER_CALL`, `MAX_TOTAL_TOKENS_PER_TASK`, `MAX_RETRIES` |
| Verification and repair | `VERIFICATION_MODE`, `MAX_CLAIMS_PER_TASK`, `REVIEW_BATCH_SIZE`, `MAX_REPAIR_ITERATIONS`, `MAX_REPAIR_CLAIMS_PER_ITERATION` |
| Deliberation | `MAX_DELIBERATION_ROUNDS`, `MAX_EXCHANGES_PER_CLAIM`, `MAX_DELIBERATION_MESSAGES`, `DELIBERATION_TIMEOUT_SECONDS` |
| Retrieval | `MEDHA_RETRIEVAL_ENABLED`, `MEDHA_HYBRID_SEARCH`, `MEDHA_EMBEDDING_PROVIDER`, `MEDHA_EMBEDDING_MODEL`, `MEDHA_ALLOWED_SOURCE_DOMAINS`, document/source byte limits |
| Storage | `MEDHA_STORAGE_MODE`, `MEDHA_AUTO_CLEANUP`, `MEDHA_CLEANUP_ON_FAILURE`, `MEDHA_EPHEMERAL_ROOT`, `MEDHA_PERSISTENT_ROOT` |

The template's free-tier confirmations default to false and exact model allowlists default to empty. Example model identifiers in the template are configuration examples, not provider pricing attestations. No credential values belong in this document.

## 14. Known limitations

- MEDHA cannot independently verify account billing eligibility, free-tier status, provider pricing changes, or the absence of future charges.
- Provider quota state is only as clear as the provider response. Unknown quota state is treated as a stop condition; local budget remaining does not imply provider quota remaining.
- Input-token estimates are not provider tokenization. A response can report greater usage after dispatch; MEDHA can stop subsequent requests but cannot undo that request.
- Model-generated plans, evidence descriptions, claims, reviewer decisions, repairs, and synthesis may be wrong. `SUPPORTED` means supported under the configured review workflow, not established ground truth.
- The reviewer and challenge assessor use model services and may share the same provider/model as the agents. They are separate roles, not an external oracle.
- Supplied documents may be incomplete or misleading. URL retrieval requires explicit domain configuration and records provenance, but provenance does not guarantee source quality or truth.
- A stopped or cancelled execution can contain preserved specialist results alongside unreviewed claims and an incomplete answer. Consumers must check the execution status and verification report.
- Benchmark automation measures proxies and operational outcomes; the implementation does not establish that MEDHA is more accurate than a single-agent baseline.

## 15. Source map

- Orchestration and lifecycle: [`core/orchestrator.py`](../core/orchestrator.py), [`core/workflow.py`](../core/workflow.py)
- Planning and scheduling: [`core/planner.py`](../core/planner.py), [`core/agent_factory.py`](../core/agent_factory.py), [`core/execution_engine.py`](../core/execution_engine.py), [`core/task_manager.py`](../core/task_manager.py)
- Communication: [`communication/message_bus.py`](../communication/message_bus.py), [`communication/shared_context.py`](../communication/shared_context.py), [`communication/deliberation_coordinator.py`](../communication/deliberation_coordinator.py)
- Claims and verification: [`verification/claim_extractor.py`](../verification/claim_extractor.py), [`verification/evidence_ledger.py`](../verification/evidence_ledger.py), [`verification/adversarial_reviewer.py`](../verification/adversarial_reviewer.py), [`verification/repair_engine.py`](../verification/repair_engine.py)
- Provider boundary and policy: [`core/llm_client.py`](../core/llm_client.py), [`core/providers/base.py`](../core/providers/base.py), [`utils/cost_policy.py`](../utils/cost_policy.py), [`utils/retry.py`](../utils/retry.py)
- Interfaces and evaluation: [`main.py`](../main.py), [`api/`](../api/), [`ui_app.py`](../ui_app.py), [`frontend/`](../frontend/), [`mcp_server/`](../mcp_server/), [`benchmark/`](../benchmark/)
- Models and settings: [`models/`](../models/), [`config/settings.py`](../config/settings.py), [`.env.example`](../.env.example)
