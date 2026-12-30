# MEDHA

**Multi-Agent Evidence-Driven Architecture** is a topic-independent multi-agent AI orchestration framework. It decomposes complex tasks, coordinates specialist agents, evaluates claims against available evidence, and returns transparent outputs that preserve uncertainty.

[![Groq](https://img.shields.io/badge/LLM-Groq-ef4e2b)](https://groq.com/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4)](https://ai.google.dev/)
[![MCP](https://img.shields.io/badge/Integration-MCP%20stdio-6f42c1)](https://modelcontextprotocol.io/)

## Why MEDHA exists

A single model call can be difficult to inspect when a task has multiple constraints, specialist questions, dependencies, and factual assertions. MEDHA makes those parts explicit: a planner proposes subtasks, role-specific agents work on them, and a claim-and-evidence workflow records what was reviewed and what remains uncertain.

This architecture is an engineering aid, not a guarantee of factual correctness. MEDHA can still produce errors, and its reviewer is another model-driven stage rather than an independent external oracle.

## Core capabilities

- Dynamic task decomposition into domain-specific specialist roles.
- Dependency-aware scheduling, bounded parallel execution, and upstream-result propagation.
- Per-execution `MessageBus` and `SharedContext` for agent communication and shared findings.
- Groq, Gemini, and Combined provider routes.
- Optional local hybrid retrieval for supplied documents and explicitly approved HTTPS sources.
- Claim extraction, evidence provenance, separate reviewer-stage decisions, and bounded targeted repair.
- Optional bounded deliberation in the Full execution mode.
- Request-level provider readiness and local request/token budget enforcement.
- CLI, Streamlit interface, FastAPI service with a React/TypeScript frontend, and MCP server.
- Separate single-agent baseline, four-arm benchmark, and opt-in paired baseline/MEDHA evaluation.

## Architecture overview

```mermaid
flowchart LR
    User[CLI / Streamlit / Web API / MCP] --> Orchestrator
    Orchestrator --> Planner
    Planner --> Plan[Task plan and dependencies]
    Plan --> Factory[Dynamic AgentFactory]
    Factory --> Engine[Dependency-aware ExecutionEngine]
    Engine --> Specialists[Specialist agents]
    Specialists <--> Bus[MessageBus]
    Specialists <--> Context[SharedContext]
    Specialists --> Evidence[Evidence and provenance in EvidenceLedger]
    Evidence --> Deliberation[Optional Full-mode deliberation]
    Evidence --> Claims
    Deliberation --> Claims[Claim extraction and registration]
    Claims --> Review[Separate reviewer stage]
    Review --> Repair[Bounded targeted repair]
    Repair --> Synthesis[Evidence-aware synthesis]
    Synthesis --> Result[Answer, claims, evidence, status]

    Planner -. provider boundary .-> Guard[Zero-cost readiness and shared budget]
    Specialists -. provider boundary .-> Guard
    Review -. provider boundary .-> Guard
    Synthesis -. provider boundary .-> Guard
    Guard --> Providers[Groq / Gemini]
```

## Execution lifecycle

1. **Accept input.** A task may include local documents or HTTPS URLs from configured approved domains.
2. **Plan.** The planner returns a structured task plan with specialist roles, objectives, dependencies, and completion criteria.
3. **Create and schedule agents.** `AgentFactory` chooses a role-specific agent class or a general dynamic specialist. `ExecutionEngine` schedules ready subtasks, observes dependency rules, and applies concurrency and timeout limits.
4. **Coordinate work.** Agents publish findings through the execution's `SharedContext` and communicate through its `MessageBus`. These messages support coordination; they are not evidence by themselves.
5. **Track evidence and claims.** Specialist evidence is registered with provenance in an execution-scoped ledger. In Full mode, bounded deliberation can respond to specialist results and registered evidence. MEDHA then extracts and registers specialist and deliberation claims; proposals still require review.
6. **Review and repair.** A reviewer stage applies configured checks to pending claims. Eligible revision requests may receive bounded, targeted repair followed by review.
7. **Synthesize and report.** The synthesizer uses task results and verification state. The result retains execution status, unresolved questions, claims, evidence, and partial results when execution stops before completion.

`SUCCESS` describes completion of the configured workflow; it does not certify that every statement is true. `PARTIAL_FAILURE` and other non-success states must not be presented as fully verified results.

## Multi-provider architecture and routing

Groq is the primary configured provider. Google Gemini is an optional alternative. The implemented stage routes are:

| Route | Planner | Specialists | Synthesizer |
|---|---|---|---|
| Groq | Groq | Groq | Groq |
| Gemini | Gemini | Gemini | Gemini |
| Combined | Groq | Gemini | Groq |

The CLI's `LLM_PROVIDER` setting selects Groq or Gemini. Combined routing is selectable through the API and Streamlit UI. Combined execution requires both providers to pass readiness checks; MEDHA does not switch providers automatically when one is unavailable.

### Zero-cost readiness and budget controls

Before a provider request, MEDHA checks the central zero-cost policy, provider configuration, operator free-tier confirmation, exact model allowlist, and applicable execution budgets. The request boundary is `BaseLLMClient.execute_provider_request`.

The important distinction is that **free-tier confirmation is an operator attestation**. MEDHA does not independently query provider account billing status. A key, model name, or successful readiness check is not proof that the provider account will bill at zero cost. Readiness only indicates that the local policy permits the configured request.

The safe values in `.env.example` keep the zero-cost policy enabled, free-tier confirmations false, and provider model allowlists empty. Requests remain blocked until an operator verifies the applicable provider terms and explicitly configures the confirmation and exact model allowlist. Combined mode requires both provider configurations to be ready.

MEDHA also maintains local execution limits. The regular defaults in `.env.example` include 25 provider attempts, 12,000 estimated input tokens, 2,048 output tokens per request, and 64,000 aggregate reserved tokens. The opt-in paired evaluation uses one shared budget of at most 16 provider requests and 12,000 total reserved tokens across baseline and MEDHA.

Token reservations are conservative estimates made before dispatch and are reconciled against provider-reported usage afterward. Actual usage can exceed an estimate once a request has been sent; MEDHA can then prevent subsequent requests, but cannot undo the dispatched request or guarantee the provider's final billing. Provider-side rate limits and quotas are separate from MEDHA's local execution budget, and quota visibility depends on provider responses.

## Evidence and verification model

Claims are tracked with their originating agent and source provenance. Evidence records distinguish user assertions, model reasoning, supplied artifacts, and retrieved material; model discussion or agreement is not sufficient evidence. When structured claims are unavailable, MEDHA can make a provider request to extract claims from an agent result.

The reviewer stage combines model review with deterministic checks, including provenance and unsupported numeric-claim checks. Strict verification requires registered evidence for acceptance; General mode can accept well-established general knowledge with a label. Depending on the selected mode and evidence available, a claim can remain pending, unreviewed, revision-requested, unverifiable, accepted, or rejected.

Repair is bounded and limited to eligible claims; it does not turn a correction into verified evidence. Deliberation is also bounded, available only in Full mode, and any proposed claims return to the review workflow. A reviewer model can miss errors or share the underlying model's limitations. Verification should therefore be treated as a traceable workflow, not a guarantee.

## Engineering design: where the guarantees come from

MEDHA's reliability controls are implemented at separate boundaries rather than left entirely to agent prompts.

| Concern | Implementation boundary | What it does |
|---|---|---|
| Agent creation | `core/agent_factory.py` | Maps planned subtasks to specialist agent types and records agent instances for the task. |
| Scheduling | `core/execution_engine.py` | Executes dependency-ready subtasks under a semaphore and an execution timeout; preserves terminal and partial task results on interruption. |
| Agent communication | `communication/message_bus.py` | Uses per-agent asynchronous inboxes, execution-aware routing, message-count limits, and validation of deliberation participants/envelopes. |
| Shared findings | `communication/shared_context.py` | Provides the execution's shared context for findings and coordination. Shared messages are coordination data, not evidence. |
| Evidence and claims | `verification/evidence_ledger.py`, `verification/claim_extractor.py` | Tracks claims, evidence references, source provenance, and review status; extracts atomic claims from structured specialist output or model-generated structured extraction. |
| Review | `agents/reviewer_agent.py`, `verification/adversarial_reviewer.py` | Combines model review with deterministic checks and explicit decision states. Reviewer output is still model-assisted and can be wrong. |
| Repair | `verification/repair_engine.py` | Limits the number of repair iterations and claims considered per iteration, then sends revised claims back for review. |
| Workspace lifecycle | `storage/workspace.py` | Creates a per-execution storage namespace with ephemeral or explicitly persistent lifecycle and cleanup handling. |
| Provider policy | `core/llm_client.py` and configuration | Applies provider readiness, allowlist, zero-cost operator-attestation, and local request/token budget checks at the provider-request boundary. |

### Execution isolation

The execution engine receives a `MessageBus` and `SharedContext` for the execution it is coordinating. Agent registrations and message routing carry execution identifiers; the message bus validates sender/recipient registration and enforces configured message limits. The workspace manager creates a unique execution workspace and applies the configured ephemeral or persistent cleanup lifecycle.

This is application-level execution scoping, not a claim of operating-system sandboxing or hostile-code isolation. Agents are model-driven application components, not untrusted programs running in separate containers.

### Failure and uncertainty handling

- Dependency-blocked tasks are not treated as completed specialist work.
- Timeouts, cancellation, provider failures, and budget/quota interruptions can leave partial results; the execution status must be read alongside the answer.
- Claims are tracked separately from evidence and can remain pending, unreviewed, revision-requested, unverifiable, accepted, or rejected.
- Repair is bounded. Rephrasing a claim without new support does not create new evidence.
- A `SUCCESS` workflow status means the configured workflow completed; it is not a factual-accuracy certificate.

## Project structure

```text
MEDHA/
├── agents/          # Planner-facing specialist, reviewer, and synthesis agent roles
├── api/             # FastAPI routes, request schemas, and execution manager
├── benchmark/       # Baseline, four-arm benchmark, paired evaluation, datasets
├── communication/   # MessageBus, shared deliberation coordination
├── config/          # Settings and logging configuration
├── core/            # Orchestrator, planner, scheduler, agent factory, providers
├── frontend/        # React and TypeScript web workspace
├── mcp_server/      # MCP tools and background execution registry
├── models/          # Task, policy, evidence, verification, and result schemas
├── retrieval/       # Document parsing, chunking, embeddings, and local search
├── storage/         # Execution workspace and persistence lifecycle
├── tests/           # Python unit and integration tests
├── ui_app.py        # Streamlit interface
├── main.py          # CLI entry point
├── requirements.txt
└── .env.example     # Safe configuration template
```

## Installation and setup

Use a Python environment supported by the installed dependencies. The repository does not declare a formal Python support range.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

The first use of local FastEmbed retrieval downloads the configured embedding model. This is separate from LLM provider requests.

## Environment configuration

Use `.env.example` as the source of truth for variable names and defaults. Set credentials in your local, untracked `.env`; do not commit keys or paste them into source code, task prompts, or issue reports.

| Purpose | Variables to review |
|---|---|
| Default provider and model | `LLM_PROVIDER`, `GROQ_MODEL`, `GEMINI_MODEL` |
| Credentials | `GROQ_API_KEY`, `GEMINI_API_KEY` |
| Zero-cost policy | `MEDHA_ZERO_COST_POLICY_ENABLED`, `MEDHA_GROQ_FREE_TIER_CONFIRMED`, `MEDHA_GEMINI_FREE_TIER_CONFIRMED`, `MEDHA_GROQ_FREE_MODELS`, `MEDHA_GEMINI_FREE_MODELS` |
| Execution mode and resources | `MEDHA_EXECUTION_MODE`, `MAX_SPECIALISTS_PER_EXECUTION`, `MAX_CONCURRENT_AGENTS`, `MAX_LLM_CALLS_PER_TASK`, `MAX_INPUT_TOKENS_PER_TASK`, `MAX_OUTPUT_TOKENS_PER_CALL`, `MAX_TOTAL_TOKENS_PER_TASK` |
| Verification and retries | `VERIFICATION_MODE`, `MAX_RETRIES`, `MAX_REPAIR_ITERATIONS`, `MAX_CLAIMS_PER_TASK` |
| Retrieval | `MEDHA_RETRIEVAL_ENABLED`, `MEDHA_HYBRID_SEARCH`, `MEDHA_EMBEDDING_PROVIDER`, `MEDHA_EMBEDDING_MODEL`, `MEDHA_ALLOWED_SOURCE_DOMAINS`, `MEDHA_DOCUMENTS_DIR` |
| Storage | `MEDHA_STORAGE_MODE`, `MEDHA_AUTO_CLEANUP`, `MEDHA_PERSISTENT_ROOT`, `MEDHA_EPHEMERAL_ROOT` |

Example model names in the template are `openai/gpt-oss-20b` for Groq and `gemini-3.8-flash` for Gemini. Check current provider terms and account settings independently before confirming eligibility or allowlisting a model. Do not treat these examples as a statement that a model is currently free.

## Usage

### CLI

```powershell
# Run a multi-agent task using the configured execution mode.
python main.py --task "Compare the options against the constraints in this task."

# Select a mode and provide a local document.
python main.py --task "Summarize the supplied design and list unresolved questions." `
  --mode lite --document "documents/design.pdf"

# Run the separate single-agent baseline.
python main.py --baseline "Explain the trade-offs in the supplied task."

# Inspect paired-evaluation readiness without dispatching requests or creating artifacts.
python main.py --paired-evaluation --dry-run `
  --paired-task "Compare two approaches using only the facts provided."
```

The `--source-url` option accepts HTTPS sources only when their domains are explicitly approved in `MEDHA_ALLOWED_SOURCE_DOMAINS`. For retained task artifacts, pass `--persistent`; otherwise the configured ephemeral storage lifecycle applies.

### Streamlit and web workspace

```powershell
# Streamlit interface
streamlit run ui_app.py

# FastAPI service (default local address: http://127.0.0.1:8000)
python -m api

# In a second terminal, start the React/Vite frontend.
Set-Location frontend
npm ci
npm run dev
```

The API and Streamlit provider selectors expose Groq, Gemini, and Combined routes and show provider readiness. A readiness result is not provider billing confirmation.

### MCP integration

Start the MCP server over stdio with:

```powershell
python main.py --mcp
```

The server exposes:

- `run_medha_task` — run an orchestrated MEDHA task.
- `start_medha_task` — submit a background task and return a job ID.
- `get_execution_status` and `get_execution_result` — inspect a background execution.
- `get_verification_report` — retrieve the verification state.
- `run_baseline` — run the separate single-agent path.

Configure your MCP host to launch this command from the repository with the intended Python environment and local `.env` available.

## Benchmarking and evaluation

MEDHA has two distinct comparison workflows:

1. **Four-arm benchmark** (`--benchmark`) — evaluates a direct baseline and three MEDHA treatments: independent parallel specialists, dependency-aware specialists, and Full MEDHA. It uses frozen plans and records configuration and metric eligibility metadata. Benchmark export requires `VERIFICATION_MODE=strict` and explicit `--persistent` authorization.
2. **Paired evaluation** (`--paired-evaluation`) — compares the existing single-agent baseline with MEDHA Lite on the same selected task and Groq model. One evaluation-scoped budget is shared across both systems; its maximum is 16 requests and 12,000 reserved tokens. MEDHA is limited to two specialists, concurrency one, and zero repair attempts. Use `--dry-run` for no-dispatch preflight; an actual run requires `--persistent` and may make provider requests.

Paired results are written to a new timestamped directory under `benchmark/runs/`. Exploratory paired results are not statistically significant by themselves. No model-as-judge or keyword match establishes factual correctness; manual or independent expert assessment is needed. The first saved live paired evaluation ended in `PARTIAL_FAILURE` and is not a completed baseline-versus-MEDHA quality comparison.

The four-arm benchmark's automated criteria and pitfall matching are evaluation proxies, not proof of factual correctness. No claim is made that MEDHA outperforms a single-agent system.

Both commands below can make provider requests; run them only after checking readiness and the provider account's current terms:

```powershell
# Four-arm benchmark; requires VERIFICATION_MODE=strict.
python main.py --benchmark --benchmark-cases 1 --persistent

# Explicit paired evaluation.
python main.py --paired-evaluation --paired-task `
  "Compare two approaches using only the facts provided." --persistent
```

## Testing and validation

Run the offline Python suite:

```powershell
python -m pytest -q
```

Run frontend tests and the production TypeScript/Vite build:

```powershell
Set-Location frontend
npm ci
npm test
npm run build
```

Tests use mocks and deterministic fixtures for provider-facing behavior. A passing offline suite validates tested software paths; it does not establish live provider availability, free-tier eligibility, or answer quality.

## Design decisions and engineering principles

- **Explicit orchestration:** plans, dependencies, agent roles, and execution status are represented as data.
- **Evidence with provenance:** claims, evidence, and reviewer decisions remain linked rather than being reduced to a single confidence score.
- **Uncertainty over invention:** unknowns and incomplete review should remain visible in the final result.
- **Bounded work:** modes, request/token limits, retries, timeouts, repair, deliberation, and concurrency are constrained.
- **Fail closed on readiness:** unknown or unconfirmed provider pricing is not treated as free; provider switching is not a recovery strategy.
- **Separate evaluation paths:** the single-agent baseline stays direct; the paired workflow is opt-in and does not redirect the four-arm benchmark.
- **Privacy-aware storage:** ephemeral storage is the default, with persistent execution records requiring explicit configuration or authorization.

## Known limitations

- MEDHA cannot independently verify provider billing status or guarantee that a provider will not charge an account.
- Provider quota state and billing details may be incomplete or unavailable. Local execution budgets do not represent provider-side quotas.
- Token counts are estimated before dispatch. A provider-reported overrun can only stop later requests, not reverse the request already made.
- Model-generated plans, specialist outputs, claim extraction, review, repair, and synthesis can all be wrong. A reviewer stage is not a human or external truth oracle.
- Supplied documents and retrieved content can be incomplete, stale, or irrelevant. Retrieval and provenance checks do not prove source correctness.
- A partial execution can leave claims unreviewed and may not yield a fair quality comparison.
- The first live paired run ended in `PARTIAL_FAILURE`; no completed comparative quality result or performance superiority claim is available.
- The repository does not declare a formal Python version range or include a license file.

## Roadmap

Potential future work, not current guarantees:

- Broaden evidence integrations while preserving source provenance and operator-controlled access.
- Evaluate with larger, pre-registered paired samples and blinded human or expert scoring.
- Improve observability of partial results, quota state, and estimate-versus-reported token usage.
- Declare a formal supported Python version range.

## License

MEDHA is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

