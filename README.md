# MEDHA — Direct LLM Execution

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![Groq API](https://img.shields.io/badge/Primary%20LLM-Groq-green.svg)](https://groq.com/)
[![Google Gemini API](https://img.shields.io/badge/Alternative%20LLM-Google%20Gemini-orange.svg)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/tests-offline%20suite-brightgreen.svg)]()
[![Model Context Protocol](https://img.shields.io/badge/MCP-2.3.0-purple.svg)](https://modelcontextprotocol.io/)

**SEED Hackathon 2026** | **Problem Statement 02 — Chain of Command**  
*A bounded, single-pass assistant with Groq and Gemini provider support*

---

## 1. Executive Summary

MEDHA accepts a task and optionally retrieves from explicitly supplied sources. Selecting Groq or Gemini individually uses the single-pass path: one direct generation, without planning, agents, review, repair, or deliberation. The optional **Groq planning + Gemini execution** selection is a separate multi-call route that uses Groq for planning and Gemini for orchestrated execution. Combined runs support Lite, Balanced, and Advanced modes, plus a specialist target bounded by both the selected mode and backend `MAX_CONCURRENT_AGENTS`. Transient provider failures may cause bounded retries; request limits and retry counts are reported.

- **Provider abstraction**: Supports Groq and Google Gemini through the same client interface, individually or through the explicit combined route. Provider-reported token usage is preserved when available; local input estimates are labeled as estimates.
- **Bounded execution**: Applies an estimated input-token admission limit, an output-token limit, a total request-attempt budget, request timeout, and overall execution timeout.
- **Optional source context**: Retrieves excerpts only from local documents or approved HTTPS URLs explicitly supplied with the task. Retrieval supplies context; it does not independently verify the answer.
- **Ephemeral-by-default storage**: Uses isolated execution workspaces and cleans them after completion. Persistent records require explicit configuration.
- **Operational interfaces**: Offers a CLI, FastAPI/React workspace, and MCP tools over the same execution path.
- **Separate benchmark compatibility**: Frozen-plan benchmark treatments remain available for explicit experiments; they are not the default task workflow.

MEDHA does not guarantee factual correctness. A successful status means generation completed, not that the answer was independently verified.

---

## 2. System Architecture

```mermaid
flowchart TD
    User([Task and optional supplied sources]) --> Workspace[Execution workspace]
    Workspace --> Retrieval[Optional bounded source retrieval]
    Retrieval --> Budget[Estimate input size and enforce limits]
   Budget --> Route{Provider selection}
   Route -->|Groq or Gemini| Direct[One direct provider generation]
   Route -->|Groq + Gemini| Planner[Groq planning]
   Planner --> Execution[Gemini orchestrated execution]
   Direct --> Result[Execution result]
   Execution --> Result
   Direct -->|Bounded transient retry if needed| Direct
   Execution -->|Bounded transient retry if needed| Execution
    Result --> Cleanup[Workspace cleanup]
```

---

## 3. Project Structure

```
MEDHA/
│
├── main.py                     # Interactive CLI and application entry point
├── requirements.txt            # Providers, schemas, MCP, document parsing, and local embeddings
├── .env                        # Local configuration and credentials (never committed)
├── .env.example                # Example multi-provider environment configuration
├── .gitignore                  # Git ignore rules
│
├── config/
│   ├── settings.py             # Multi-provider environment configuration & validation
│   └── logging_config.py       # Credential-redacting structured logging
│
├── core/
│   ├── llm_client.py           # Provider factory & global singleton manager
│   ├── providers/
│   │   ├── base.py             # BaseLLMClient abstract base class
│   │   ├── groq_client.py      # Groq implementation (AsyncGroq, JSON mode, retry)
│   │   └── gemini_client.py    # Google Gemini implementation (google.genai, retries)
│   ├── orchestrator.py         # Master workflow controller & execution manager
│   ├── planner.py              # Dynamic task planner & role decomposer
│   ├── agent_factory.py        # Dynamic agent creation & role routing
│   ├── execution_engine.py     # Dependency-aware concurrent executor
│   ├── task_manager.py         # Subtask state machine & dependency DAG
│   └── workflow.py             # Lifecycle stage tracker & audit trail
│
├── api/
│   ├── app.py                  # FastAPI app, lifecycle, CORS, and built frontend fallback
│   ├── routes.py               # Execution, history, SSE, verification, settings, and benchmark routes
│   ├── execution_manager.py    # Bounded async web execution registry
│   ├── persisted_records.py    # Safe readers for JSON execution and benchmark reports
│   ├── schemas.py              # Validated API request and response models
│   └── security.py             # Credential redaction for API payloads
│
├── frontend/
│   ├── src/                    # React/TypeScript workspace pages and components
│   ├── package.json            # Vite, Tailwind, React Flow, Recharts, and test scripts
│   └── vite.config.ts          # Local API proxy and frontend test setup
│
├── agents/
│   ├── base_agent.py           # Abstract agent base class
│   ├── specialist_agent.py     # Dynamic domain specialist implementation
│   ├── research_agent.py       # Literature and state-of-the-art specialist
│   ├── analyst_agent.py        # Quantitative & bottleneck analysis specialist
│   ├── technical_agent.py      # Engineering specification specialist
│   ├── critic_agent.py         # Vulnerability & edge-case specialist
│   ├── reviewer_agent.py       # Independent adversarial claim auditor
│   └── synthesizer_agent.py    # Evidence-grounded final synthesizer
│
├── communication/
│   ├── message.py              # Structured inter-agent message schema
│   ├── message_bus.py          # Asynchronous queue-based message broker
│   └── shared_context.py       # Thread-safe shared knowledge repository
│
├── retrieval/
│   ├── document_parser.py      # PDF, DOCX, HTML, and text extraction
│   ├── chunker.py              # Bounded chunks with source location metadata
│   ├── embedding_engine.py     # Local FastEmbed adapter
│   ├── store.py                # Per-execution SQLite FTS5/vector index
│   ├── reranker.py             # Reciprocal-rank fusion
│   └── retriever.py            # Local and allowlisted HTTPS source ingestion
│
├── storage/
│   └── workspace.py            # Isolated execution workspaces, TTL cleanup, watchdog
│
├── verification/
│   ├── claim_extractor.py      # Discrete claim and assumption extractor
│   ├── evidence_ledger.py      # Centralized claim and evidence ledger
│   ├── claim_validator.py      # Heuristic validator for ungrounded claims
│   ├── adversarial_reviewer.py # Multi-criteria claim audit coordinator
│   └── repair_engine.py        # Iterative targeted claim repair engine
│
├── models/
│   ├── schemas.py              # Enums (TaskStatus, MessageType, ClaimStatus)
│   ├── execution_events.py     # Typed execution lifecycle event schema
│   ├── task_models.py          # SubTask, TaskPlan, TaskResult schemas
│   ├── agent_models.py         # AgentConfig and AgentResponse schemas
│   └── verification_models.py  # Claim, Evidence, ReviewFeedback, Report
│
├── benchmark/
│   ├── baseline.py             # Single-agent direct baseline runner
│   ├── medha_runner.py         # MEDHA workflow benchmark runner
│   ├── evaluator.py            # Comparative evaluation engine
│   ├── metrics.py              # Statistical scoring and request-count metrics
│   ├── benchmark_dataset.json  # Curated multi-domain evaluation cases
│   ├── benchmark_report.json   # Exported quantitative JSON report
│   └── benchmark_results.csv   # Exported task-by-task CSV report
│
├── mcp_server/
│   ├── server.py               # Official Model Context Protocol (MCP) server
│   └── tools.py                # MCP tool implementations & execution cache
│
├── utils/
│   ├── helpers.py              # ID generators, JSON sanitizers, timestamps
│   ├── logger.py               # Structured ExecutionRecord and file logger
│   ├── retry.py                # Exponential backoff, jitter, Retry-After & quota classification
│   └── token_tracker.py        # Thread-safe provider request/status tracker
│
├── tests/
│   ├── test_settings.py        # Multi-provider configuration & validation tests
│   ├── test_llm_client.py      # Groq, Gemini, retries, quota exhaustion, request limits
│   ├── test_agent_factory.py   # Dynamic agent creation and planning tests
│   ├── test_message_bus.py     # Message bus routing and concurrency tests
│   ├── test_verification.py    # Claim extraction, ledger, and auditing tests
│   ├── test_repair.py          # Targeted repair and re-review tests
│   ├── test_orchestrator.py    # Truthful execution status (SUCCESS, PARTIAL, FAILED) tests
│   ├── test_mcp.py             # MCP server tool execution tests
│   └── test_benchmark.py       # Benchmark evaluation and metric tests
│
├── documents/                  # Optional local MCP document root (user data, ignored)
├── data/                       # Optional Persistent Mode execution stores (ignored)
└── logs/                       # Persistent Mode execution traces; Ephemeral Mode skips reports
```

---

## 4. Setup and Installation

### Prerequisites
- Python 3.13+
- Active **Groq API Key** (Primary) and/or **Google Gemini API Key** (Alternative)

### Installation

1. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If script execution is restricted on Windows, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
    Retrieval uses PyMuPDF and python-docx for parsing, plus FastEmbed for local CPU embeddings. The first retrieval may download the configured embedding model to the machine's shared model cache. This is not a paid embedding API.

3. **Configure credentials in `.env`**:
   Copy `.env.example` to `.env` and configure your chosen provider:

   **Primary Provider — Groq (Default):**
   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   TEMPERATURE=0.2
   ```

   **Alternative Provider — Google Gemini:**
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.8-flash
   TEMPERATURE=0.2
   ```

Set `MEDHA_ALLOWED_SOURCE_DOMAINS` to a comma-separated allowlist before using `--source-url`. Online fetching is disabled for hosts not on that list.

---

## 5. Usage

### 1. Interactive Command Line Interface
Launch the interactive MEDHA assistant:
```powershell
python main.py
```

### 2. Direct Task Execution
Run a single task directly via CLI:
```powershell
python main.py --task "Explain how database indexes help queries."
```
By default this uses Ephemeral Mode. `--full` prints the complete audit; an execution JSON file is written only in Persistent Mode.

### MEDHA Intelligence Workspace
Start the local FastAPI backend in one terminal:
```powershell
python -m api
```

Start the React development server in another terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173`. FastAPI is available at `http://127.0.0.1:8000`; its interactive API schema is at `http://127.0.0.1:8000/docs`. Both services bind to loopback by default. In production, `npm run build` writes `frontend/dist`; FastAPI serves the built application and client-side routes when that directory exists.

The workspace submits to the same `MedhaOrchestrator` single-pass path as the CLI. Provider state reflects backend configuration metadata only and is never probed with a live request. API keys are not returned. Local documents must already exist beneath `MEDHA_DOCUMENTS_DIR`; source URLs must be credential-free HTTPS URLs on `MEDHA_ALLOWED_SOURCE_DOMAINS`. Web executions use the configured storage mode. In ephemeral mode, bounded web history is held in memory and is lost when the API process restarts. Token usage is shown only when provider-reported or estimated data is available, with its source labeled.

Run the frontend checks with `cd frontend; npm test; npm run build`. Python API and event tests use mocked orchestrators and do not call a live provider.

Single-provider CLI, API, and MCP runs use the single-pass path. The combined Groq/Gemini web and Streamlit route supports Lite, Balanced, and Advanced orchestration modes. The legacy CLI `--mode` flag remains only for command-line compatibility and does not change single-pass execution. `MAX_LLM_CALLS_PER_TASK` limits total provider attempts, including retries. `MAX_INPUT_TOKENS_PER_TASK` is enforced using a local estimate; provider-reported usage, when available, is recorded separately. `MAX_OUTPUT_TOKENS_PER_CALL` sets the completion limit. `PROVIDER_REQUEST_TIMEOUT_SECONDS` optionally bounds each provider request, while `EXECUTION_TIMEOUT_SECONDS` bounds the complete task.

Supply local sources explicitly with repeated `--document` arguments:
```powershell
python main.py --task "Summarize the supplied policy." --document .\documents\policy.pdf --document .\documents\appendix.docx
```

Approved HTTPS sources can be supplied with `--source-url`:
```powershell
python main.py --task "Explain the current setting." --source-url https://docs.example.org/guide.html
```
The host must be listed in `MEDHA_ALLOWED_SOURCE_DOMAINS`; only HTTPS is accepted, each redirect is rechecked, and non-public IP destinations are rejected. No source is fetched if neither documents nor URLs are provided.

### Execution Storage

- **Ephemeral Mode (default):** per-execution workspace, in-memory SQLite retrieval index, no execution JSON or MCP job files, content-redacted application logs, and cleanup on success, failure, timeout, or cancellation.
- **Persistent Mode:** opt in with `MEDHA_STORAGE_MODE=persistent` or `--persistent`. Execution records and retrieval indexes may be retained until `MEDHA_PERSISTENT_RETENTION_DAYS` expires.

For MCP, choose `MEDHA_STORAGE_MODE` before starting the server. An ephemeral background result is held in memory while it awaits delivery, then cleared after `get_execution_result`; unclaimed results expire after `MEDHA_MCP_RESULT_TTL` seconds.

Ephemeral Mode is an application-level non-retention policy, not physical erasure. MEDHA cannot delete data already sent to Groq/Gemini, terminal captures, OS swap/crash dumps, backups, or the user's original files. FastEmbed model weights may persist in a shared model cache; they are generic model files, not task content. MEDHA does not encrypt Persistent Mode files at rest.

### Hybrid Knowledge Retrieval

Retrieval is activated only when a task supplies `--document` paths or approved `--source-url` values. MEDHA does not crawl the repository or search the public web automatically.

- Supported local types: PDF, DOCX, TXT, Markdown, reStructuredText, CSV, JSON, and HTML.
- PDF parsing retains page numbers; DOCX parsing retains section headings where available.
- Chunks retain source ID, name, reference, chunk ID, page/heading, source type, and retrieval timestamp.
- SQLite FTS5 provides BM25 keyword ranking. FastEmbed generates local vectors. Reciprocal-rank fusion combines the two rankings; no paid embedding API is used.
- Retrieved excerpts are added to the generation context with their source references. MEDHA does not run a reviewer or independently validate citations in single-pass mode.
- Ephemeral Mode keeps chunks and vectors in an execution-local in-memory SQLite database. Persistent Mode stores an execution-local SQLite index under `data/executions/` and expires it according to the retention setting.
- The local embedding model may be downloaded on first use and cached outside the execution workspace. It is generic model data, not a document or task artifact.

If no relevant excerpts are found or retrieval fails, MEDHA records retrieval diagnostics and does not claim that unavailable sources were used. The generated answer is not independently verified.

### 3. Single-Agent Baseline
Run a task using the un-orchestrated single-agent baseline for direct comparison:
```powershell
python main.py --baseline "Design a high-throughput financial ledger processing 100k TPS."
```

### 4. Four-Arm Benchmark Suite
Run the four-arm frozen-plan experiment comparing the single-agent baseline, independent specialists, dependency-aware execution, and full MEDHA:
```powershell
python main.py --benchmark --persistent --benchmark-cases 2 --benchmark-repetitions 1 --experiment-id pilot-01
```
Each explicit experiment ID produces `benchmark/experiments/<experiment-id>.json` and `.csv`. Existing files are never overwritten. `--benchmark-output` selects a directory within `benchmark/`, for example `--benchmark-output experiments/run-01`.
Benchmark startup requires `VERIFICATION_MODE=strict` and the explicit `--persistent` flag. Do not run until the dataset, source packets, scoring process, budget, and pre-pilot authorization checklist are approved.

#### Benchmark Status and Protocol

The evaluator prepares one frozen plan per task block and reuses it for arms B, C, and D; arm A calls the baseline directly. Each run gets a fresh plan copy and independent provider-call accounting. The deterministic four-sequence schedule rotates through A-B-D-C, B-C-A-D, C-D-B-A, and D-A-C-B. Planned and actual orders are both exported, along with whether a complete, uninterrupted four-sequence cycle occurred.

Results are exploratory and do not claim statistical significance. Configuration mismatches or unknown required settings remain visible in trial records and exclude incompatible trials from comparative aggregates. Automated completeness, pitfall, uncertainty, and evidence-quality metrics are proxies, not factual correctness. No human factual score is fabricated; factual correctness remains null without an actual blinded human or independent expert score.

Provider-reported immutable model revisions and provider SDK default timeout durations may be unavailable. These are recorded as unavailable compatibility limitations, not assumed equal and not alone grounds to reject an otherwise matching requested configuration. `MODEL_VERSION` is an operator-supplied label, not provider-attested revision metadata. Set `PROVIDER_REQUEST_TIMEOUT_SECONDS` to apply and record an explicit request timeout; blank uses the provider SDK default.

Effective settings are compared by recorded stage: planning, specialist execution, claim extraction, verification/reviewer, repair, synthesis, and deliberation. Reviewer temperature (`0.1`) is compared with reviewer calls, not the global specialist/synthesis temperature (`0.2`). D-only deliberation calls and their remaining-time timeout are recorded as treatment-specific; they are not compared as if B/C should execute deliberation. Differences within a stage shared by B/C/D remain incompatible. Missing stage metadata or dropped provider-call records makes effective configuration indeterminate and excludes comparative aggregates; a known retained mismatch remains incompatible.

Only a nonempty successful output is eligible for answer-quality aggregates. Failed, partial, empty, and interrupted attempts remain in the JSON/CSV outputs with diagnostics and any available answer. Verification metrics for arm A are null/N/A because verification is not executed. Missing values retain eligible counts, attempt counts, and missingness reasons in JSON.

Operational aggregates include all attempts; comparative aggregates apply compatibility and metric eligibility separately. Legacy `aggregate_results` retains operational top-level fields for compatibility and labels them; use nested `operational` and `comparative` objects for unambiguous interpretation. Trial-level timeouts are `TIMED_OUT`; provider-call timeouts are reported separately.

Provider-call records retain request status, retry/fallback attribution, per-call settings, and stage. They do not collect or report token usage.

MEDHA does not calculate or report dollar costs. Use the provider's billing console for actual charges.

Tests use mocked providers and deterministic fixtures. Do not treat successful mocked tests as evidence of live provider behavior. The benchmark command is an explicit live experiment and should only be run intentionally with valid provider configuration.

No live provider call is required to run the automated test suite. Live requests should be made separately and intentionally, with a known provider budget; mocked tests do not establish live API reliability or factual accuracy.

Known limitations to retain when interpreting results:
- Claim-kind classification is heuristic and can miss unusual or misleading phrasing, including performance targets framed as implied measurements. It should be evaluated against a deliberately constructed difficult-claims set.
- MEDHA does not report provider billing and cannot observe usage from other applications sharing the provider account.

### 5. Model Context Protocol (MCP) Server
Start MEDHA as a standard MCP server over stdio:
```powershell
python main.py --mcp
```
Exposed Tools:
- `run_medha_task(task: str, documents: list[str] = [], source_urls: list[str] = [])`
- `start_medha_task(task: str, documents: list[str] = [], source_urls: list[str] = [])`
- `get_execution_status(execution_id: str)`
- `get_execution_result(job_id: str)`
- `run_baseline(task: str, model: str = "")`

In Ephemeral Mode, MCP local document paths must resolve under `MEDHA_DOCUMENTS_DIR`. A background result stays in memory awaiting delivery; fetching it clears task-specific result data. Select Persistent Mode before server startup if durable MCP recovery is required.

---

## 6. Truthful Execution Statuses

Single-pass status describes generation, not factual accuracy:
- **`SUCCESS`**: The provider returned an answer and no retrieval interruption was recorded. The answer has not been independently verified.
- **`PARTIAL_FAILURE`**: An answer was returned, but optional source retrieval was incomplete.
- **`FAILED`**: No usable answer was returned, for example because of a budget, timeout, authentication, quota, or provider error. The result includes a safe error category and provider/request metadata where available.

---

## 7. Rate Limiting, Retries, and Quota Troubleshooting

MEDHA's resilient retry engine ([`utils/retry.py`](file:///C:/MEDHA/utils/retry.py)) differentiates between transient rate limits and daily quota limits:

| Error Type | Status Code | Classification | Behavior |
| :--- | :--- | :--- | :--- |
| **Transient Rate Limit (RPM / TPM)** | `429` | Retryable (`LLMRateLimitError`) | Backs off exponentially with jitter and honors `Retry-After` headers for short delays. |
| **Daily / Monthly Quota Limit (RPD)** | `429` | Non-retryable (`LLMQuotaExhaustedError`) | Fails immediately with clear diagnostic guidance. Does **not** retry or hang for 18 hours. |
| **Authentication / Permission** | `401` / `403` | Non-retryable (`LLMAuthError`) | Fails immediately. Check your `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env`. |
| **Invalid / Unavailable Model** | `404` | Non-retryable (`LLMModelNotFoundError`) | Fails immediately. Verify `GROQ_MODEL` or `GEMINI_MODEL` spelling. |
| **Temporary Server Failure** | `500` / `502` / `503` / `504` | Retryable (`LLMServerError`) | Automatically retries up to `MAX_RETRIES=3` with exponential backoff. |
| **Network Timeout** | `408` / `Timeout` | Retryable (`LLMTimeoutError`) | Retries with backoff up to `EXECUTION_TIMEOUT_SECONDS=180.0`. |

---

## 8. Automated Testing

All unit tests use mock responses to ensure zero external API charges during testing.

Run the test suite:
```powershell
.\.venv\Scripts\pytest -v
```
Tests use mocked provider responses. Use the actual pytest summary from the current checkout; a passing mock suite does not establish live API reliability or factual accuracy.

---

## 9. License

Developed for the **SEED Hackathon 2026** — Problem Statement 02 (Chain of Command).
