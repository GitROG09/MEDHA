# MEDHA Benchmark Report

**Scope:** Current benchmark implementation and the saved paired evaluation `paired_20261216T053737_211277Z_bb309515`. This report separates recorded observations from interpretation. The run is exploratory and is not a completed quality comparison.

## 1. Executive Summary

MEDHA includes two distinct evaluation paths:

1. A four-arm benchmark that compares a direct baseline with three progressively more coordinated MEDHA treatments using benchmark cases and a frozen plan.
2. An explicitly invoked paired evaluation that runs the direct baseline and MEDHA Lite on the same selected task and model under one shared request/token budget.

The first saved paired run completed the baseline and MEDHA planning plus one specialist's work. MEDHA's second specialist was stopped before provider dispatch when its conservative token reservation would have taken the shared evaluation total beyond its 12,000-token ceiling. The final artifact contains four dispatched provider requests and 6,975 provider-reported tokens, with 5,025 tokens remaining after the rejected reservation.

The run demonstrates orchestration, partial-result retention, and pre-dispatch budget enforcement. It does **not** establish comparative factual accuracy or that MEDHA is more accurate than the baseline: MEDHA ended in `PARTIAL_FAILURE`, all eight extracted claims were unreviewed, and factual correctness was `NOT_EVALUATED`.

## 2. Evaluation Objectives

The benchmark arms isolate different execution choices:

- **Direct single-agent generation (`BASELINE`):** establish a simple reference path with no planner, specialist decomposition, MEDHA verification, or synthesis stages.
- **Multi-agent execution (`INDEPENDENT_PARALLEL`):** measure a planned specialist workflow without dependency scheduling, upstream-result injection, or routed messages.
- **Dependency-aware orchestration (`DEPENDENCY_AWARE`):** measure specialist work with dependencies, upstream context, and message routing.
- **Full MEDHA (`FULL_MEDHA`):** measure the configured full workflow, including deliberation, verification, synthesis, and any enabled bounded repair.

The paired evaluation has a narrower purpose: compare a direct baseline with MEDHA Lite on the same prompt and Groq model while keeping aggregate requests and tokens bounded. It is not a substitute for the four-arm design and does not measure all MEDHA modes.

## 3. Evaluation Methodology

### Four-arm benchmark

The CLI's `--benchmark` path calls `BenchmarkEvaluator.run_experiment()`, which delegates to `FourArmBenchmark`. It loads cases from `benchmark/benchmark_dataset.json`, optionally limits the number of cases, and uses each case's prompt for all arms in a task block.

For each task block, the benchmark prepares one frozen MEDHA plan, then reuses that plan for the three planned MEDHA arms. The direct baseline receives the task prompt without that plan. The four-arm execution policies are canonicalized in `benchmark/treatments.py`. Arm order uses a deterministic four-sequence Williams schedule; the implementation rotates through its sequences but does not randomly assign them. A single block/repetition does not complete the full counterbalanced cycle.

The evaluator records configuration snapshots, effective provider-call metadata, operational outcomes, and comparative metrics. It rejects known shared-stage configuration mismatches and excludes incompatible or ineligible attempts from comparative quality aggregates. Missing values carry attempt counts and missingness reasons; absent telemetry and dropped provider-call records limit what can be compared.

### Dedicated paired evaluation

`PairedEvaluationRunner` accepts either one explicit task or up to two task IDs from the benchmark dataset. It passes the same resolved prompt and Groq model to `SingleAgentBaseline` and `MedhaBenchmarkRunner`, running the baseline first and MEDHA second. The baseline is direct generation; MEDHA uses Lite with at most two specialists, concurrency one, no repair, and no deliberation.

One `ExecutionBudget.for_evaluation()` instance is scoped around both systems and passed to each runner. The maximums are 16 provider requests and 12,000 total tokens, subject to stricter configured settings. Requests reserve estimated tokens before dispatch; successful calls reconcile the reservation to provider-reported usage. A reservation that would exceed the shared ceiling is rejected before transport. Once a provider call has been dispatched, an overrun cannot be undone.

The paired artifacts report status, output, request count, token usage, verification state, and errors. They explicitly do not calculate factual correctness, use a model-as-judge, or use keyword matching to score correctness. Outputs are labelled exploratory, not statistically significant.

### Measures and missingness

The four-arm benchmark records:

- Completion status, quality eligibility, latency, request/retry/failure telemetry, and token accounting where available.
- Reference-criteria coverage and known-pitfall matching using lexical proxies.
- Language-marker proxies for uncertainty handling and evidence-quality wording.
- Verification, claim-support, rejection, and repair summaries where the verification path ran.
- Configuration compatibility, per-metric eligible sample counts, variance where calculable, and explicit missingness.

Factual correctness remains unset unless separate human scores are supplied. Lexical matching and MEDHA's model-based review are not ground-truth measures. Failed and partial executions are retained operationally but are not eligible as successful comparative-quality outputs.

The paired evaluator is even narrower: its stored output and operational metrics are not a quality score. `NOT_EVALUATED` and `NOT_AVAILABLE` are meaningful results, not zero scores.

## 4. First Paired Evaluation: Experimental Setup

### Recorded configuration

| Field | Saved value |
|---|---|
| Experiment ID | `paired_20261216T053737_211277Z_bb309515` |
| Created | `2026-12-16T05:37:37.211277+00:00` |
| Selected task | `explicit_task` (`user supplied`) |
| Provider / model | Groq / `openai/gpt-oss-20b` |
| Provider readiness | `ready`; artifact states account billing status was not independently verified |
| Baseline | Direct `SingleAgentBaseline` generation |
| MEDHA | Lite; two specialist agents created, at most two allowed; concurrency one; zero repairs; deliberation disabled |
| Request ceiling | 16 aggregate requests |
| Token ceilings | 12,000 max input tokens; 4,096 max output tokens per call; 12,000 aggregate total tokens |

Both runners received the same user task and configured provider/model. The baseline and MEDHA use different system instructions and workflows; this is a comparison of execution systems, not identical prompts at every model stage. The paired artifact does not record an immutable provider model revision, so the model identifier alone does not establish a pinned model build.

### Evaluation prompt

> A technology company must select one cloud provider for a new production workload. Provider A offers the lowest infrastructure cost but has a history of service interruptions. Provider B costs 12% more than A, meets the required uptime target, and supports migration within the available 30-day window. Provider C offers the highest uptime but costs 35% more than A and requires 60 days for migration. The company has a strict 30-day migration deadline, a fixed budget that permits at most 15% above Provider A's cost, and a mandatory uptime requirement. Compare all three providers, identify the feasible option, explain the trade-offs, and state any assumptions or missing information.

The prompt specifies relative premiums, migration time, and which options meet stated criteria. It does not provide dollar costs, migration fees, or numerical uptime percentages.

## 5. First Paired Evaluation: Results

### Outcome and shared budget

| Result | Baseline | MEDHA | Aggregate |
|---|---:|---:|---:|
| Status | `SUCCESS` | `PARTIAL_FAILURE` | `PARTIAL` |
| Dispatched requests | 1 | 3 | 4 / 16 |
| Provider-reported input tokens | 241 | 3,825 | 4,066 |
| Provider-reported total tokens | 1,514 | 5,461 | 6,975 / 12,000 |
| Retries reported | 0 | 0 | 0 |

After the four dispatched calls, the shared budget snapshot showed 12 requests and 5,025 tokens remaining. Its `stopped_reason` field was `null`; the overall paired status was nevertheless `PARTIAL` because MEDHA returned `PARTIAL_FAILURE`.

### Request-by-request accounting

All four recorded calls were successful Groq provider responses, and each reported usage metadata:

| Request | Stage | Input | Output | Total | Outcome |
|---:|---|---:|---:|---:|---|
| 1 | Baseline | 241 | 1,273 | 1,514 | Direct answer completed |
| 2 | MEDHA planning | 1,383 | 526 | 1,909 | Plan created |
| 3 | Specialist execution — Cloud Cost Analyst (T1) | 1,035 | 393 | 1,428 | Provider response succeeded; structured-output/schema validation failed |
| 4 | Specialist execution — Cloud Cost Analyst (T1) | 1,407 | 717 | 2,124 | Application-level schema correction succeeded; not a transport retry |
| **Total dispatched** |  | **4,066** | **2,909** | **6,975** | **Four provider responses** |

The two specialist-stage calls are attributed to the same T1 role in the saved execution log. T1's first provider response was received successfully, but its structured content failed `SpecialistOutputSchema` validation. `SpecialistAgent` then made a separate, bounded application-level correction request; that request succeeded and passed validation. It was not a transport retry, and all four provider-call records show retry number zero. The artifacts contain no dispatched request for T2.

The planned second specialist, **Cloud Migration Strategist (T2)**, failed with `LLMBudgetExceededError` before producing output. The saved diagnostic reports a projected local execution total of `12,479/12,000`. In this paired run, the active execution budget is the shared evaluation budget. Against the 6,975 tokens already accounted for, the rejected request's implied reservation was 5,504 tokens:

```text
6,975 already used + 5,504 estimated reservation = 12,479
12,479 projected > 12,000 maximum by 479 tokens
```

The rejection occurred during local reservation, before provider transport. It was **not** a Groq HTTP 429, and no provider usage was recorded for T2. Because the reservation was never dispatched, the final shared usage remained at four requests and 6,975 tokens. The saved artifacts do not separately serialize the reservation's input/output split; 5,504 is derived from the recorded projected total minus the pre-request aggregate usage.

### Baseline and MEDHA outputs

- **Baseline:** returned `SUCCESS` and recommended Provider B, the option explicitly described as meeting the uptime requirement and fitting within the 15% budget ceiling and 30-day deadline. Its answer also invented unsupported dollar examples (such as `$100k/month`) and numerical uptime values (such as `<99.9%` and `99.99%`). Its verification field is `NOT_AVAILABLE`.
- **MEDHA planner:** planned two specialists: T1, Cloud Cost Analyst, and T2, Cloud Migration Strategist. The plan made it into execution, but its final output was incomplete.
- **MEDHA T1:** completed after the structured-output recovery call and recommended Provider A. It introduced unsupported annual infrastructure costs, migration fees, and total projected costs, then concluded that B exceeded the budget. Those amounts were absent from the prompt. The supplied facts instead say B's premium is 12%, within the 15% ceiling, and that B meets the uptime and migration constraints.
- **MEDHA T2:** failed before provider dispatch with no output. It cannot be treated as an executed specialist analysis.

MEDHA's final answer is headed “Execution Stopped Safely.” It preserves T1's contribution and unresolved questions, labels the content unverified, and does not present the run as successful. The result contains eight claims: zero accepted, zero rejected, zero unverifiable, and all eight `UNREVIEWED`; no claims were reviewed, no evidence items were registered, and the support rate is null. Factual correctness is `NOT_EVALUATED`.

### Saved artifacts

- [`results.json`](../benchmark/runs/paired_20261216T053737_211277Z_bb309515/results.json): complete prompt, outputs, status, accounting, claims, specialist results, and provider-call records.
- [`results.csv`](../benchmark/runs/paired_20261216T053737_211277Z_bb309515/results.csv): one row per system with its stored status and output/accounting fields.
- [`evaluation_summary.md`](../benchmark/runs/paired_20261216T053737_211277Z_bb309515/evaluation_summary.md): concise experiment and task status summary.

Older four-arm smoke outputs concern a different Raft task and are excluded from this report's results and conclusions.

## 6. Interpretation

### Observed

- The baseline completed one provider request. MEDHA completed planning and one specialist contribution, then returned `PARTIAL_FAILURE`.
- The second specialist's next-call reservation would project aggregate use to 12,479 tokens, so the shared budget rejected it before dispatch.
- The structured-output recovery call was accounted for as a distinct provider request. Completed provider usage totals exactly 6,975 tokens.
- The partial MEDHA output retained the completed specialist contribution and marked its claims and answer text unverified.

### Interpretation

The run demonstrates that the paired path accounted for the baseline, planning, specialist work, and schema-recovery call against a common budget, and prevented a fifth provider request when its estimated reservation exceeded the ceiling. The budget guard preserved the work already completed rather than dispatching T2 and risking a known cap violation.

The MEDHA result is incomplete: only one of two specialists completed, and no claims were reviewed. Its final recommendation relies on cost figures not supplied by the task and contradicts the provided 12%/15% budget comparison. The baseline selects the feasible option from the stated constraints but also adds unsupported numerical detail. Neither output is a verified finding.

This single, partial pair cannot establish that MEDHA is more accurate, less accurate, or otherwise superior to the baseline. Its outputs are useful for diagnosing failure modes and orchestration behavior, not as a completed comparative quality result.

## 7. Limitations

- **Sample size:** one user-supplied task and one run; there is no estimate of variation across tasks or repeated generations.
- **Incomplete pair:** the baseline completed, while MEDHA ended in `PARTIAL_FAILURE`; MEDHA's result is not quality-eligible as a completed answer.
- **Model-generated content:** both answers contain unsupported numerical claims. MEDHA's reviewer did not review any claims in this run.
- **No independent scoring:** the artifact has no blinded human/expert factual-correctness score. MEDHA review is not ground truth.
- **Token estimation:** request admission uses conservative estimates and a per-call output reservation. Estimates are not the provider tokenizer; reconciliation occurs after dispatch, so reported usage can exceed an estimate.
- **Provider quota and billing:** the saved readiness result means local provider configuration was permitted. It does not verify account billing status, provider quota, or zero monetary cost. Token counts are not dollar cost.
- **Lexical proxies:** four-arm criteria and pitfall matching measure text overlap, not whether the answer is correct or whether it satisfies the intended constraint.
- **Model revision and configuration:** the paired result names the configured model but does not pin an immutable provider revision. Providers may also change service behavior over time.
- **Four-arm evidence is separate:** the available smoke outputs cover a different task and cannot be used to complete or validate this paired comparison.

## 8. Reproducibility

Commands below are documented for future use; none were run to create this report. Offline tests use mocks and deterministic fixtures.

### Offline Python tests

Run the complete suite:

```powershell
python -m pytest -q
```

Focused evaluation and shared-budget tests:

```powershell
python -m pytest -q tests/test_paired_evaluation.py tests/test_evaluation_budget.py tests/test_four_arm_benchmark.py tests/test_benchmark.py
```

### Paired preflight (no dispatch)

The paired `--dry-run` path checks readiness, routing, task selection, output path, and budget configuration without constructing provider clients, dispatching requests, or creating result artifacts:

```powershell
python main.py --paired-evaluation --dry-run --paired-task "Compare the options using only the facts supplied."
```

A preflight can report failure if local readiness is not configured; do not bypass that result.

### Paired evaluation (live requests)

**Warning:** This command runs the baseline and MEDHA and dispatches live provider requests. It can consume provider quota and may incur charges. Check current provider terms and local readiness before running:

```powershell
python main.py --paired-evaluation --paired-task "Compare the options using only the facts supplied." --persistent
```

To select one or two dataset cases instead, provide valid task IDs from `benchmark/benchmark_dataset.json`; repeat `--paired-task-id` to select a second case. For example:

```powershell
python main.py --paired-evaluation --paired-task-id bench_01_tech_reasoning --persistent
```

The implementation writes new paired artifacts under a timestamped directory in `benchmark/runs/`.

### Four-arm benchmark (live requests)

**Warning:** The four-arm command also dispatches live provider requests and can consume quota or incur charges. It requires `VERIFICATION_MODE=strict` and explicit persistent-export authorization:

```powershell
python main.py --benchmark --benchmark-cases 1 --benchmark-repetitions 1 --experiment-id portfolio-eval-001 --persistent
```

This command runs the separate four-arm frozen-plan benchmark; it does not route through the paired evaluation or its shared 16-request/12,000-token budget.

## 9. Future Evaluation Work

1. Complete paired runs within the existing shared budget, preserving pre-dispatch reservation and partial-result behavior.
2. Evaluate multiple representative tasks, report all attempted and completed pairs, and retain explicit missingness.
3. Add blinded independent human or domain-expert quality scoring with a documented rubric.
4. Compare answer quality alongside latency and request/token consumption, using compatible provider/model/stage settings where possible.
5. Report sample sizes and uncertainty before drawing comparative conclusions; do not infer statistical significance from a single or small exploratory sample.

## Sources

- Paired runner and budget propagation: [`benchmark/paired_evaluation.py`](../benchmark/paired_evaluation.py), [`benchmark/baseline.py`](../benchmark/baseline.py), [`benchmark/medha_runner.py`](../benchmark/medha_runner.py)
- Four-arm design and scoring: [`benchmark/four_arm.py`](../benchmark/four_arm.py), [`benchmark/treatments.py`](../benchmark/treatments.py), [`benchmark/experiment.py`](../benchmark/experiment.py), [`benchmark/evaluator.py`](../benchmark/evaluator.py), [`benchmark/metrics.py`](../benchmark/metrics.py)
- Shared request guard and structured-output recovery: [`utils/cost_policy.py`](../utils/cost_policy.py), [`core/providers/base.py`](../core/providers/base.py), [`agents/specialist_agent.py`](../agents/specialist_agent.py)
- CLI and test coverage: [`main.py`](../main.py), [`tests/test_paired_evaluation.py`](../tests/test_paired_evaluation.py), [`tests/test_evaluation_budget.py`](../tests/test_evaluation_budget.py), [`tests/test_four_arm_benchmark.py`](../tests/test_four_arm_benchmark.py), [`tests/test_benchmark.py`](../tests/test_benchmark.py)
- Project context: [`README.md`](../README.md), [`architecture.md`](./architecture.md)
