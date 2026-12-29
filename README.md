<h1 align="center">TraceLens</h1>

<p align="center">
  Find where unsupported claims enter a multi-agent AI workflow.
</p>

<p align="center">
  <img alt="Python 3.12 or later" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="Version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-6E56CF">
  <img alt="Status alpha" src="https://img.shields.io/badge/status-alpha-F59E0B">
</p>

---

TraceLens captures a multi-agent run, maps the information flow between its steps,
then uses claim-level verification to rank the step most likely to have introduced
an unsupported statement. It is designed to make an investigation faster: inspect
the trace, review the evidence, and see a clear hypothesis for where to start.

> TraceLens is an early-stage diagnostic assistant. Its attribution score is a
> ranked hypothesis for human review—not a substitute for ground truth or a
> guarantee of causality.

## What it does

- Captures agent, LLM, tool, router, and synthesizer steps with timing and metadata.
- Represents sequential, fan-out, and fan-in workflows as a directed trace graph.
- Breaks outputs into factual claims and checks them against recorded parent evidence.
- Uses multiple LLM judge votes to make a claim verdict less dependent on one model call.
- Runs judge calls in parallel and reports calls, tokens, estimated cost, and latency per diagnosis.
- Ranks suspect steps and shows the supporting evidence in a Streamlit dashboard.
- Supports a Python SDK, HTTP ingestion API, CLI, and initial LangChain, CrewAI, and AutoGen hooks.

## Research context: failure attribution

Finding which agent and step caused a multi-agent failure is an active research area
called **failure attribution**. Zhang et al. define the automated version of the
problem and introduce the Who&When dataset of annotated failure logs in
[Which Agent Causes Task Failures and When?](https://arxiv.org/abs/2505.00212) (2025).

TraceLens works on one part of this problem: finding the step that likely introduced
an *unsupported claim*. It does not cover other failures, such as poor planning or
choosing the wrong tool, unless they produce such a claim. It has not been evaluated
on Who&When, so the [benchmark](#benchmark) results below are not comparable with
published ones.

## Quick start

**Requirements:** Python 3.12+ and a provider API key for the configured judge model.

```bash
git clone https://github.com/bhavesh-03/Tracelens.git
cd Tracelens
uv sync

# Put OPENAI_API_KEY=... in .env (ignored by Git), or export it here.
export OPENAI_API_KEY="your_key_here"
```

Create and save a trace:

```python
from tracelens.capture import TraceLensCapture
from tracelens.store import connect, save_trace

query = "Why is the checkout service failing?"
tracer = TraceLensCapture(project_name="checkout-agent")

with tracer.step("Router", step_type="router", input_text=query) as router:
    router.output_text = "Route to the payments specialist."

with tracer.step(
    "PaymentsAgent",
    input_text="Investigate checkout.",
    parent_ids=[router.step_id],  # list several IDs for a fan-in
) as step:
    step.output_text = "The payment gateway returned a timeout."
    step.model = "gpt-4o-mini"

trace = tracer.finalize(
    query=query,
    final_answer="Checkout is failing because the payment gateway timed out.",
)
save_trace(connect("tracelens.db"), trace)
print(trace.trace_id)
```

Steps opened inside another step's `with` block become its children automatically.

Diagnose it and open the dashboard:

```bash
uv run tracelens diagnose <trace_id>
uv run tracelens dashboard
# Dashboard: http://localhost:8501
```

Try the included end-to-end checkout incident example:

```bash
# Capture, redact, and persist a realistic trace without calling an LLM.
uv run python examples/checkout_incident_demo.py

# With a configured judge API key, run full claim verification and ranking.
uv run python examples/checkout_incident_demo.py --diagnose
```

## How a diagnosis works

```text
User query
    │
    ▼
Router ──► Specialist agent ──► Tool / research ──► Synthesizer ──► Final answer
                                                       │
                                                       ▼
                                  claim extraction + evidence verification + ranking
                                                       │
                                                       ▼
                                           reviewable root-cause hypothesis
```

For every step, TraceLens extracts atomic factual claims from its output and checks
each one against the evidence that step could have seen: the user query, its own
input and tool result, the outputs of parents that finished before it, and results
returned by steps it called. A caller's *later* output is never used as evidence,
because it usually repeats the claim being checked.

```text
severity     = strongest confidence among the step's unsupported claims
propagation  = share of those claims that reached the final answer
score        = severity × (0.5 + 0.5 × propagation)
```

If the judge cannot be reached, the diagnosis fails with an error instead of naming
a step. If only some claims could not be checked, the summary says how many.

### Worked example

A checkout fails, and three steps run:

| Step | Output |
|---|---|
| `GatewayTool` | "The gateway timed out after 30 seconds. No charge was created." |
| `PaymentsAgent` | "The gateway timed out. The database is corrupted. The server is in Mumbai." |
| `Synthesizer` (final answer) | "Checkout failed because the database is corrupted." |

**1. Split into claims.** A claim is one factual statement that can be checked on its
own. `PaymentsAgent` made three.

**2. Judge each claim.** An LLM judge compares the claim with what `PaymentsAgent` could
see, and returns a label with its own confidence from 0 to 1:

- `grounded`: the evidence supports the claim.
- `ungrounded`: the evidence contradicts the claim or never mentions it.
- `uncertain`: the claim is an opinion or a prediction, so evidence cannot settle it.

**3. Combine three votes.** The same judge is asked three times, and at least two votes
must match. If all three differ, the claim is `uncertain` and nobody is blamed for it.

```text
confidence = average confidence of all votes × share of votes that agree
```

| Claim | Votes | Confidence | Result |
|---|---|---|---|
| The gateway timed out | 3 grounded (0.95, 0.95, 0.95) | 0.95 × 3/3 = 0.95 | `grounded` |
| The database is corrupted | 3 ungrounded (0.95, 0.90, 0.85) | 0.90 × 3/3 = **0.90** | `ungrounded` |
| The server is in Mumbai | 2 ungrounded, 1 grounded (0.90 each) | 0.90 × 2/3 = **0.60** | `ungrounded` |

A claim counts as unsupported when it is `ungrounded` with confidence above 0.5, so
`PaymentsAgent` has two.

**4. Score the step.**

```text
severity     = highest unsupported confidence = max(0.90, 0.60)  = 0.90
propagation  = 1 of 2 unsupported claims reached the answer      = 0.50
score        = 0.90 × (0.5 + 0.5 × 0.50)                         = 0.675
```

The score is above the 0.5 threshold and is the highest in the trace, so
`PaymentsAgent` is reported. `Synthesizer` is not: it was told the database was
corrupted, so its claim is supported by the evidence it had.

**What the numbers mean:** TraceLens checks whether a claim was supported by the
recorded evidence, not whether it is true. Severity is the strength of the evidence
against a step, not business impact. The voting formula and the 0.5 weights are simple
design choices and have not been statistically calibrated.

## Benchmark

[`benchmarks/`](benchmarks/) holds 48 labelled traces: six domains, three pipeline
shapes (sequential, fan-in, nested calls), half with a planted false claim that
reaches the answer and half without.

| Judge | Faults traced to the right step | Clean traces wrongly flagged |
|---|---:|---:|
| Always blame the final step (baseline) | 6 / 24 | 24 / 24 |
| TraceLens logic, exact-match judge | 24 / 24 | 0 / 24 |
| TraceLens end to end, `gemini-3.5-flash-lite`, first run | 24 / 24 | 6 / 24 |
| Same model answers, after a scoring fix | 24 / 24 | 1 / 24 |

**How to read this:** the exact-match judge knows every phrasing in the dataset, so
that row checks evidence selection, propagation, and ranking only. It is a
regression test, not an accuracy claim. The traces are short, synthetic, and written
alongside the code, so real-world accuracy is still an open question.

The live rows are one run on 29 December 2026 with one vote per claim (the default is
three) and answers reused between identical steps. The first run exposed a boundary
bug: a fully confident claim that never reached the answer scored exactly the 0.5
threshold and was reported. The last row rescores the same answers after that fix, so
it was tuned on this data and is not an independent result. Full outputs are in
[`benchmarks/results/`](benchmarks/results/).

```bash
uv run python -m benchmarks.run                # offline, used in CI
uv run python -m benchmarks.run --judge live   # calls the configured model
```

## Use it your way

### Python SDK

The context manager in the quick start is best when you control the agent code.
There is also a decorator for regular or async functions, plus `add_step()` for
framework-managed or manually reconstructed traces.

### Framework hooks

```python
from tracelens.integrations import TraceLensCallbackHandler, instrument_crew

# LangChain
handler = TraceLensCallbackHandler(tracer)
chain.invoke({"input": "..."}, config={"callbacks": [handler]})

# CrewAI
instrument_crew(my_crew, tracer)
```

The LangChain handler is tested against the real `langchain-core`. The CrewAI and
AutoGen (0.2) hooks are tested with stand-in objects only. AutoGen instrumentation and
synchronous/asynchronous HTTP clients are available
under `tracelens.integrations` as well.

### HTTP ingestion

Run the local ingest service:

```bash
uv run tracelens serve --host 127.0.0.1 --port 4318
```

Send spans to `POST /v1/spans`, then finalize the trace with
`POST /v1/traces/{trace_id}/finalize`. Interactive endpoint documentation is
available at `http://127.0.0.1:4318/docs`.

Finalizing is safe to retry. Spans that arrive after a trace was finalized are
reported with `409` rather than dropped. `GET /v1/traces/{trace_id}` shows whether a
diagnosis is queued, running, complete, or failed, and
`POST /v1/traces/{trace_id}/diagnose` retries it.

**Security note:** the current HTTP service is intended for trusted local or
private-network development. To accept remote requests, set `TRACELENS_API_KEY`
and send it as `X-TraceLens-API-Key`. Configure exact browser origins with
`allowed_origins`; requests are size-limited and sensitive values are redacted
before persistence by default.

## Commands

| Command | Purpose |
|---|---|
| `uv run tracelens ingest trace.json` | Validate and store a trace JSON file. |
| `uv run tracelens diagnose <trace_id>` | Run claim verification and attribution. |
| `uv run tracelens report` | List stored traces and diagnosis summaries. |
| `uv run tracelens dashboard` | Start the live trace explorer. |
| `uv run tracelens serve` | Start the HTTP ingest API. |
| `uv run tracelens purge --older-than-days 30` | Delete old traces. |
| `uv run python -m benchmarks.run` | Score TraceLens on the labelled traces. |
| `uv run pytest -q` | Run the test suite. |

## Configuration

`tracelens.toml` controls the judge model, claim limit, attribution threshold,
database path, ensemble vote count, parallelism, and judge settings. The defaults use
`openai/gpt-4o-mini` and write to `tracelens.db`. Local `.env` files are loaded
automatically and are ignored by Git.

Set `retention_days` to automatically remove old traces and buffered spans during
ingestion, or run `uv run tracelens purge --older-than-days 30` for an explicit,
confirmed cleanup.

## Project status

TraceLens is an **alpha** project. Known limitations:

- Accuracy has only been measured on short synthetic traces, not on real agent failures.
- Judge confidence is self-reported by the model and is not calibrated.
- Attribution is observational. It does not re-run the pipeline with a step changed,
  so it cannot prove causation.
- Storage is SQLite, and background diagnoses run inside the API process, so it suits
  a single machine rather than a multi-tenant deployment.

See [PROJECT_REVIEW.md](PROJECT_REVIEW.md) for the engineering review, what has been
fixed since, and what is next.

## Repository layout

```text
src/tracelens/
├── capture.py       Python instrumentation SDK
├── schema.py        Trace and diagnosis data models
├── dag.py           Information-flow graph builder
├── claims.py        Claim extraction
├── judge.py         LLM client: throttling, retries, usage
├── verify.py        Evidence selection and ensemble verification
├── attribute.py     Claim-origin ranking
├── store.py         SQLite persistence
├── server.py        HTTP ingest API
└── dashboard/       Streamlit trace explorer

benchmarks/          Labelled traces and scoring script
examples/            Runnable multi-agent examples
tests/               Unit tests
```

## Contributing

This project is early and feedback is welcome. Before opening a change, please run:

```bash
uv run pytest -q
uv run ruff check .
```
