# TraceLens: engineering review

First reviewed 2 October 2026, updated 29 December 2026. This covers the code and
tests. It is not a penetration test or a study of real-world accuracy.

## Positioning

> TraceLens is an evidence-backed diagnostic assistant for multi-agent traces. It
> ranks likely origins of unsupported claims and shows the evidence for human review.

It does not prove causation, and the project should not claim that it does.

## Resolved findings

| Finding | Resolution |
|---|---|
| Caller output was used as evidence for nested agents, so a repeated hallucination could support itself | Evidence is limited to what a step could have seen when it ran |
| A judge outage produced a diagnosis that blamed a step | Diagnosis fails with an error; partial failures are counted in the summary |
| A 2-of-3 majority was discarded as "uncertain" | Agreement is compared at the precision of the setting |
| Averaging over all claims, and flagging claims that never reached the answer | Score uses the strongest unsupported claim and whether it propagated |
| A fully confident claim that never reached the answer was still reported (found by the live benchmark) | The score must exceed the threshold |
| Verification was sequential behind a fixed 1.5 s delay; concurrency and timeout settings had no effect | Bounded thread pool, configurable spacing, enforced timeout |
| No record of diagnosis cost | Calls, tokens, estimated cost, and latency are stored and displayed |
| No labelled evaluation | 48-case benchmark with an offline mode in CI and a live mode |
| Open ingest API, raw sensitive data, no retention | API key, origin allowlist, size limit, redaction (including secret-named keys), purge |
| Span IDs were unique across all traces, so collisions lost spans | Unique per trace |
| Late spans were deleted; invalid spans caused a 500 at finalize | Late spans return 409; invalid spans are rejected on arrival or reported with 422 |
| Background diagnosis failures were only logged | Status and error are stored, with a retry endpoint |
| Schema version without migrations | Ordered, transactional, tested migrations |
| Diagnosed traces with no finding were shown as "not diagnosed" | Status is based on whether a diagnosis exists |
| `serve --config` and `dashboard --config` were ignored | The path is passed to the child process |
| SDK could not express fan-in | `parent_ids` on `step()` and `add_step()` |
| Defect study crashed | Repaired, and the offline examples now run in the test suite |
| Lint failures and no CI | Clean Ruff run; CI runs lint, tests, benchmark, and build |

## Open findings

| Finding | Next step |
|---|---|
| Live accuracy measured once, with one model and one vote | Repeat by model and vote count, on cases not used to find bugs |
| Benchmark traces are synthetic and share an author with the code | Add traces from real agent runs, labelled independently |
| Judge confidence is not calibrated | Fit and report calibration on a larger set |
| CrewAI and AutoGen hooks are only tested with stand-ins | Add contract tests in isolated CI jobs |
| Long traces cost one call per claim per vote | Batch claims per step, stop voting once a majority is certain |
| SQLite and in-process background jobs | Postgres and a job queue if multi-user hosting is needed |
