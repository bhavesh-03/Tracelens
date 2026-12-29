"""Measure root-cause accuracy on the labelled traces.

    uv run python -m benchmarks.run                 # exact-match judge, no API calls
    uv run python -m benchmarks.run --judge live    # judge_model from tracelens.toml

The exact-match judge knows every phrasing in the dataset, so it reads evidence
perfectly. It isolates TraceLens's own logic (evidence selection, propagation,
ranking) and says NOTHING about accuracy with a real model. Only ``--judge
live`` measures that; it costs money and its results vary between runs.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from benchmarks.dataset import Case, build_cases, phrasings
from tracelens.attribute import DiagnosisError, diagnose_trace
from tracelens.config import TraceLensConfig, load_config
from tracelens.judge import call_judge_json
from tracelens.schema import Claim
from tracelens.verify import build_evidence_window


def _exact_decompose(text, step_id, config, usage=None):
    sentences = [s.strip().rstrip(".") for s in text.split(". ") if s.strip()]
    return [Claim(f"{step_id}_{i}", s, step_id) for i, s in enumerate(sentences)]


def _exact_verify(claim, step, trace_steps, config, trace_query=None, usage=None):
    evidence = build_evidence_window(step, trace_steps, trace_query)
    # The routing sentence restates the user's query rather than a tool result.
    supported = step.agent_name == "Router" or any(p in evidence for p in phrasings(claim.text))
    claim.verdict = "grounded" if supported else "ungrounded"
    claim.grounded = supported
    claim.confidence = 0.95
    claim.agreement_score = 1.0
    claim.vote_breakdown = {claim.verdict: config.nli_ensemble_votes}
    return claim


def _exact_match(targets, sources, config, usage=None):
    if not targets:
        return 0.0
    source_texts = {s.text for s in sources}
    return sum(bool(source_texts & set(phrasings(t.text))) for t in targets) / len(targets)


def exact_judge():
    return patch.multiple(
        "tracelens.attribute",
        decompose_into_claims=_exact_decompose,
        verify_claim_ensemble=_exact_verify,
        match_fraction=_exact_match,
    )


class AnswerCache:
    """Ask the live judge each distinct question once, and keep the answers on disk.

    Cases built from one domain share many steps, so this saves most of the calls
    and lets an interrupted run resume. Failed calls are not stored. Repeated
    votes would all get the same answer, so it is limited to one vote per claim.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._answers = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self._lock = threading.Lock()
        self._question_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def ask(self, system_prompt, user_prompt, config, **kwargs):
        key = json.dumps([config.judge_model, config.temperature, system_prompt, user_prompt])
        with self._lock:
            question_lock = self._question_locks[key]
        with question_lock:
            if key not in self._answers:
                answer = call_judge_json(system_prompt, user_prompt, config, **kwargs)
                with self._lock:
                    self._answers[key] = answer
                    self._path.write_text(json.dumps(self._answers), encoding="utf-8")
            # Copied so that callers cannot modify the stored answer
            return dict(self._answers[key])


@contextmanager
def cached_live_judge(path: Path):
    ask = AnswerCache(path).ask
    with (
        patch("tracelens.claims.call_judge_json", ask),
        patch("tracelens.verify.call_judge_json", ask),
        patch("tracelens.attribute.call_judge_json", ask),
    ):
        yield


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _run_case(case: Case, config: TraceLensConfig) -> dict:
    try:
        diagnosis = diagnose_trace(case.trace, config)
    except DiagnosisError as exc:
        raise SystemExit(f"Stopped at {case.case_id}: {exc}") from exc
    root = diagnosis.root_cause_step
    return {
        "case_id": case.case_id,
        "kind": case.kind,
        "expected": case.expected_step,
        "predicted": root.step_id if root else None,
        "failed_claims": sum(step.failed_claims for step in diagnosis.all_steps),
        "unsupported_claims": {
            step.step_id: [claim.text for claim in step.novel_claims]
            for step in diagnosis.all_steps
            if step.novel_claims
        },
        "scores": {step.step_id: step.attribution_score for step in diagnosis.all_steps},
        "usage": diagnosis.usage,
    }


def evaluate(cases: list[Case], config: TraceLensConfig, workers: int = 1) -> dict:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda case: _run_case(case, config), cases))

    faulty = [r for r in rows if r["expected"]]
    clean = [r for r in rows if not r["expected"]]
    flagged = [r for r in rows if r["predicted"]]
    correct = [r for r in faulty if r["predicted"] == r["expected"]]
    by_kind = defaultdict(lambda: [0, 0])
    for r in rows:
        by_kind[r["kind"]][0] += r["predicted"] == r["expected"]
        by_kind[r["kind"]][1] += 1
    latencies = sorted(r["usage"]["latency_s"] for r in rows)
    return {
        "cases": len(rows),
        "top1_accuracy_on_faulty": _ratio(len(correct), len(faulty)),
        "false_positive_rate_on_clean": _ratio(
            sum(bool(r["predicted"]) for r in clean), len(clean)
        ),
        "precision": _ratio(len(correct), len(flagged)),
        "blame_last_step_baseline": _ratio(
            sum(r["expected"] == "Writer" for r in faulty), len(faulty)
        ),
        "correct_by_kind": {kind: f"{ok}/{total}" for kind, (ok, total) in by_kind.items()},
        "failed_claims": sum(r["failed_claims"] for r in rows),
        "calls": sum(r["usage"]["calls"] for r in rows),
        "estimated_cost_usd": round(sum(r["usage"]["estimated_cost_usd"] for r in rows), 4),
        "median_latency_s": latencies[len(latencies) // 2],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge", choices=["exact", "live"], default="exact")
    parser.add_argument("--votes", type=int, help="override nli_ensemble_votes")
    parser.add_argument(
        "--domains", type=int, default=6, help="use only the first N domains (8 cases each)"
    )
    parser.add_argument("--workers", type=int, default=1, help="cases to run at the same time")
    parser.add_argument(
        "--cache", type=Path, help="reuse live answers stored in this file (needs --votes 1)"
    )
    parser.add_argument("--output", type=Path, help="write the full results as JSON")
    args = parser.parse_args()

    config = load_config()
    if args.votes:
        config = replace(config, nli_ensemble_votes=args.votes)
        config.validate()
    cases = build_cases()[: args.domains * 8]

    if args.judge == "exact":
        judge = exact_judge()
    elif args.cache:
        if config.nli_ensemble_votes != 1:
            parser.error("--cache needs --votes 1")
        judge = cached_live_judge(args.cache)
    else:
        judge = nullcontext()

    with judge:
        report = evaluate(cases, config, args.workers)
    report = {
        "judge": config.judge_model if args.judge == "live" else "exact-match (no LLM)",
        "ensemble_votes": config.nli_ensemble_votes,
        "attribution_threshold": config.attribution_threshold,
        **report,
    }

    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for row in report["rows"]:
        if row["predicted"] != row["expected"]:
            print(f"MISS {row['case_id']}: expected {row['expected']}, got {row['predicted']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
