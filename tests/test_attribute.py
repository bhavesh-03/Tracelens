"""Tests for the causal attribution engine."""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tracelens.attribute import (
    DiagnosisError,
    compute_p_ungrounded,
    diagnose_trace,
    match_fraction,
    score_step,
)
from tracelens.config import TraceLensConfig
from tracelens.schema import Claim, StepIO, Trace, TraceStep


def test_compute_p_ungrounded() -> None:
    # Grounded with high confidence -> low probability of being ungrounded
    c1 = Claim(claim_id="1", text="x", source_step_id="s1", verdict="grounded", confidence=0.9)
    assert compute_p_ungrounded(c1) == pytest.approx(0.1)

    # Ungrounded with high confidence -> high probability of being ungrounded
    c2 = Claim(claim_id="2", text="x", source_step_id="s1", verdict="ungrounded", confidence=0.8)
    assert compute_p_ungrounded(c2) == pytest.approx(0.8)

    # Uncertain
    c3 = Claim(claim_id="3", text="x", source_step_id="s1", verdict="uncertain", confidence=0.5)
    assert compute_p_ungrounded(c3) == pytest.approx(0.5)

@patch("tracelens.attribute.match_fraction", return_value=1.0)
@patch("tracelens.attribute.verify_claim_ensemble")
@patch("tracelens.attribute.decompose_into_claims")
def test_diagnose_trace_linear_hallucination(
    mock_decompose, mock_verify, mock_match
) -> None:
    """Test a linear A -> B -> C trace where B hallucinates."""

    # 3 Steps: Root -> Agent -> Tool
    # Wait, DAG is parent-child.
    # Coordinator (s1) -> Linter (s2)
    s2 = TraceStep(
        step_id="s2", agent_name="Linter", step_type="agent", parent_step_id="s1",
        io=StepIO(input_text="code", output_text="Linter says syntax is bad")
    )
    s1 = TraceStep(
        step_id="s1", agent_name="Coordinator", step_type="router", parent_step_id=None,
        io=StepIO(input_text="code", output_text="Final: Syntax is bad")
    )
    trace = Trace(trace_id="t1", query="code", final_answer="bad", steps=[s1, s2])

    config = TraceLensConfig(attribution_threshold=0.4)

    # Mock decompose: return 1 claim per step
    def fake_decompose(text, step_id, config=None, usage=None):
        return [Claim(claim_id=f"{step_id}_c1", text="Syntax is bad", source_step_id=step_id)]
    mock_decompose.side_effect = fake_decompose

    # Mock verify:
    # Linter (s2) hallucinates (it had no tool output, just guessed)
    # Coordinator (s1) is innocent (it just copied Linter)
    def fake_verify(claim, step, trace_steps, config, **kwargs):
        if claim.source_step_id == "s2":
            claim.verdict = "ungrounded"
            claim.confidence = 0.95
        else: # s1
            claim.verdict = "grounded"
            claim.confidence = 0.99
        return claim
    mock_verify.side_effect = fake_verify

    diagnosis = diagnose_trace(trace, config)

    # s2 (Linter) should be the root cause
    assert diagnosis.root_cause_step is not None
    assert diagnosis.root_cause_step.step_id == "s2"
    assert diagnosis.root_cause_step.agent_name == "Linter"

    # Check attribution scores
    s1_attr = next(a for a in diagnosis.all_steps if a.step_id == "s1")
    s2_attr = next(a for a in diagnosis.all_steps if a.step_id == "s2")

    # s1 has no unsupported claim, so it scores 0
    assert s1_attr.attribution_score < 0.1

    # s2: severity 0.95 × (0.5 + 0.5 × 1.0)
    assert s2_attr.attribution_score == 0.95
    assert s2_attr.novel_claim_ratio == 0.95
    assert len(s2_attr.novel_claims) == 1


def _claim(text: str, verdict: str = "ungrounded", confidence: float = 0.9) -> Claim:
    return Claim("c", text, "s", verdict=verdict, confidence=confidence)


@patch("tracelens.judge.litellm.completion")
def test_match_fraction_accepts_paraphrase(mock_completion) -> None:
    mock_completion.return_value.choices[0].message.content = '{"matching_target_indices": [0]}'
    targets = [_claim("Checkout failed because Stripe did not respond."), _claim("Unrelated.")]
    sources = [_claim("The payment provider timed out.")]
    assert match_fraction(targets, sources, TraceLensConfig()) == 0.5


@patch("tracelens.judge.litellm.completion")
def test_match_fraction_ignores_invalid_indices(mock_completion) -> None:
    mock_completion.return_value.choices[0].message.content = (
        '{"matching_target_indices": [7, -1, true, "0"]}'
    )
    assert match_fraction([_claim("a b")], [_claim("c d")], TraceLensConfig()) == 0.0


def test_score_uses_strongest_unsupported_claim() -> None:
    assert score_step([], 1.0) == 0.0
    assert score_step([_claim("x", confidence=0.6), _claim("y", confidence=0.9)], 1.0) == 0.9
    assert score_step([_claim("y", confidence=0.9)], 0.0) == pytest.approx(0.45)


def test_certain_claim_that_never_reached_the_answer_is_not_reported() -> None:
    """Full confidence without propagation scores exactly the 0.5 default threshold."""
    trace = _two_step_trace()
    trace.steps[0].io.output_text = "The database is corrupted."

    def verify(claim, *args, **kwargs):
        invented = "database" in claim.text
        claim.verdict, claim.confidence = ("ungrounded" if invented else "grounded"), 1.0
        return claim

    with (
        patch("tracelens.attribute.verify_claim_ensemble", side_effect=verify),
        patch(
            "tracelens.attribute.decompose_into_claims",
            side_effect=lambda text, step_id, *_: [Claim(step_id, text, step_id)],
        ),
    ):
        diagnosis = diagnose_trace(trace, TraceLensConfig(use_semantic_propagation=False))
    assert diagnosis.all_steps[0].attribution_score == 0.5
    assert diagnosis.root_cause_step is None


def _two_step_trace() -> Trace:
    text = "The gateway timed out."
    return Trace(
        trace_id="t",
        query="q",
        final_answer=text,
        steps=[
            TraceStep(step_id="a", agent_name="A", step_type="agent", io=StepIO(output_text=text)),
            TraceStep(
                step_id="b",
                agent_name="B",
                step_type="agent",
                parent_step_id="a",
                io=StepIO(output_text=text),
            ),
        ],
    )


@patch("tracelens.judge.litellm.completion", side_effect=Exception("invalid api key"))
def test_unreachable_judge_raises_instead_of_blaming_a_step(_mock) -> None:
    with pytest.raises(DiagnosisError, match="invalid api key"):
        diagnose_trace(_two_step_trace(), TraceLensConfig())


def test_uncertain_claims_alone_never_name_a_root_cause() -> None:
    def uncertain(claim, *args, **kwargs):
        claim.verdict, claim.confidence = "uncertain", 0.9
        return claim

    with (
        patch("tracelens.attribute.verify_claim_ensemble", side_effect=uncertain),
        patch(
            "tracelens.attribute.decompose_into_claims",
            side_effect=lambda text, step_id, *_: [Claim(step_id, text, step_id)],
        ),
    ):
        diagnosis = diagnose_trace(
            _two_step_trace(), TraceLensConfig(attribution_threshold=0.01)
        )
    assert diagnosis.root_cause_step is None


def test_judge_calls_run_concurrently_and_usage_is_counted() -> None:
    lock = threading.Lock()
    active = peak = 0

    def slow_judge(**kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        extracting = "decompose" in kwargs["messages"][0]["content"]
        content = (
            {"claims": ["one", "two", "three"]}
            if extracting
            else {"verdict": "grounded", "evidence": "e", "confidence": 1.0}
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        )

    config = TraceLensConfig(max_concurrent_verifications=3, nli_ensemble_votes=2)
    with patch("tracelens.judge.litellm.completion", side_effect=slow_judge):
        usage = diagnose_trace(_two_step_trace(), config).usage

    assert 1 < peak <= 3
    assert usage["calls"] == 3 + 2 * 3 * 2  # 3 extractions, then 6 claims × 2 votes
    assert usage["prompt_tokens"] == 1500
    assert usage["estimated_cost_usd"] == pytest.approx((1500 * 0.15 + 150 * 0.60) / 1e6)
