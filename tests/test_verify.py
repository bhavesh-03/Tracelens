"""Tests for step-level entailment verification."""

import json
from unittest.mock import MagicMock, patch

from tracelens.config import TraceLensConfig
from tracelens.schema import Claim, StepIO, TraceStep
from tracelens.verify import build_evidence_window, verify_claim, verify_claim_ensemble


def _make_mock_step() -> TraceStep:
    return TraceStep(
        step_id="step_000",
        agent_name="tool_agent",
        step_type="tool",
        parent_step_id=None,
        io=StepIO(
            input_text="Check if file exists",
            output_text="File does not exist.",
            tool_output="ERROR: File not found",
        ),
        timestamp_ms=0.0,
        duration_ms=10.0,
        metadata={}
    )

@patch("tracelens.judge.litellm.completion")
def test_verify_grounded_claim(mock_completion: MagicMock) -> None:
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps({
        "verdict": "grounded",
        "evidence": "ERROR: File not found",
        "confidence": 0.95
    })
    mock_completion.return_value = mock_response

    claim = Claim(claim_id="c1", text="The file is missing.", source_step_id="step_001")
    parent = _make_mock_step()
    config = TraceLensConfig()

    verified_claim = verify_claim(claim, parent, config)

    assert verified_claim.verdict == "grounded"
    assert verified_claim.grounded is True
    assert verified_claim.confidence == 0.95
    assert "File not found" in verified_claim.evidence

@patch("tracelens.judge.litellm.completion")
def test_verify_ungrounded_claim(mock_completion: MagicMock) -> None:
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps({
        "verdict": "ungrounded",
        "evidence": "None",
        "confidence": 0.99
    })
    mock_completion.return_value = mock_response

    claim = Claim(
        claim_id="c2",
        text="The file exists and contains a password.",
        source_step_id="step_001"
    )
    parent = _make_mock_step()
    config = TraceLensConfig()

    verified_claim = verify_claim(claim, parent, config)

    assert verified_claim.verdict == "ungrounded"
    assert verified_claim.grounded is False
    assert verified_claim.confidence == 0.99

@patch("tracelens.judge.litellm.completion")
def test_verify_fallback_on_error(mock_completion: MagicMock) -> None:
    mock_completion.side_effect = Exception("Network timeout")

    claim = Claim(claim_id="c3", text="Random claim.", source_step_id="step_001")
    parent = _make_mock_step()
    config = TraceLensConfig()

    verified_claim = verify_claim(claim, parent, config)

    assert verified_claim.verdict == "uncertain"
    assert verified_claim.grounded is None
    assert verified_claim.confidence == 0.0
    assert "Network timeout" in verified_claim.evidence
    assert verified_claim.verification_failed is True


def test_root_evidence_includes_query_and_current_tool_result() -> None:
    root = TraceStep(
        step_id="root",
        agent_name="researcher",
        step_type="agent",
        io=StepIO(
            input_text="Investigate the ticket",
            output_text="The tool found a timeout.",
            tool_output="Gateway timeout after 30 seconds",
        ),
    )

    evidence = build_evidence_window(root, [root], trace_query="Why did checkout fail?")

    assert "Original user query" in evidence
    assert "Why did checkout fail?" in evidence
    assert "Gateway timeout after 30 seconds" in evidence


def _reply(verdict: str, confidence: float = 0.9) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = json.dumps(
        {"verdict": verdict, "evidence": "quote", "confidence": confidence}
    )
    return response


def _verify_with(replies: list) -> Claim:
    step = _make_mock_step()
    claim = Claim(claim_id="c", text="x", source_step_id=step.step_id)
    with patch("tracelens.judge.litellm.completion", side_effect=replies):
        return verify_claim_ensemble(claim, step, [step], TraceLensConfig(nli_ensemble_votes=3))


def test_two_of_three_votes_is_a_majority() -> None:
    claim = _verify_with([_reply("ungrounded"), _reply("ungrounded"), _reply("grounded")])
    assert claim.verdict == "ungrounded"
    assert claim.vote_breakdown == {"ungrounded": 2, "grounded": 1}


def test_three_way_split_is_uncertain() -> None:
    claim = _verify_with([_reply("ungrounded"), _reply("grounded"), _reply("uncertain")])
    assert claim.verdict == "uncertain"


def test_failed_call_is_not_counted_as_a_vote() -> None:
    claim = _verify_with([_reply("grounded"), Exception("bad request"), _reply("grounded")])
    assert claim.verdict == "grounded"
    assert claim.agreement_score == 1.0
    assert claim.verification_failed is False


def _timed(step_id: str, parent: str | None, start: float, end: float, output: str) -> TraceStep:
    return TraceStep(
        step_id=step_id,
        agent_name=step_id,
        step_type="agent",
        parent_step_id=parent,
        io=StepIO(output_text=output),
        timestamp_ms=start,
        duration_ms=end - start,
    )


def test_caller_output_is_not_evidence_for_a_nested_step() -> None:
    """A coordinator repeats its agents' claims after they return."""
    caller = _timed("caller", None, 0, 100, "The hotel has a yacht.")
    callee = _timed("callee", "caller", 10, 50, "The hotel has a yacht.")
    assert "yacht" not in build_evidence_window(callee, [caller, callee], "Find a hotel")
    assert "yacht" in build_evidence_window(caller, [caller, callee], "Find a hotel")


def test_finished_parent_output_is_evidence() -> None:
    first = _timed("first", None, 0, 10, "The gateway timed out.")
    second = _timed("second", "first", 10, 20, "It timed out.")
    assert "The gateway timed out." in build_evidence_window(second, [first, second])
