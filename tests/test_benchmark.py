"""The benchmark's exact-match mode doubles as an end-to-end regression test."""

from unittest.mock import patch

from benchmarks.dataset import build_cases
from benchmarks.run import AnswerCache, evaluate, exact_judge

from tracelens.config import TraceLensConfig


def test_every_planted_fault_is_found_given_a_perfect_judge() -> None:
    with exact_judge():
        report = evaluate(build_cases(), TraceLensConfig())
    misses = [r["case_id"] for r in report["rows"] if r["predicted"] != r["expected"]]
    assert report["cases"] == 48
    assert misses == []


def test_answer_cache_survives_a_restart(tmp_path) -> None:
    path = tmp_path / "answers.json"
    with patch("benchmarks.run.call_judge_json", return_value={"verdict": "grounded"}) as judge:
        for _ in range(2):
            answer = AnswerCache(path).ask("system", "user", TraceLensConfig())
            assert answer == {"verdict": "grounded"}
    judge.assert_called_once()
