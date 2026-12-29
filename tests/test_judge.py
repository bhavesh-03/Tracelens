"""Tests for the shared judge client."""

import time
from unittest.mock import MagicMock, patch

import litellm
import pytest

from tracelens.config import TraceLensConfig
from tracelens.judge import JudgeError, _RateLimiter, call_judge_json


def _response(content: str) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def _rate_limited() -> Exception:
    return litellm.exceptions.RateLimitError("retry in 3s", llm_provider="x", model="y")


def test_retries_rate_limits_using_the_provider_hint() -> None:
    with (
        patch("tracelens.judge.litellm.completion") as completion,
        patch("tracelens.judge.time.sleep") as sleep,
    ):
        completion.side_effect = [_rate_limited(), _response('{"ok": 1}')]
        assert call_judge_json("s", "u", TraceLensConfig()) == {"ok": 1}
    sleep.assert_called_once_with(4.0)


def test_gives_up_after_bounded_retries() -> None:
    with (
        patch("tracelens.judge.litellm.completion", side_effect=_rate_limited()) as completion,
        patch("tracelens.judge.time.sleep"),
        pytest.raises(JudgeError),
    ):
        call_judge_json("s", "u", TraceLensConfig())
    assert completion.call_count == 4


@pytest.mark.parametrize("content", ["not json", "[1, 2]", ""])
def test_malformed_output_raises(content: str) -> None:
    with (
        patch("tracelens.judge.litellm.completion", return_value=_response(content)),
        pytest.raises(JudgeError, match="Malformed"),
    ):
        call_judge_json("s", "u", TraceLensConfig())


def test_configured_timeout_is_passed_to_the_provider() -> None:
    with patch(
        "tracelens.judge.litellm.completion", return_value=_response("{}")
    ) as completion:
        call_judge_json("s", "u", TraceLensConfig(verification_timeout_s=7))
    assert completion.call_args.kwargs["timeout"] == 7


def test_rate_limiter_spaces_calls() -> None:
    limiter = _RateLimiter()
    start = time.monotonic()
    for _ in range(3):
        limiter.wait(0.02)
    assert time.monotonic() - start >= 0.04
