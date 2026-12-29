"""Shared LLM judge client: throttling, retries, timeouts, and usage accounting.

Every model call TraceLens makes goes through :func:`call_judge_json`, so the
limits in ``TraceLensConfig`` apply uniformly and each diagnosis can report how
many calls, tokens, and (estimated) dollars it used.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import litellm

from tracelens.config import TraceLensConfig

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 4
_MAX_BACKOFF_S = 60.0


class JudgeError(RuntimeError):
    """The judge model could not produce a usable response."""


@dataclass
class JudgeUsage:
    """Thread-safe counters for the model calls made during one diagnosis."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0)
        completion = getattr(usage, "completion_tokens", 0)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt if isinstance(prompt, int) else 0
            self.completion_tokens += completion if isinstance(completion, int) else 0

    def estimated_cost_usd(self, config: TraceLensConfig) -> float:
        return (
            self.prompt_tokens * config.costs.input_per_million
            + self.completion_tokens * config.costs.output_per_million
        ) / 1_000_000


class _RateLimiter:
    """Reserve evenly spaced call slots across all threads in the process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self, interval_s: float) -> None:
        if interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + interval_s
        # Sleep outside the lock so other threads can reserve later slots.
        if slot > now:
            time.sleep(slot - now)


_limiter = _RateLimiter()


def _is_retryable(exc: Exception) -> bool:
    return isinstance(
        exc,
        (
            litellm.exceptions.RateLimitError,
            litellm.exceptions.Timeout,
            litellm.exceptions.APIConnectionError,
            litellm.exceptions.InternalServerError,
            litellm.exceptions.ServiceUnavailableError,
        ),
    )


def _backoff_seconds(exc: Exception, attempt: int) -> float:
    """Honour a provider's "retry in Ns" hint, otherwise back off exponentially."""
    hint = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    delay = float(hint.group(1)) + 1 if hint else 2.0 ** (attempt + 1)
    return min(delay, _MAX_BACKOFF_S)


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("judge response is not a JSON object")
    return data


def call_judge_json(
    system_prompt: str,
    user_prompt: str,
    config: TraceLensConfig,
    *,
    usage: JudgeUsage | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Call the configured judge and return its JSON object.

    Transient provider errors are retried with backoff. Anything else, including
    malformed output, raises :class:`JudgeError` so callers can tell "the judge
    said uncertain" apart from "the judge never answered".
    """
    for attempt in range(_MAX_ATTEMPTS):
        _limiter.wait(config.min_call_interval_s)
        try:
            response = litellm.completion(
                model=config.judge_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=config.temperature if temperature is None else temperature,
                response_format={"type": "json_object"},
                timeout=config.verification_timeout_s,
                num_retries=0,  # retries are handled here
            )
        except Exception as exc:
            if _is_retryable(exc) and attempt < _MAX_ATTEMPTS - 1:
                delay = _backoff_seconds(exc, attempt)
                logger.info("Judge call failed (%s); retrying in %.0fs", type(exc).__name__, delay)
                time.sleep(delay)
                continue
            raise JudgeError(f"{type(exc).__name__}: {exc}") from exc

        if usage is not None:
            usage.record(response)
        try:
            return _parse_json_object(response.choices[0].message.content or "")
        except (ValueError, IndexError, AttributeError) as exc:
            raise JudgeError(f"Malformed judge response: {exc}") from exc

    raise JudgeError("Judge retries exhausted")  # pragma: no cover - loop always returns/raises
