"""TraceLens configuration — loads tracelens.toml from the working directory.

Uses tomllib (stdlib, Python 3.11+) for TOML parsing and plain dataclasses
for the config object. Pydantic is reserved for user-facing trace schemas
where validation error messages matter — config is internal and loaded once
at startup.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field, fields
from os import getenv
from pathlib import Path

from dotenv import load_dotenv

_DEFAULT_CONFIG_NAME = "tracelens.toml"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CostConfig:
    """Per-token cost estimates for reporting."""

    input_per_million: float = 0.15
    output_per_million: float = 0.60


@dataclass(frozen=True, slots=True)
class TraceLensConfig:
    """All TraceLens settings, loaded from tracelens.toml."""

    judge_model: str = "openai/gpt-4o-mini"
    max_claims_per_step: int = 20
    attribution_threshold: float = 0.5
    db_path: str = "tracelens.db"
    temperature: float = 0.3
    max_concurrent_verifications: int = 4
    min_call_interval_s: float = 0.0
    verification_timeout_s: int = 60
    nli_ensemble_votes: int = 3
    nli_min_agreement: float = 0.67
    use_semantic_propagation: bool = True
    api_key: str | None = None
    allowed_origins: tuple[str, ...] = ()
    max_request_bytes: int = 1_000_000
    redact_sensitive_data: bool = True
    redaction_replacement: str = "[REDACTED]"
    retention_days: int | None = None
    costs: CostConfig = field(default_factory=CostConfig)

    def validate(self) -> None:
        """Fail fast on obviously wrong config values."""
        if self.max_claims_per_step < 1:
            raise ValueError(
                f"max_claims_per_step must be >= 1, got {self.max_claims_per_step}"
            )
        if not 0.0 < self.attribution_threshold < 1.0:
            raise ValueError(
                f"attribution_threshold must be in (0, 1), got {self.attribution_threshold}"
            )
        if self.max_concurrent_verifications < 1:
            raise ValueError(
                "max_concurrent_verifications must be >= 1, "
                f"got {self.max_concurrent_verifications}"
            )
        if not 1 <= self.nli_ensemble_votes <= 10:
            raise ValueError(
                f"nli_ensemble_votes must be in [1, 10], got {self.nli_ensemble_votes}"
            )
        if not 0.5 <= self.nli_min_agreement <= 1.0:
            raise ValueError(
                f"nli_min_agreement must be in [0.5, 1.0], got {self.nli_min_agreement}"
            )
        if self.verification_timeout_s < 1:
            raise ValueError(
                f"verification_timeout_s must be >= 1, got {self.verification_timeout_s}"
            )
        if self.min_call_interval_s < 0:
            raise ValueError("min_call_interval_s must be >= 0")
        if self.max_request_bytes < 1:
            raise ValueError("max_request_bytes must be >= 1")
        if self.retention_days is not None and self.retention_days < 1:
            raise ValueError("retention_days must be >= 1 when configured")


def _known_values(cls: type, raw: dict, section: str) -> dict:
    """Keep recognised keys; warn about the rest so typos are not silently ignored."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        logger.warning("Ignoring unknown [%s] settings: %s", section, ", ".join(unknown))
    return {key: value for key, value in raw.items() if key in known}


def load_config(path: str | Path | None = None) -> TraceLensConfig:
    """Load config from a TOML file; falls back to defaults if not found.

    The search order is:
    1. Explicit `path` argument
    2. The path in the `TRACELENS_CONFIG` environment variable
    3. `tracelens.toml` in the current working directory
    4. All-defaults config (no file needed)

    `TRACELENS_API_KEY` overrides `api_key` whether or not a file is found.
    """
    load_dotenv()
    config_path = Path(path or getenv("TRACELENS_CONFIG") or Path.cwd() / _DEFAULT_CONFIG_NAME)

    raw: dict = {}
    if config_path.exists():
        with open(config_path, "rb") as f:
            raw = tomllib.load(f)

    values = _known_values(TraceLensConfig, raw.get("tracelens", {}), "tracelens")
    values["allowed_origins"] = tuple(values.get("allowed_origins", ()))
    values["costs"] = CostConfig(**_known_values(CostConfig, raw.get("costs", {}), "costs"))
    if env_key := getenv("TRACELENS_API_KEY"):
        values["api_key"] = env_key

    cfg = TraceLensConfig(**values)
    cfg.validate()
    return cfg
