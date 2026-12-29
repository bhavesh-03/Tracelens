"""Tests for tracelens.config — config loading, defaults, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from tracelens.config import TraceLensConfig, load_config


class TestDefaults:
    """Loading config when no file exists should return all defaults."""

    def test_defaults_when_no_file(self, tmp_path: Path) -> None:
        cfg = load_config(tmp_path / "nonexistent.toml")
        assert cfg.judge_model == "openai/gpt-4o-mini"
        assert cfg.max_claims_per_step == 20
        assert cfg.attribution_threshold == 0.5
        assert cfg.db_path == "tracelens.db"
        assert cfg.temperature == 0.3
        assert cfg.max_concurrent_verifications == 4
        assert cfg.verification_timeout_s == 60
        assert cfg.redact_sensitive_data is True
        assert cfg.allowed_origins == ()

    def test_cost_defaults(self, tmp_path: Path) -> None:
        cfg = load_config(tmp_path / "nonexistent.toml")
        assert cfg.costs.input_per_million == 0.15
        assert cfg.costs.output_per_million == 0.60


class TestLoadFromFile:
    """Loading config from an actual TOML file."""

    def test_custom_values(self, tmp_path: Path) -> None:
        toml_content = """
[tracelens]
judge_model = "openai/gpt-4o-mini"
max_claims_per_step = 10
attribution_threshold = 0.5
db_path = "custom.db"
temperature = 0.3
allowed_origins = ["https://app.example.com"]
max_request_bytes = 2048
redact_sensitive_data = false
retention_days = 14

[costs]
input_per_million = 0.15
output_per_million = 0.60
"""
        config_path = tmp_path / "tracelens.toml"
        config_path.write_text(toml_content)

        cfg = load_config(config_path)
        assert cfg.judge_model == "openai/gpt-4o-mini"
        assert cfg.max_claims_per_step == 10
        assert cfg.attribution_threshold == 0.5
        assert cfg.db_path == "custom.db"
        assert cfg.temperature == 0.3
        assert cfg.allowed_origins == ("https://app.example.com",)
        assert cfg.max_request_bytes == 2048
        assert cfg.redact_sensitive_data is False
        assert cfg.retention_days == 14
        assert cfg.costs.input_per_million == 0.15
        assert cfg.costs.output_per_million == 0.60

    def test_partial_override_uses_defaults_for_rest(self, tmp_path: Path) -> None:
        toml_content = """
[tracelens]
judge_model = "openai/gpt-4o-mini"
"""
        config_path = tmp_path / "tracelens.toml"
        config_path.write_text(toml_content)

        cfg = load_config(config_path)
        assert cfg.judge_model == "openai/gpt-4o-mini"
        # Everything else is default:
        assert cfg.max_claims_per_step == 20
        assert cfg.attribution_threshold == 0.5


class TestValidation:
    """Config validation should reject obviously wrong values."""

    def test_negative_claims_raises(self) -> None:
        cfg = TraceLensConfig(max_claims_per_step=0)
        with pytest.raises(ValueError, match="max_claims_per_step"):
            cfg.validate()

    def test_threshold_out_of_range_raises(self) -> None:
        cfg = TraceLensConfig(attribution_threshold=0.0)
        with pytest.raises(ValueError, match="attribution_threshold"):
            cfg.validate()

        cfg2 = TraceLensConfig(attribution_threshold=1.5)
        with pytest.raises(ValueError, match="attribution_threshold"):
            cfg2.validate()

    def test_valid_config_passes(self) -> None:
        cfg = TraceLensConfig()
        cfg.validate()  # Should not raise

    def test_invalid_retention_raises(self) -> None:
        cfg = TraceLensConfig(retention_days=0)
        with pytest.raises(ValueError, match="retention_days"):
            cfg.validate()


class TestSources:
    def test_repository_config_matches_the_defaults(self) -> None:
        """tracelens.toml says it shows the defaults, so keep it honest."""
        repo_config = Path(__file__).parent.parent / "tracelens.toml"
        assert load_config(repo_config) == load_config(repo_config.with_name("missing.toml"))

    def test_env_var_selects_config_file(self, tmp_path: Path, monkeypatch) -> None:
        path = tmp_path / "other.toml"
        path.write_text('[tracelens]\ndb_path = "elsewhere.db"\n')
        monkeypatch.setenv("TRACELENS_CONFIG", str(path))
        assert load_config().db_path == "elsewhere.db"

    def test_api_key_env_applies_without_a_file(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("TRACELENS_API_KEY", "from-env")
        assert load_config(tmp_path / "missing.toml").api_key == "from-env"

    def test_unknown_setting_warns(self, tmp_path: Path, caplog) -> None:
        path = tmp_path / "typo.toml"
        path.write_text("[tracelens]\nnli_ensemble_vote = 5\n")
        load_config(path)
        assert "nli_ensemble_vote" in caplog.text
