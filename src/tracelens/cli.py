"""TraceLens CLI — entry point for all user-facing commands."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import typer

app = typer.Typer(
    name="tracelens",
    help="Find where unsupported claims enter a multi-agent AI workflow.",
    no_args_is_help=True,
)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s", level=level)


def _env_with_config(config: Path | None) -> dict[str, str]:
    """Environment that makes a child process load the same config file."""
    env = dict(os.environ)
    if config is not None:
        env["TRACELENS_CONFIG"] = str(config.resolve())
    return env


@app.command()
def ingest(
    trace_file: Path = typer.Argument(..., help="Path to a trace JSON file"),
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Ingest a trace from a JSON file into the TraceLens database."""
    _setup_logging(verbose)
    from tracelens.config import load_config
    from tracelens.schema import Trace
    from tracelens.store import connect, save_trace

    cfg = load_config(config)

    if not trace_file.exists():
        typer.echo(f"Error: file {trace_file} not found", err=True)
        raise typer.Exit(1) from None

    try:
        trace = Trace.model_validate_json(trace_file.read_text(encoding="utf-8"))
    except ValueError as e:
        typer.echo(f"Error: invalid trace file: {e}", err=True)
        raise typer.Exit(1) from None
    conn = connect(cfg.db_path)
    try:
        save_trace(conn, trace, cfg)
        typer.echo(f"✓ Ingested trace {trace.trace_id!r} ({len(trace.steps)} steps)")
    finally:
        conn.close()


@app.command()
def diagnose(
    trace_id: str = typer.Argument(..., help="Trace ID to diagnose"),
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Verify a stored trace's claims and rank the likely origin of unsupported ones."""
    _setup_logging(verbose)
    from tracelens.attribute import diagnose_trace
    from tracelens.config import load_config
    from tracelens.schema import Trace
    from tracelens.store import connect, load_trace, save_diagnosis

    cfg = load_config(config)
    conn = connect(cfg.db_path)

    try:
        typer.echo(f"Loading trace {trace_id!r} from database '{cfg.db_path}'...")
        trace_dict = load_trace(conn, trace_id)
        trace = Trace.model_validate(trace_dict)

        typer.echo(f"Diagnosing trace {trace_id!r} (this requires LLM calls)...")
        diagnosis = diagnose_trace(trace, cfg)

        save_diagnosis(conn, diagnosis)

        typer.echo(f"\n{'=' * 60}")
        typer.echo("DIAGNOSIS COMPLETE")
        typer.echo(f"{'=' * 60}")
        typer.echo(f"\nSummary:\n  {diagnosis.summary}\n")

        if diagnosis.root_cause_step:
            typer.echo("Step Breakdown:")
            for attr in diagnosis.all_steps:
                mark = "👉" if attr.step_id == diagnosis.root_cause_step.step_id else "  "
                typer.echo(
                    f"{mark} {attr.agent_name:<15} | Score: {attr.attribution_score:<5.2f} "
                    f"| Novel Claims: {len(attr.novel_claims)} "
                    f"| Impact: {attr.downstream_impact:.2f}"
                )

                # Print the actual hallucinated claims for the root cause
                if attr.step_id == diagnosis.root_cause_step.step_id and attr.novel_claims:
                    typer.echo("\n    Unsupported Claims:")
                    for c in attr.novel_claims:
                        typer.echo(f"      - {c.text}")
                        typer.echo(f"        (Confidence: {c.confidence:.2f})")

        usage = diagnosis.usage
        typer.echo(
            f"\nJudge: {usage['judge_model']} | {usage['calls']} calls | "
            f"{usage['prompt_tokens'] + usage['completion_tokens']} tokens | "
            f"~${usage['estimated_cost_usd']:.4f} | {usage['latency_s']}s"
        )
        typer.echo(
            f"\nDiagnosis saved. Run 'tracelens report --trace-id {trace_id}' to view later."
        )

    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from None
    except Exception as e:
        typer.echo(f"Unexpected error: {e}", err=True)
        raise typer.Exit(1) from None
    finally:
        conn.close()


@app.command()
def report(
    trace_id: str = typer.Option(None, "--trace-id", "-t", help="Show report for a specific trace"),
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Print a diagnostic report for stored traces."""
    _setup_logging(verbose)
    from tracelens.config import load_config
    from tracelens.store import connect, list_traces, load_diagnosis

    cfg = load_config(config)
    conn = connect(cfg.db_path)

    try:
        if trace_id:
            diag = load_diagnosis(conn, trace_id)
            if diag is None:
                typer.echo(f"No diagnosis found for trace {trace_id!r}")
                typer.echo("Run 'tracelens diagnose' first.")
                raise typer.Exit(1) from None
            typer.echo(f"\n{'=' * 60}")
            typer.echo(f"Trace: {trace_id}")
            if diag["root_cause_step_id"]:
                typer.echo(
                    f"Root Cause Candidate: {diag['root_cause_agent']} "
                    f"(step {diag['root_cause_step_id']})"
                )
            else:
                typer.echo("Root Cause Candidate: none")
            score = diag['attribution_score']
            score_str = f"{score:.2f}" if score is not None else "N/A"
            typer.echo(f"Attribution Score: {score_str}")
            typer.echo(f"Summary: {diag['summary']}")
            typer.echo(f"{'=' * 60}\n")
        else:
            traces = list_traces(conn)
            if not traces:
                typer.echo("No traces stored yet. Use 'tracelens ingest' to add traces.")
                raise typer.Exit(0) from None

            typer.echo(
                f"\n{'Trace ID':<25} {'Project':<15} {'Root Cause':<20} {'Score':<8} {'Date'}"
            )
            typer.echo("-" * 90)
            for t in traces:
                undiagnosed = "—" if t["diagnosed_at"] is None else "none found"
                root_agent = t.get("root_cause_agent") or undiagnosed
                score = t.get("attribution_score")
                score_str = f"{score:.2f}" if score is not None else "—"
                project_name = t.get("project_name", "default")

                trace_id_disp = (
                    (t['trace_id'][:22] + "...") if len(t['trace_id']) > 25 else t['trace_id']
                )
                proj_disp = (
                    (project_name[:12] + "...") if len(project_name) > 15 else project_name
                )
                root_disp = (
                    (root_agent[:17] + "...") if len(root_agent) > 20 else root_agent
                )

                typer.echo(
                    f"{trace_id_disp:<25} {proj_disp:<15} {root_disp:<20} {score_str:<8} "
                    f"{t['created_at'][:19]}"
                )
            typer.echo()
    finally:
        conn.close()


@app.command()
def dashboard(
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
) -> None:
    """Launch the interactive Streamlit dashboard."""
    import subprocess
    import sys

    dashboard_path = Path(__file__).resolve().parent / "dashboard" / "dashboard.py"
    if not dashboard_path.exists():
        typer.echo(f"Dashboard not found at {dashboard_path}", err=True)
        raise typer.Exit(1) from None

    typer.echo(f"Launching dashboard at {dashboard_path}...")
    subprocess.run(
        # The dashboard's colours are designed for the dark theme
        [sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--theme.base", "dark"],
        check=False,
        env=_env_with_config(config),
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind host"),
    port: int = typer.Option(4318, "--port", "-p", help="Bind port (default: 4318, mirrors OTLP)"),
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes (dev mode)"),
) -> None:
    """Start the TraceLens HTTP ingest API server.

    Accepts spans from any language via HTTP POST /v1/spans.
    Finalize a trace via POST /v1/traces/{trace_id}/finalize.

    Default port 4318 mirrors the OpenTelemetry OTLP HTTP port.
    """
    import uvicorn

    from tracelens.config import load_config

    cfg = load_config(config)
    if host not in {"127.0.0.1", "::1", "localhost"} and not cfg.api_key:
        typer.echo(
            "Refusing to bind beyond loopback without TRACELENS_API_KEY or api_key in config.",
            err=True,
        )
        raise typer.Exit(2) from None

    typer.echo(f"Starting TraceLens ingest API on http://{host}:{port}")
    typer.echo("  POST /v1/spans              — push a span")
    typer.echo("  POST /v1/traces/{id}/finalize — finalize + diagnose")
    typer.echo("  GET  /docs                  — interactive API docs")
    typer.echo()
    # uvicorn imports the app itself, so hand the config path over via the environment.
    os.environ.update(_env_with_config(config))
    uvicorn.run(
        "tracelens.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


@app.command()
def purge(
    older_than_days: int = typer.Option(..., "--older-than-days", min=1),
    config: Path = typer.Option(None, "--config", "-c", help="Path to tracelens.toml"),
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation"),
) -> None:
    """Permanently delete traces and buffered spans older than a retention window."""
    from tracelens.config import load_config
    from tracelens.store import connect, purge_expired_data

    if not yes and not typer.confirm(
        f"Permanently delete trace data older than {older_than_days} day(s)?"
    ):
        raise typer.Exit(0) from None
    cfg = load_config(config)
    counts = purge_expired_data(connect(cfg.db_path), older_than_days)
    typer.echo(
        f"Deleted {counts['traces']} trace(s) and {counts['buffered_spans']} buffered span(s)."
    )
