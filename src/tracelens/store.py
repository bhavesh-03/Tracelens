"""SQLite persistence for traces, steps, span_buffer, and diagnoses.

Design decisions:
- connection pool via threading.local() — safe for multi-threaded Streamlit
- Ordered migrations upgrade databases created by older versions in place
- Indexes on hot query paths (project_name, created_at, trace_id)
- span_buffer table for the HTTP ingest API (spans arrive before finalize)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tracelens.config import TraceLensConfig
from tracelens.privacy import redact_trace
from tracelens.schema import Diagnosis, Trace

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_TABLES = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY,
    trace_id TEXT UNIQUE NOT NULL,
    project_name TEXT NOT NULL DEFAULT 'default',
    query TEXT NOT NULL,
    final_answer TEXT NOT NULL,
    expected_answer TEXT,
    created_at TEXT NOT NULL,
    tags_json TEXT,
    metadata_json TEXT,
    diagnosis_status TEXT,
    diagnosis_error TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(trace_id),
    step_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    step_type TEXT NOT NULL,
    parent_step_id TEXT,
    parent_span_ids_json TEXT,
    input_text TEXT,
    output_text TEXT,
    tool_name TEXT,
    tool_args_json TEXT,
    tool_output TEXT,
    model TEXT,
    timestamp_ms REAL,
    duration_ms REAL,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS diagnoses (
    id INTEGER PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(trace_id),
    diagnosed_at TEXT NOT NULL,
    root_cause_step_id TEXT,
    root_cause_agent TEXT,
    attribution_score REAL,
    summary TEXT,
    step_scores_json TEXT,
    usage_json TEXT
);

CREATE TABLE IF NOT EXISTS span_buffer (
    id INTEGER PRIMARY KEY,
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_ids_json TEXT,
    project_name TEXT NOT NULL DEFAULT 'default',
    agent_name TEXT NOT NULL,
    span_type TEXT NOT NULL DEFAULT 'agent',
    input_text TEXT,
    output_text TEXT,
    tool_name TEXT,
    tool_args_json TEXT,
    tool_output TEXT,
    model TEXT,
    start_time_ms REAL,
    end_time_ms REAL,
    metadata_json TEXT,
    tags_json TEXT,
    received_at TEXT NOT NULL,
    UNIQUE (trace_id, span_id)
);
"""

# Created after migrations, because older tables may lack the indexed columns.
_INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_steps_trace_step ON steps(trace_id, step_id);
CREATE INDEX IF NOT EXISTS idx_traces_project   ON traces(project_name);
CREATE INDEX IF NOT EXISTS idx_traces_created   ON traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_steps_trace      ON steps(trace_id);
CREATE INDEX IF NOT EXISTS idx_diagnoses_trace  ON diagnoses(trace_id);
CREATE INDEX IF NOT EXISTS idx_buffer_trace     ON span_buffer(trace_id);
"""

CURRENT_SCHEMA_VERSION = 3


# ---------------------------------------------------------------------------
# Thread-local connection pool
# ---------------------------------------------------------------------------

class _ConnectionPool:
    """Thread-local SQLite connection pool.

    SQLite connections are not thread-safe. Rather than passing one shared
    connection everywhere (which breaks under Streamlit's multi-thread model),
    each thread gets its own connection to the same DB file.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._local = threading.local()

    def get(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None or _is_closed(conn):
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            _migrate(conn)
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None


# Module-level registry of pools keyed by resolved db_path
_pools: dict[str, _ConnectionPool] = {}
_pool_lock = threading.Lock()


def _get_pool(db_path: str | Path) -> _ConnectionPool:
    key = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).resolve())
    with _pool_lock:
        if key not in _pools:
            _pools[key] = _ConnectionPool(key)
        return _pools[key]


def _is_closed(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


# ---------------------------------------------------------------------------
# Migrations
# ---------------------------------------------------------------------------

def _run_script(conn: sqlite3.Connection, script: str) -> None:
    """Run DDL inside the open transaction (``executescript`` would commit it)."""
    for statement in script.split(";"):
        if statement.strip():
            conn.execute(statement)


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = _columns(conn, table)
    for name, declaration in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _migrate_to_v2(conn: sqlite3.Connection) -> None:
    """Multi-parent steps, and one row per (trace_id, step_id)."""
    _add_missing_columns(
        conn,
        "traces",
        {
            "project_name": "TEXT NOT NULL DEFAULT 'default'",
            "expected_answer": "TEXT",
            "tags_json": "TEXT",
            "metadata_json": "TEXT",
        },
    )
    _add_missing_columns(conn, "steps", {"parent_span_ids_json": "TEXT"})
    # Early versions inserted the steps again whenever a trace was re-saved.
    conn.execute(
        "DELETE FROM steps WHERE id NOT IN (SELECT MIN(id) FROM steps GROUP BY trace_id, step_id)"
    )


def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    """Per-trace span IDs, diagnosis status, and judge usage."""
    _add_missing_columns(
        conn, "traces", {"diagnosis_status": "TEXT", "diagnosis_error": "TEXT"}
    )
    _add_missing_columns(conn, "diagnoses", {"usage_json": "TEXT"})
    # SQLite cannot drop a UNIQUE column constraint, so rebuild the table.
    conn.execute("ALTER TABLE span_buffer RENAME TO span_buffer_old")
    _run_script(conn, _TABLES)
    shared = ", ".join(
        sorted(_columns(conn, "span_buffer_old") & _columns(conn, "span_buffer"))
    )
    conn.execute(f"INSERT INTO span_buffer ({shared}) SELECT {shared} FROM span_buffer_old")
    conn.execute("DROP TABLE span_buffer_old")


_MIGRATIONS = {2: _migrate_to_v2, 3: _migrate_to_v3}


def _migrate(conn: sqlite3.Connection) -> None:
    """Create the schema, or upgrade an older one, in a single transaction."""
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        is_new = (
            conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'traces'").fetchone() is None
        )
        _run_script(conn, _TABLES)
        if not is_new:
            # Version 2 was recorded without its changes always being applied,
            # so every migration tolerates having been (partly) applied already.
            recorded = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()["v"]
            version = recorded if recorded and recorded >= 3 else 1
            for target, migration in sorted(_MIGRATIONS.items()):
                if target > version:
                    migration(conn)
        _run_script(conn, _INDEXES)
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version) VALUES (?)", (CURRENT_SCHEMA_VERSION,)
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def connect(db_path: str | Path) -> sqlite3.Connection:
    """Return a thread-local SQLite connection, creating the schema if needed.

    Safe to call from any thread — each thread gets its own connection to
    the same database file. WAL mode allows concurrent reads during writes.
    """
    return _get_pool(db_path).get()


def save_trace(
    conn: sqlite3.Connection,
    trace: Trace,
    config: TraceLensConfig | None = None,
) -> int:
    """Persist a trace and all its steps. Returns the trace row ID.

    Uses a single transaction — a crash mid-save leaves no partial trace.
    Silently ignores duplicate trace_ids (idempotent).
    """
    trace = redact_trace(trace, config or TraceLensConfig())
    now = datetime.now(UTC).isoformat()

    with conn:
        existing = conn.execute(
            "SELECT id FROM traces WHERE trace_id = ?", (trace.trace_id,)
        ).fetchone()
        if existing is not None:
            return existing["id"]
        cursor = conn.execute(
            "INSERT INTO traces "
            "(trace_id, project_name, query, final_answer, expected_answer, "
            "created_at, tags_json, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                trace.trace_id,
                trace.project_name,
                trace.query,
                trace.final_answer,
                trace.expected_answer,
                now,
                json.dumps(trace.tags),
                "{}",
            ),
        )
        trace_row_id = cursor.lastrowid

        for step in trace.steps:
            conn.execute(
                "INSERT INTO steps "
                "(trace_id, step_id, agent_name, step_type, parent_step_id, "
                "parent_span_ids_json, input_text, output_text, tool_name, "
                "tool_args_json, tool_output, model, timestamp_ms, duration_ms, "
                "metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.trace_id,
                    step.step_id,
                    step.agent_name,
                    step.step_type,
                    step.parent_step_id,
                    json.dumps(step.parent_span_ids),
                    step.io.input_text,
                    step.io.output_text,
                    step.io.tool_name,
                    json.dumps(step.io.tool_args),
                    step.io.tool_output,
                    step.io.model,
                    step.timestamp_ms,
                    step.duration_ms,
                    json.dumps(step.metadata),
                ),
            )

    return trace_row_id or 0


def load_trace(conn: sqlite3.Connection, trace_id: str) -> dict:
    """Load a trace and its steps from the DB. Returns a dict.

    The returned dict is compatible with Trace.model_validate().
    Raises ValueError if the trace_id does not exist.
    """
    row = conn.execute(
        "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Trace {trace_id!r} not found")

    raw = dict(row)
    trace_dict = {
        "trace_id": raw["trace_id"],
        "project_name": raw.get("project_name", "default"),
        "query": raw["query"],
        "final_answer": raw["final_answer"],
        "expected_answer": raw.get("expected_answer"),
        "tags": json.loads(raw.get("tags_json") or "[]"),
    }

    step_rows = conn.execute(
        "SELECT * FROM steps WHERE trace_id = ? ORDER BY timestamp_ms, id", (trace_id,)
    ).fetchall()

    steps = []
    for sr in step_rows:
        sd = dict(sr)

        # Restore multi-parent list
        raw_ids = sd.get("parent_span_ids_json")
        if raw_ids:
            parent_span_ids = json.loads(raw_ids)
        else:
            parent_span_ids = (
                [sd["parent_step_id"]] if sd.get("parent_step_id") else []
            )

        # Build a clean step dict with only the fields TraceStep expects
        clean_step = {
            "step_id": sd["step_id"],
            "agent_name": sd["agent_name"],
            "step_type": sd["step_type"],
            "parent_step_id": sd.get("parent_step_id"),
            "parent_span_ids": parent_span_ids,
            "io": {
                "input_text": sd.get("input_text") or "",
                "output_text": sd.get("output_text") or "",
                "tool_name": sd.get("tool_name"),
                "tool_args": json.loads(sd.get("tool_args_json") or "{}"),
                "tool_output": sd.get("tool_output"),
                "model": sd.get("model"),
            },
            "timestamp_ms": sd.get("timestamp_ms", 0.0),
            "duration_ms": sd.get("duration_ms", 0.0),
            "metadata": json.loads(sd.get("metadata_json") or "{}"),
        }
        steps.append(clean_step)

    trace_dict["steps"] = steps
    return trace_dict


def save_diagnosis(conn: sqlite3.Connection, diagnosis: Diagnosis) -> int:
    """Persist a diagnosis result. Returns the diagnosis row ID."""
    with conn:
        cursor = conn.execute(
            "INSERT INTO diagnoses "
            "(trace_id, diagnosed_at, root_cause_step_id, root_cause_agent, "
            "attribution_score, summary, step_scores_json, usage_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                diagnosis.trace_id,
                diagnosis.diagnosed_at,
                diagnosis.root_cause_step.step_id if diagnosis.root_cause_step else None,
                diagnosis.root_cause_step.agent_name if diagnosis.root_cause_step else None,
                (
                    diagnosis.root_cause_step.attribution_score
                    if diagnosis.root_cause_step
                    else None
                ),
                diagnosis.summary,
                json.dumps(diagnosis.to_dict()["steps"]),
                json.dumps(diagnosis.usage),
            ),
        )
        conn.execute(
            "UPDATE traces SET diagnosis_status = 'complete', diagnosis_error = NULL "
            "WHERE trace_id = ?",
            (diagnosis.trace_id,),
        )
    return cursor.lastrowid


def set_diagnosis_status(
    conn: sqlite3.Connection, trace_id: str, status: str, error: str | None = None
) -> None:
    """Record the state of a background diagnosis: queued, running, or failed."""
    with conn:
        conn.execute(
            "UPDATE traces SET diagnosis_status = ?, diagnosis_error = ? WHERE trace_id = ?",
            (status, error, trace_id),
        )


def fail_interrupted_diagnoses(conn: sqlite3.Connection) -> int:
    """Mark diagnoses that a stopped server left queued or running as failed."""
    with conn:
        return conn.execute(
            "UPDATE traces SET diagnosis_status = 'failed', "
            "diagnosis_error = 'Interrupted by a server restart' "
            "WHERE diagnosis_status IN ('queued', 'running')"
        ).rowcount


def load_diagnosis(conn: sqlite3.Connection, trace_id: str) -> dict | None:
    """Load the most recent diagnosis for a trace. Returns None if not diagnosed."""
    row = conn.execute(
        "SELECT * FROM diagnoses WHERE trace_id = ? ORDER BY diagnosed_at DESC, id DESC LIMIT 1",
        (trace_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(row)


def list_traces(
    conn: sqlite3.Connection,
    limit: int = 50,
    project: str | None = None,
    offset: int = 0,
) -> list[dict]:
    """List traces most-recent-first with the latest diagnosis joined in.

    ``diagnosed_at`` is None if a trace has not been diagnosed. A diagnosed
    trace without a root cause has a ``diagnosed_at`` but no
    ``attribution_score``.
    """
    rows = conn.execute(
        "SELECT t.*, d.diagnosed_at, d.root_cause_step_id, d.root_cause_agent, "
        "d.attribution_score "
        "FROM traces t LEFT JOIN diagnoses d ON d.id = ("
        "SELECT id FROM diagnoses WHERE trace_id = t.trace_id "
        "ORDER BY diagnosed_at DESC, id DESC LIMIT 1"
        ") "
        "WHERE (? IS NULL OR t.project_name = ?) "
        "ORDER BY t.created_at DESC, t.id DESC LIMIT ? OFFSET ?",
        (project, project, limit, offset),
    ).fetchall()
    return [dict(r) for r in rows]


def purge_expired_data(conn: sqlite3.Connection, retention_days: int) -> dict[str, int]:
    """Delete stored traces and buffered spans older than ``retention_days``.

    Related rows are deleted first so this also works with databases created
    before foreign-key constraints were introduced for every related table.
    """
    cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
    with conn:
        trace_rows = conn.execute(
            "SELECT trace_id FROM traces WHERE created_at < ?", (cutoff,)
        ).fetchall()
        trace_ids = [row["trace_id"] for row in trace_rows]
        if trace_ids:
            placeholders = ", ".join("?" for _ in trace_ids)
            conn.execute(f"DELETE FROM diagnoses WHERE trace_id IN ({placeholders})", trace_ids)
            conn.execute(f"DELETE FROM steps WHERE trace_id IN ({placeholders})", trace_ids)
            conn.execute(f"DELETE FROM traces WHERE trace_id IN ({placeholders})", trace_ids)
        buffered = conn.execute(
            "DELETE FROM span_buffer WHERE received_at < ?", (cutoff,)
        ).rowcount
    return {"traces": len(trace_ids), "buffered_spans": buffered}


# ---------------------------------------------------------------------------
# Span buffer API (used by HTTP ingest server)
# ---------------------------------------------------------------------------

def save_span(conn: sqlite3.Connection, span: dict) -> None:
    """Buffer an incoming span before the trace is finalized."""
    now = datetime.now(UTC).isoformat()
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO span_buffer "
            "(trace_id, span_id, parent_span_ids_json, project_name, agent_name, "
            "span_type, input_text, output_text, tool_name, tool_args_json, "
            "tool_output, model, start_time_ms, end_time_ms, metadata_json, "
            "tags_json, received_at) VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                span["trace_id"],
                span["span_id"],
                json.dumps(span.get("parent_span_ids", [])),
                span.get("project_name", "default"),
                span["agent_name"],
                span.get("span_type", "agent"),
                span.get("input_text", ""),
                span.get("output_text", ""),
                span.get("tool_name"),
                json.dumps(span.get("tool_args", {})),
                span.get("tool_output"),
                span.get("model"),
                span.get("start_time_ms", 0.0),
                span.get("end_time_ms", 0.0),
                json.dumps(span.get("metadata", {})),
                json.dumps(span.get("tags", [])),
                now,
            ),
        )


def load_buffered_spans(conn: sqlite3.Connection, trace_id: str) -> list[dict]:
    """Read buffered spans without deleting them.

    Call :func:`delete_buffered_spans` only after the assembled trace has been
    committed. Keeping these operations separate prevents a failed finalize
    from destroying the only buffered copy of a trace.
    """
    rows = conn.execute(
        "SELECT * FROM span_buffer WHERE trace_id = ? ORDER BY start_time_ms, id",
        (trace_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def delete_buffered_spans(conn: sqlite3.Connection, trace_id: str, span_ids: list[str]) -> int:
    """Delete exactly the buffered spans that were successfully finalized."""
    if not span_ids:
        return 0
    with conn:
        placeholders = ", ".join("?" for _ in span_ids)
        cursor = conn.execute(
            f"DELETE FROM span_buffer WHERE trace_id = ? AND span_id IN ({placeholders})",
            [trace_id, *span_ids],
        )
    return cursor.rowcount
