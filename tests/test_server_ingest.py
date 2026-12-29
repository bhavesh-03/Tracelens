"""Ingestion and diagnosis lifecycle of the HTTP API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import tracelens.server as server
from tracelens.attribute import DiagnosisError
from tracelens.config import TraceLensConfig
from tracelens.schema import Diagnosis
from tracelens.store import connect, load_buffered_spans, set_diagnosis_status

FINALIZE = {"query": "q", "final_answer": "a", "run_diagnosis": False}


@pytest.fixture()
def client(monkeypatch, tmp_path: Path) -> TestClient:
    config = TraceLensConfig(db_path=str(tmp_path / "server.db"), api_key="k")
    monkeypatch.setattr(server, "_cfg", config)
    monkeypatch.setattr(server, "_conn", connect(config.db_path))
    return TestClient(server.app, headers={"X-TraceLens-API-Key": "k"})


def _push(client: TestClient, span_id: str, trace_id: str = "t", **extra):
    return client.post(
        "/v1/spans", json={"trace_id": trace_id, "span_id": span_id, "agent_name": "A", **extra}
    )


def test_unknown_span_type_is_rejected_on_arrival(client) -> None:
    assert _push(client, "s1", span_type="bogus").status_code == 422


def test_missing_parent_is_reported_and_recoverable(client) -> None:
    _push(client, "child", parent_span_ids=["root"])
    response = client.post("/v1/traces/t/finalize", json=FINALIZE)
    assert response.status_code == 422
    assert "root" in response.json()["detail"]

    _push(client, "root")
    assert client.post("/v1/traces/t/finalize", json=FINALIZE).json()["step_count"] == 2


def test_late_span_is_reported_not_dropped(client) -> None:
    _push(client, "s1")
    client.post("/v1/traces/t/finalize", json=FINALIZE)
    _push(client, "s2")
    response = client.post("/v1/traces/t/finalize", json=FINALIZE)
    assert response.status_code == 409
    assert "s2" in response.json()["detail"]
    assert len(load_buffered_spans(server._conn, "t")) == 1


def test_repeated_finalize_is_idempotent(client) -> None:
    _push(client, "s1")
    client.post("/v1/traces/t/finalize", json=FINALIZE)
    response = client.post("/v1/traces/t/finalize", json=FINALIZE)
    assert response.status_code == 200
    assert response.json()["status"] == "already_finalized"


def test_failed_diagnosis_is_visible_and_can_be_retried(client, monkeypatch) -> None:
    async def fail(trace, config):
        raise DiagnosisError("judge offline")

    async def succeed(trace, config):
        return Diagnosis(trace_id=trace.trace_id, summary="ok", diagnosed_at="2026-01-01")

    _push(client, "s1")
    monkeypatch.setattr("tracelens.attribute.diagnose_trace_async", fail)
    client.post("/v1/traces/t/finalize", json={**FINALIZE, "run_diagnosis": True})
    body = client.get("/v1/traces/t").json()
    assert (body["diagnosis_status"], body["diagnosis_error"]) == ("failed", "judge offline")

    monkeypatch.setattr("tracelens.attribute.diagnose_trace_async", succeed)
    assert client.post("/v1/traces/t/diagnose").status_code == 202
    body = client.get("/v1/traces/t").json()
    assert (body["diagnosis_status"], body["diagnosis_error"]) == ("complete", None)
    assert client.post("/v1/traces/unknown/diagnose").status_code == 404


def test_restart_marks_interrupted_diagnosis_as_failed(client) -> None:
    _push(client, "s1")
    client.post("/v1/traces/t/finalize", json=FINALIZE)
    set_diagnosis_status(server._conn, "t", "running")
    with client:  # entering the context runs the server's startup hook
        pass
    row = connect(server._cfg.db_path).execute("SELECT diagnosis_status FROM traces").fetchone()
    assert row["diagnosis_status"] == "failed"


def test_list_limit_is_bounded(client) -> None:
    assert client.get("/v1/traces?limit=100000").status_code == 422
