"""Run the shipped examples offline, so they cannot silently break again."""

import runpy
import sys
from pathlib import Path

import pytest

from tracelens.store import connect, list_traces

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_defect_study(capsys) -> None:
    runpy.run_path(str(EXAMPLES / "defect_study.py"), run_name="__main__")
    assert "traced to SecurityAgent" in capsys.readouterr().out


def test_checkout_demo(tmp_path, monkeypatch, capsys) -> None:
    db = tmp_path / "demo.db"
    monkeypatch.setattr(sys, "argv", ["demo", "--db", str(db)])
    runpy.run_path(str(EXAMPLES / "checkout_incident_demo.py"), run_name="__main__")
    assert "[REDACTED_EMAIL]" in capsys.readouterr().out
    assert len(list_traces(connect(db))) == 1


@pytest.mark.parametrize("choice", ["1", "2", "3"])
def test_travel_booking(tmp_path, monkeypatch, choice) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: choice)
    runpy.run_path(str(EXAMPLES / "travel_booking.py"), run_name="__main__")
    assert len(list_traces(connect(tmp_path / "tracelens.db"))) == 1
