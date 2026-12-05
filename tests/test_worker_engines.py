"""The worker's adapter table: engines are looked up by id, not wired into the command line."""

from __future__ import annotations

import pytest

from cinewright_worker.__main__ import main
from cinewright_worker.adapter import EngineAdapter
from cinewright_worker.engines import ADAPTERS, MOCK_STAND_IN_MODELS


def test_the_command_line_offers_every_engine_of_the_table(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    usage = capsys.readouterr().out
    assert all(engine in usage for engine in ADAPTERS)
    assert "--engine-root" in usage


def test_an_engine_that_needs_a_root_refuses_to_start_without_one(capsys):
    assert ADAPTERS["wan2gp"].needs_root
    with pytest.raises(SystemExit):
        main(["--engine", "wan2gp"])
    assert "--engine-root is required with --engine wan2gp" in capsys.readouterr().err


def test_the_former_root_option_still_works(monkeypatch, tmp_path):
    seen = {}

    def build(root, data_dir):
        seen["root"] = root
        raise SystemExit(0)

    monkeypatch.setitem(ADAPTERS, "wan2gp", ADAPTERS["wan2gp"].__class__(build, needs_root=True))
    monkeypatch.setenv("CINEWRIGHT_ENROLLMENT_TOKEN", "token")
    with pytest.raises(SystemExit):
        main(["--engine", "wan2gp", "--wan2gp-root", str(tmp_path)])
    assert seen["root"] == str(tmp_path)


def test_the_mock_stands_in_for_wan2gp():
    adapter = ADAPTERS["mock"].build(None, "unused")
    assert isinstance(adapter, EngineAdapter)
    assert adapter.name == "wan2gp"
    assert [model.engine_model for model in adapter.capabilities()] == list(MOCK_STAND_IN_MODELS)
