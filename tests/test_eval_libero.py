"""scripts/eval_libero.py: continuing an output file, without a model or the simulator."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_libero.py"


def _run(
    monkeypatch: pytest.MonkeyPatch, output: Path, *extra: str, backend: str = "smolvla"
) -> list[int]:
    """Run the script with stand-ins; return the tasks it ran."""

    main = runpy.run_path(str(_SCRIPT))["main"]
    ran: list[int] = []

    def run_episode(_backend: Any, task: Any, *_: Any) -> dict[str, Any]:
        ran.append(task.task_id)
        return {"success": True}

    def make_task(_suite: str, task_id: int) -> Any:
        return SimpleNamespace(task_id=task_id, env=SimpleNamespace(close=lambda: None))

    monkeypatch.setitem(main.__globals__, "Backend", lambda args: None)
    monkeypatch.setitem(main.__globals__, "Task", make_task)
    monkeypatch.setitem(main.__globals__, "run_episode", run_episode)
    argv = ["eval_libero.py", "--backend", backend, "--suites", "libero_goal"]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output), *extra])
    main()
    return ran


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_same_checkpoint_continues(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    assert _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0") == [0]
    assert _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0", "1") == [1]
    assert [row["pretrained"] for row in _rows(output)] == ["a", "a"]


def test_another_checkpoint_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.jsonl"
    _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0")
    before = output.read_bytes()
    for extra in ([], ["--allow-unnamed-checkpoint"]):
        with pytest.raises(SystemExit) as stopped:
            _run(monkeypatch, output, "--pretrained", "b", "--tasks", "0", "1", *extra)
        assert stopped.value.code == 2
        assert "used the checkpoint 'a', not 'b'" in capsys.readouterr().err
    assert output.read_bytes() == before


def test_rows_without_a_checkpoint_need_the_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.jsonl"
    _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0")
    row = _rows(output)[0]
    del row["pretrained"]
    output.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0", "1")
    assert "--allow-unnamed-checkpoint" in capsys.readouterr().err
    options = ("--pretrained", "a", "--tasks", "0", "1", "--allow-unnamed-checkpoint")
    assert _run(monkeypatch, output, *options) == [1]


def test_backends_share_a_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    assert _run(monkeypatch, output, "--tasks", "0", backend="vla_cpp") == [0]
    assert _run(monkeypatch, output, "--pretrained", "a", "--tasks", "0") == [0]
    assert _run(monkeypatch, output, "--tasks", "0", "1", backend="vla_cpp") == [1]
    assert ["pretrained" in row for row in _rows(output)] == [False, True, False]
