from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vla_ros2.runtime.bag_report import summarize


def _action(t: float, value: float, index: int = 0) -> dict[str, Any]:
    return {"type": "action", "t": t, "chunk_index": index, "data": [value, 0.0]}


def test_steady_run() -> None:
    rows = [_action(1.0 + i / 10, i * 0.5) for i in range(10)]
    rows += [{"type": "inference", "t": 0.9, "latency_ms": ms} for ms in (100.0, 300.0)]
    summary = summarize(rows, control_hz=10.0, duration_sec=2.0)
    assert summary["latency_ms"] == {"p50": 200.0, "p95": 290.0, "max": 300.0}
    assert (summary["inferences"], summary["actions"], summary["stalls"]) == (2, 10, 0)
    assert summary["first_action_sec"] == 1.0
    assert summary["action_rate_hz"] == pytest.approx(10.0)


def test_stall_in_the_middle_and_at_the_end() -> None:
    rows = [_action(0.0, 0.0), _action(0.1, 0.0), _action(0.6, 0.0)]
    summary = summarize(rows, control_hz=10.0, duration_sec=3.0)
    assert summary["stalls"] == 2
    assert summary["max_gap_sec"] == pytest.approx(2.4)


def test_steps_are_split_at_chunk_switches() -> None:
    # The second chunk starts 2 steps in; values jump by 3 there and by 1 elsewhere.
    points = [(0.0, 0), (1.0, 1), (2.0, 2), (5.0, 2), (6.0, 3)]
    rows = [_action(i / 10, value, index) for i, (value, index) in enumerate(points)]
    summary = summarize(rows, control_hz=10.0, duration_sec=0.5)
    inside, switch = summary["step_inside_chunk"], summary["step_at_chunk_switch"]
    assert switch["max"] == pytest.approx(3 * inside["max"], rel=0.01)
    assert inside["p50"] == pytest.approx(1 / np.std([0, 1, 2, 5, 6]), abs=1e-3)


def test_no_actions() -> None:
    summary = summarize([{"type": "chunk", "t": 1.0}], control_hz=10.0, duration_sec=3.0)
    assert (summary["actions"], summary["chunks"]) == (0, 1)
    assert summary["max_gap_sec"] is None
    assert summary["latency_ms"] is None
