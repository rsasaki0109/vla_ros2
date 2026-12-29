"""Summary of a bag benchmark run (see ``vla_bag_benchmark_node``). No ROS2 needed."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def _spread(values: list[float], digits: int) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "p50": round(float(np.percentile(values, 50)), digits),
        "p95": round(float(np.percentile(values, 95)), digits),
        "max": round(max(values), digits),
    }


def _steps(actions: list[Mapping[str, Any]]) -> tuple[list[float], list[float]]:
    """Change between consecutive actions, inside a chunk and where a new chunk takes over.

    Each step is the mean over dimensions, in units of that dimension's std over the run, so
    joints, metres and a gripper can be averaged. Constant dimensions are ignored.
    """

    if len(actions) < 2 or len({len(row["data"]) for row in actions}) != 1:
        return [], []
    data = np.asarray([row["data"] for row in actions], dtype=np.float64)
    std = data.std(axis=0)
    moving = std > 1e-9
    if not moving.any():
        return [], []
    steps = (np.abs(np.diff(data[:, moving], axis=0)) / std[moving]).mean(axis=1)
    inside: list[float] = []
    switches: list[float] = []
    for before, after, step in zip(actions, actions[1:], steps, strict=False):
        same_chunk = after["chunk_index"] == before["chunk_index"] + 1
        (inside if same_chunk else switches).append(float(step))
    return inside, switches


def summarize(
    rows: Iterable[Mapping[str, Any]], *, control_hz: float, duration_sec: float
) -> dict[str, Any]:
    """Latency, action rate, stalls and action jumps.

    ``rows`` are the ``inference``, ``action`` and ``chunk`` records of the run with ``t`` in
    seconds since playback began. The wait from the last action to the end counts as a gap,
    so a runtime that stops half way does not look healthy.
    """

    rows = list(rows)
    actions = [row for row in rows if row["type"] == "action"]
    times = [float(row["t"]) for row in actions]
    gaps = [b - a for a, b in zip(times, [*times[1:], duration_sec], strict=True)] if times else []
    inside, switches = _steps(actions)
    active = duration_sec - times[0] if times else 0.0
    return {
        "duration_sec": round(duration_sec, 3),
        "control_hz": control_hz,
        "inferences": sum(row["type"] == "inference" for row in rows),
        "latency_ms": _spread([row["latency_ms"] for row in rows if row["type"] == "inference"], 1),
        "actions": len(actions),
        "chunks": sum(row["type"] == "chunk" for row in rows),
        "first_action_sec": round(times[0], 3) if times else None,
        "action_rate_hz": round(len(times) / active, 2) if active > 0 else 0.0,
        "max_gap_sec": round(max(gaps), 3) if gaps else None,
        # A gap of two control periods means at least one tick had no action.
        "stalls": sum(gap > 2.0 / control_hz for gap in gaps),
        "step_inside_chunk": _spread(inside, 3),
        "step_at_chunk_switch": _spread(switches, 3),
    }
