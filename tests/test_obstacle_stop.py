from __future__ import annotations

import math

import numpy as np
import pytest

from vla_ros2.obstacle_stop import ObstacleStop, ObstacleStopConfig, scan_points

CONFIG = ObstacleStopConfig(robot_radius_m=0.2, margin_m=0.1)


def _points(*xy: tuple[float, float]) -> np.ndarray:
    return np.array([complex(x, y) for x, y in xy], dtype=np.complex128)


def _drive(points: np.ndarray, x: float, yaw_rate: float, *, seconds: float = 20.0) -> float:
    """Drive with a scan every 0.05 s; returns the nearest that the robot's middle came."""

    stop = ObstacleStop(CONFIG)
    position, yaw, nearest = 0j, 0.0, math.inf
    for _ in range(int(seconds / 0.05)):
        seen = (points - position) * np.exp(-1j * yaw)
        limited = stop.limit(seen, x, 0.0, yaw_rate)
        position += complex(limited.linear_x, limited.linear_y) * np.exp(1j * yaw) * 0.05
        yaw += yaw_rate * 0.05
        nearest = min(nearest, float(np.abs(points - position).min()))
    return nearest


def test_leaves_a_free_way_alone() -> None:
    stop = ObstacleStop(CONFIG)
    for points in (_points(), _points((3.0, 0.0)), _points((0.5, 0.35)), _points((-0.4, 0.0))):
        limited = stop.limit(points, 0.3, 0.0, 0.0)
        assert (limited.linear_x, limited.linear_y) == (0.3, 0.0)
        assert math.isinf(limited.free_m)


def test_slows_down_and_stops() -> None:
    stop = ObstacleStop(CONFIG)
    speeds = [
        stop.limit(_points((x, 0.0)), 0.5, 0.0, 0.0).linear_x for x in (2.0, 0.6, 0.45, 0.3, 0.25)
    ]
    assert speeds[0] == 0.5
    assert 0.5 > speeds[1] > speeds[2] > 0.0
    assert speeds[3] == speeds[4] == 0.0


def test_can_drive_away_from_what_is_too_near() -> None:
    stop = ObstacleStop(CONFIG)
    near = _points((0.25, 0.0))
    assert stop.limit(near, 0.3, 0.0, 0.0).linear_x == 0.0
    assert stop.limit(near, -0.3, 0.0, 0.0).linear_x == -0.3


def test_looks_along_the_curve() -> None:
    stop = ObstacleStop(CONFIG)
    # A left curve with a radius of 0.5 m meets the first point, but not the second one.
    assert stop.limit(_points((0.5, 0.3)), 0.5, 0.0, 1.0).linear_x < 0.5
    assert stop.limit(_points((0.6, -0.2)), 0.5, 0.0, 1.0).linear_x == 0.5
    assert stop.limit(_points((0.6, -0.2)), 0.5, 0.0, 0.0).linear_x < 0.5


def test_works_sideways() -> None:
    limited = ObstacleStop(CONFIG).limit(_points((0.0, 0.31)), 0.0, 0.3, 0.0)
    assert limited.linear_y < 0.3
    assert limited.linear_x == 0.0


@pytest.mark.parametrize("speed", [0.1, 0.3, 1.0])
@pytest.mark.parametrize("yaw_rate", [0.0, 0.3, -0.8])
def test_never_touches_a_wall(speed: float, yaw_rate: float) -> None:
    wall = _points(*((1.2, y) for y in np.arange(-3.0, 3.0, 0.02)))
    assert _drive(wall, speed, yaw_rate) >= 0.28


def test_never_touches_scattered_things() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        points = rng.uniform(-2.0, 2.0, (25, 2))
        points = points[np.hypot(*points.T) > 0.35]
        speed, yaw_rate = rng.uniform(0.1, 1.0), rng.uniform(-1.0, 1.0)
        assert _drive(_points(*points), speed, yaw_rate, seconds=6.0) >= 0.28


def test_scan_points() -> None:
    ranges = np.array([1.0, 0.05, np.inf, np.nan, 9.0, 2.0])
    points = scan_points(ranges, 0.0, math.pi / 2, 0.1, 5.0, mount=(0.1, 0.0, math.pi))
    assert points == pytest.approx([-0.9 + 0j, 0.1 - 2j])


def test_rejects_impossible_settings() -> None:
    with pytest.raises(ValueError, match="robot_radius_m"):
        ObstacleStopConfig(robot_radius_m=0.0)
    with pytest.raises(ValueError, match="margin_m"):
        ObstacleStopConfig(robot_radius_m=0.2, margin_m=-0.1)
