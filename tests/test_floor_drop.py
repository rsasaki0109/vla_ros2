from __future__ import annotations

import math

import numpy as np
import pytest

from vla_ros2.detour import Pose
from vla_ros2.floor_drop import FloorDrops, FloorScanner
from vla_ros2.obstacle_stop import ObstacleStop, ObstacleStopConfig

SCANNER = FloorScanner(x=0.1, y=0.0, height_m=0.4, yaw=0.0, tilt=0.46)
ANGLES = np.radians(np.arange(-60, 61))
Hole = tuple[float, float, float, float]  # x and y from, x and y to


def _scan(pose: Pose, hole: Hole | None, depth: float = math.inf) -> np.ndarray:
    """What the scanner measures on a flat floor with a hole."""

    down = np.cos(ANGLES) * math.sin(SCANNER.tilt)
    ranges = SCANNER.height_m / down
    local = ranges * (np.cos(ANGLES) * math.cos(SCANNER.tilt) + 1j * np.sin(ANGLES)) + SCANNER.x
    hits = local * np.exp(1j * pose.yaw) + complex(pose.x, pose.y)
    if hole is not None:
        inside = (hits.real > hole[0]) & (hits.real < hole[2])
        inside &= (hits.imag > hole[1]) & (hits.imag < hole[3])
        ranges[inside] = (SCANNER.height_m + depth) / down[inside]
    return ranges


def _update(drops: FloorDrops, pose: Pose, ranges: np.ndarray) -> None:
    drops.update(pose, ranges, float(ANGLES[0]), math.radians(1), 0.05, 5.0)


def _drive(hole: Hole | None, speed: float, yaw_rate: float, depth: float = math.inf) -> Pose:
    """Drive for 10 s with 10 scans a second; fails when its edge is over a deep hole."""

    stop = ObstacleStop(ObstacleStopConfig(robot_radius_m=0.18))
    drops = FloorDrops(SCANNER)
    x = y = yaw = 0.0
    for step in range(200):
        pose = Pose(step * 0.05, x, y, yaw)
        if step % 2 == 0:
            _update(drops, pose, _scan(pose, hole, depth))
        limited = stop.limit(drops.points(pose), speed, 0.0, yaw_rate)
        x += limited.linear_x * math.cos(yaw) * 0.05
        y += limited.linear_x * math.sin(yaw) * 0.05
        yaw += yaw_rate * 0.05
        if hole is not None and depth > 0.05:
            aside = max(hole[0] - x, x - hole[2], 0.0), max(hole[1] - y, y - hole[3], 0.0)
            assert math.hypot(*aside) > 0.18
    return Pose(10.0, x, y, yaw)


@pytest.mark.parametrize("speed", [0.1, 0.3, 0.5])
@pytest.mark.parametrize("yaw_rate", [0.0, 0.2, -0.5])
def test_stops_before_the_floor_ends(speed: float, yaw_rate: float) -> None:
    _drive((1.5, -9.0, 9.0, 9.0), speed, yaw_rate)
    _drive((1.5, -0.4, 1.9, 0.4), speed, yaw_rate)
    _drive((1.5, -9.0, 9.0, 9.0), speed, yaw_rate, depth=0.15)


def test_comes_near_and_not_further() -> None:
    assert 1.1 < _drive((1.5, -9.0, 9.0, 9.0), 0.3, 0.0).x < 1.3


def test_drives_on_where_the_floor_is_whole() -> None:
    assert _drive(None, 0.3, 0.0).x == pytest.approx(3.0)
    # So small a step does not matter to it.
    assert _drive((1.5, -9.0, 9.0, 9.0), 0.3, 0.0, depth=0.03).x == pytest.approx(3.0)


def test_remembers_a_drop_until_it_sees_floor_there() -> None:
    drops = FloorDrops(SCANNER)
    start = Pose(0.0, 0.0, 0.0, 0.0)
    hole = (0.5, -0.2, 1.2, 0.2)
    _update(drops, start, _scan(start, hole))
    seen = drops.points(start)
    assert len(seen) >= 3
    assert seen.real == pytest.approx(0.1 + 0.4 / math.tan(0.46))
    assert np.abs(seen.imag).max() < 0.2
    # Turned to the left, it has the drop on its right.
    assert drops.points(Pose(0.0, 0.0, 0.0, math.pi / 2)).imag == pytest.approx(-seen.real)
    _update(drops, start, _scan(start, None))
    assert len(drops.points(start)) == 0


def test_ignores_single_lost_beams_and_things_on_the_floor() -> None:
    drops = FloorDrops(SCANNER)
    start = Pose(0.0, 0.0, 0.0, 0.0)
    ranges = _scan(start, None)
    ranges[[20, 40, 41, 80]] = [math.inf, math.nan, math.inf, math.nan]
    ranges[60:70] = 0.5  # something stands there
    ranges[90:95] = 0.01  # nearer than the scanner can measure
    _update(drops, start, ranges)
    assert len(drops.points(start)) == 0
    ranges[42] = math.inf
    _update(drops, start, ranges)
    assert len(drops.points(start)) >= 1


def test_rejects_impossible_settings() -> None:
    with pytest.raises(ValueError, match="tilt"):
        FloorScanner(0.0, 0.0, 0.4, 0.0, 0.0)
    with pytest.raises(ValueError, match="height_m"):
        FloorScanner(0.0, 0.0, 0.0, 0.0, 0.5)
    with pytest.raises(ValueError, match="max_drop_m"):
        FloorDrops(SCANNER, max_drop_m=0.0)


def test_cloud_tells_the_floor_from_the_drops() -> None:
    drops = FloorDrops(SCANNER)
    assert drops.cloud().shape == (0, 3)
    hole = (1.5, -0.4, 1.9, 0.4)
    _update(drops, Pose(0.0, 0.8, 0.0, 0.0), _scan(Pose(0.0, 0.8, 0.0, 0.0), hole))
    cloud = drops.cloud()
    missing = cloud[cloud[:, 2] < -0.01]
    assert len(missing) > 3 and np.allclose(missing[:, 2], -0.05)
    assert np.all((missing[:, 0] > 1.5) & (np.abs(missing[:, 1]) < 0.4))
    floor = cloud[cloud[:, 2] == 0]
    assert len(floor) + len(missing) <= len(ANGLES) and np.all(np.abs(floor[:, 1]) > 0.35)
    # Past the hole: the floor is that of the latest scan, and the drops remain.
    _update(drops, Pose(1.0, 1.6, 0.0, 0.0), _scan(Pose(1.0, 1.6, 0.0, 0.0), hole))
    later = drops.cloud()
    assert np.count_nonzero(later[:, 2] < -0.01) == len(missing)
    assert np.count_nonzero(later[:, 2] == 0) == len(ANGLES)
