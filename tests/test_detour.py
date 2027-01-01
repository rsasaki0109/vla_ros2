from __future__ import annotations

import math

import pytest

from vla_ros2.arrival import FloorCamera
from vla_ros2.detour import HeldJudge, Pose, PoseHistory, StuckJudge, object_position, stand_off


def test_finds_the_pose_from_the_time_of_the_image() -> None:
    history = PoseHistory(keep_sec=5.0, max_gap_sec=0.3)
    assert history.last is None
    assert history.at(0.0) is None
    for i in range(100):
        history.add(Pose(i * 0.1, i * 0.01, 0.0, 0.0))
    found = history.at(8.04)
    assert found is not None
    assert found.stamp == pytest.approx(8.0)
    assert history.at(1.0) is None  # forgotten
    assert history.at(20.0) is None
    history.add(Pose(0.0, 9.0, 0.0, 0.0))  # a simulation that started again
    assert history.last == history.at(0.1) == Pose(0.0, 9.0, 0.0, 0.0)


def test_position_from_distance_and_bearing() -> None:
    camera = FloorCamera(0.4, math.pi / 2)
    assert camera.bearing((0.4, 0.0, 0.6, 1.0)) == pytest.approx(0.0)
    assert camera.bearing((0.0, 0.0, 0.0, 1.0)) == pytest.approx(math.pi / 4)
    robot = Pose(0.0, 1.0, 2.0, math.pi / 2)
    assert object_position(robot, 2.0, 0.0) == pytest.approx((1.0, 4.0))
    assert object_position(robot, 2.0, math.pi / 2) == pytest.approx((-1.0, 2.0))


def test_stands_off_in_front_of_the_object() -> None:
    robot = Pose(0.0, 0.0, 0.0, 0.3)
    assert stand_off(robot, (4.0, 0.0), 1.0) == pytest.approx((3.0, 0.0, 0.0))
    assert stand_off(robot, (0.0, 0.5), 1.0) == pytest.approx((0.0, 0.0, math.pi / 2))


def test_stuck_when_it_stays_where_it_was_blocked() -> None:
    judge = StuckJudge(stuck_sec=3.0, moved_m=0.2)
    here = Pose(0.0, 0.0, 0.0, 0.0)
    assert not judge.update(0.0, False, here)
    assert not judge.update(5.0, False, here)  # it stands there for another reason
    assert not judge.update(6.0, True, here)
    assert not judge.update(8.0, False, here)  # turns on the spot
    assert judge.update(9.0, False, here)
    # It got on in between.
    away = Pose(0.0, 0.5, 0.0, 0.0)
    assert not judge.update(9.5, False, away)
    assert not judge.update(10.0, True, away)
    assert judge.update(13.0, True, away)
    judge.reset()
    assert not judge.update(13.1, True, away)
    with pytest.raises(ValueError, match="stuck_sec"):
        StuckJudge(stuck_sec=0.0)


def test_held_when_it_drives_without_getting_anywhere() -> None:
    def held(way: list[tuple[float, float]]) -> bool:  # speed, x; two per second
        judge = HeldJudge(expected_m=0.6, moved_m=0.1)
        return any(judge.update(i / 2, v, Pose(i / 2, x, 0.0, 0.0)) for i, (v, x) in enumerate(way))

    assert held([(0.3, 1.0)] * 6)
    assert not held([(0.3, 1.0)] * 4)
    assert not held([(0.3, 0.15 * i) for i in range(20)])
    assert not held([(0.0, 1.0)] * 20)  # it turns on the spot
    assert not held(([(0.3, 1.0)] * 3 + [(0.0, 1.0)]) * 5)
    with pytest.raises(ValueError):
        HeldJudge(expected_m=0.1, moved_m=0.1)
