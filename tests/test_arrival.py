from __future__ import annotations

import math
import sys

import pytest

from vla_ros2.arrival import ArrivalConfig, ArrivalJudge, FloorCamera, OwlVitDetector
from vla_ros2.core.errors import MissingDependencyError
from vla_ros2.detour import Pose


def _box(center_x: float, bottom: float) -> tuple[float, float, float, float]:
    return (center_x - 0.1, 0.2, center_x + 0.1, bottom)


def test_distance_from_where_the_box_meets_the_floor() -> None:
    # 90 degrees wide and square: the lower image edge looks 45 degrees down.
    camera = FloorCamera(height_m=0.4, horizontal_fov_rad=math.pi / 2)
    assert camera.distance(_box(0.5, 1.0), 256, 256) == pytest.approx(0.4)
    assert camera.distance(_box(0.5, 0.75), 256, 256) == pytest.approx(0.8)
    # 45 degrees to the side it is sqrt(2) as far.
    assert camera.distance(_box(1.0, 0.75), 256, 256) == pytest.approx(0.8 * math.sqrt(2))
    # At the horizon, or hanging above it, there is no contact with the floor.
    assert camera.distance(_box(0.5, 0.5), 256, 256) == math.inf
    assert camera.distance(_box(0.5, 0.3), 256, 256) == math.inf


def test_distance_uses_the_horizontal_field_of_view_for_wide_images() -> None:
    camera = FloorCamera(height_m=0.4, horizontal_fov_rad=math.pi / 2)
    # focal length 320 px, 120 px below the horizon
    assert camera.distance(_box(0.5, 0.75), 640, 480) == pytest.approx(0.4 * 320 / 120)


def test_camera_must_be_configured() -> None:
    with pytest.raises(ValueError, match="height_m"):
        FloorCamera(0.0, 1.9)
    with pytest.raises(ValueError, match="horizontal_fov_rad"):
        FloorCamera(0.4, 0.0)


def test_arrives_after_consecutive_near_checks() -> None:
    judge = ArrivalJudge(ArrivalConfig(near_m=1.2, required_consecutive=2))
    assert not judge.update(0.3, 3.0)
    assert judge.phase == "searching"
    assert not judge.update(0.3, 2.8)
    assert judge.phase == "approaching"
    assert judge.update(0.3, 1.0)
    assert not judge.update(0.3, 1.4)  # one near check alone was a mistake
    assert judge.update(0.3, 1.1) and not judge.arrived
    assert judge.update(0.3, 1.0) and judge.arrived
    judge.update(0.0, math.inf)
    assert judge.arrived  # stays until the next instruction
    judge.reset()
    assert judge.phase == "searching"


def test_near_from_the_start_is_not_an_arrival() -> None:
    judge = ArrivalJudge()
    for _ in range(5):
        judge.update(0.3, 1.0)
    # One check that sees it further away can be a mistake.
    judge.update(0.5, 4.0)
    judge.update(0.5, 1.0)
    judge.update(0.5, 0.9)
    assert not judge.arrived
    for distance in (4.0, 3.8, 1.0, 0.9):
        judge.update(0.5, distance)
    assert judge.arrived


@pytest.mark.parametrize(("score", "distance"), [(0.1, 1.0), (0.5, 0.3), (0.5, math.inf)])
def test_unsure_cut_off_or_floating_boxes_are_not_near(score: float, distance: float) -> None:
    judge = ArrivalJudge()
    judge.update(0.5, 3.0)
    judge.update(0.5, 2.8)
    for _ in range(3):
        assert not judge.update(score, distance)
    assert not judge.arrived


def test_names_its_extra_when_dependencies_are_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(MissingDependencyError, match=r"vla_ros2\[omnivla\]"):
        OwlVitDetector()


def test_a_low_score_is_only_a_maybe() -> None:
    judge = ArrivalJudge()
    for score, distance, expected in (
        (0.3, 3.0, (True, True)),
        (0.12, 3.0, (False, True)),
        (0.05, 3.0, (False, False)),
        (0.12, 1.0, (False, False)),
        (0.12, math.inf, (False, False)),
    ):
        judge.update(score, distance)
        assert (judge.seen, judge.maybe) == expected
    for distance in (3.0, 2.9, 1.0, 0.9):
        assert not judge.update(0.12, distance)
    assert not judge.arrived


def _arrives(*checks: tuple[float, float]) -> bool:
    judge = ArrivalJudge()
    for score, distance in checks:
        judge.update(score, distance)
    return judge.arrived


def test_follows_an_object_with_low_scores_until_it_is_near() -> None:
    way = [(0.12, 3.1), (0.11, 2.2), (0.14, 1.7)]
    assert _arrives(*way, (0.2, 1.3), (0.2, 1.1))
    assert not _arrives(*way, (0.12, 1.3), (0.12, 1.1))  # near, but too doubtful
    # From one object to another: not an approach.
    assert not _arrives((0.12, 4.5), (0.11, 4.5), (0.2, 1.0), (0.2, 1.0))
    assert not _arrives((0.12, 4.5), (0.12, 1.7), (0.2, 1.0), (0.2, 1.0))
    # One check that misses it does not matter, two do.
    lost = (0.01, math.inf)
    assert _arrives(*way, lost, (0.2, 1.3), (0.2, 1.1))
    assert not _arrives(*way, lost, lost, (0.2, 1.3), (0.2, 1.1))


def test_what_it_followed_from_afar_may_score_less_from_close_by() -> None:
    # Scores of a refrigerator in the simulated house; the robot drove past it.
    way = [
        (0.22, 5.8),
        (0.15, 5.1),
        (0.24, 4.6),
        (0.20, 3.6),
        (0.27, 3.4),
        (0.17, 2.6),
        (0.15, 1.7),
    ]
    near = [(0.18, 1.2), (0.14, 0.8)]
    assert _arrives(*way, *near)
    assert _arrives(*way[:4], (0.02, 9.0), *way[4:], *near)  # one miss does not matter
    assert not _arrives(*way, (0.18, 1.2), (0.09, 0.8))  # too doubtful
    assert not _arrives(*way[-2:], *near)  # not for long
    assert not _arrives(*[(0.2, 2.2)] * 6, *near)  # not from afar
    assert not _arrives(*way[:5], *near)  # a jump: something else
    judge = ArrivalJudge()
    for score, distance in [*way, *near]:  # only passing by
        judge.update(score, distance, sure_score=0.45)
    assert not judge.arrived


def test_passing_something_similar_is_not_an_arrival() -> None:
    # Scores from the simulated house: a white sofa, and the bed.
    sofa = [(0.17, 2.7), (0.31, 2.1), (0.21, 2.0), (0.31, 1.7), (0.41, 1.4), (0.46, 1.2)]
    bed = [(0.40, 2.6), (0.47, 2.1), (0.47, 1.8), (0.33, 1.4), (0.33, 1.2)]
    for way, arrives in ((sofa, False), (bed, True)):
        judge = ArrivalJudge()
        for score, distance in way:
            judge.update(score, distance, sure_score=0.45)
        assert judge.arrived == arrives
    # Two clear sights count also after it came near.
    judge = ArrivalJudge()
    for score, distance in [
        (0.38, 2.0),
        (0.43, 1.7),
        (0.43, 1.4),
        (0.40, 1.3),
        (0.62, 1.2),
        (0.59, 0.9),
    ]:
        judge.update(score, distance, sure_score=0.45)
    assert judge.arrived
    # Standing beside the sofa afterwards does not count either, but a new approach does.
    judge = ArrivalJudge()
    for score, distance in sofa:
        judge.update(score, distance, sure_score=0.45)
    for _ in range(5):
        judge.update(0.36, 1.2)
    assert not judge.arrived
    for score, distance in sofa:
        judge.update(score, distance)
    assert judge.arrived


def test_the_second_clear_sight_may_come_after_the_robot_has_stopped() -> None:
    # The scores of a wheelchair. Nav2 was there after the third, so the search was over.
    way = [(0.2, 3.35), (0.17, 2.93), (0.16, 1.46), (0.5, 1.07)]
    for after, arrives in (((0.5, 0.93), True), ((0.36, 0.93), False)):
        judge = ArrivalJudge()
        for score, distance in way:
            judge.update(score, distance, sure_score=0.45)
        assert not judge.arrived
        judge.update(*after)
        assert judge.arrived is arrives
    # Once it has turned away, a clear sight from close by is not enough.
    judge = ArrivalJudge()
    for score, distance in way:
        judge.update(score, distance, sure_score=0.45)
    for score, distance in [(0.03, 1.3), (0.02, 1.1), (0.5, 0.93), (0.5, 0.93)]:
        judge.update(score, distance)
    assert not judge.arrived


def _look_around(
    judge: ArrivalJudge,
    things: dict[float, tuple[float, float]],
    *,
    at: tuple[float, float] = (0.0, 0.0),
    turn: float = 2 * math.pi,
) -> bool:
    """Turn on the spot by steps of 0.25 rad, with ``things`` as direction: (score, distance)."""

    for step in range(int(turn / 0.25) + 2):
        yaw = step * 0.25
        score, distance, bearing = 0.01, math.inf, 0.0
        for direction, thing in things.items():
            offset = math.remainder(direction - yaw, 2 * math.pi)
            if abs(offset) < 0.5:
                (score, distance), bearing = thing, offset
        judge.update(score, distance, bearing=bearing, pose=Pose(0.0, *at, yaw))
        if judge.arrived:
            return True
    return False


def test_at_the_goal_from_the_start_after_a_look_around() -> None:
    near = (0.35, 1.2)
    assert _look_around(ArrivalJudge(), {1.0: near})
    assert not _look_around(ArrivalJudge(), {1.0: near}, turn=5.0)
    assert not _look_around(ArrivalJudge(), {1.0: (0.25, 1.2)})  # too doubtful
    # Perhaps the goal is further away, and what is near is something else.
    assert not _look_around(ArrivalJudge(), {1.0: near, 4.0: (0.14, 5.0)}, turn=15.0)
    assert _look_around(ArrivalJudge(), {1.0: near, 4.0: (0.08, 5.0)})
    # A white cabinet in the simulated house, which passed for a refrigerator.
    assert not _look_around(ArrivalJudge(), {1.0: (0.30, 0.9), 4.0: (0.097, 4.9)})
    # Without odometry it cannot tell.
    judge = ArrivalJudge()
    for _ in range(50):
        judge.update(*near)
    assert not judge.arrived


def test_at_the_goal_when_it_is_just_at_the_limit() -> None:
    judge = ArrivalJudge(ArrivalConfig(near_m=1.5))
    for step, (score, distance) in enumerate([(0.27, 1.49), (0.33, 1.56), (0.26, 1.4)]):
        judge.update(score, distance, bearing=-0.2 * step, pose=Pose(0.0, 0.0, 0.0, 0.2 * step))
    assert not judge.arrived
    assert _look_around(judge, {})


def test_the_previous_goal_is_not_the_new_one() -> None:
    judge = ArrivalJudge()
    judge.reset("refrigerator")
    assert _look_around(judge, {1.0: (0.3, 1.2)})
    judge.reset("wooden door")
    assert not _look_around(judge, {1.0: (0.3, 1.2)})
    # Something else beside it can be, and the same goal again too.
    judge.reset("blue chair")
    assert _look_around(judge, {1.0: (0.3, 1.2), 2.5: (0.4, 1.0)})
    judge.reset("refrigerator")
    assert _look_around(judge, {1.0: (0.3, 1.2)})


def test_driving_away_starts_the_look_around_again() -> None:
    judge = ArrivalJudge()
    assert not _look_around(judge, {1.0: (0.3, 1.2)}, turn=4.0)
    assert not _look_around(judge, {}, at=(2.0, 0.0), turn=4.0)
    assert not _look_around(judge, {}, at=(2.0, 0.0))


def test_a_closer_look_needs_two_sure_sights() -> None:
    # Scores of a sofa, which was asked to be a bed, and of a bed.
    for scores, arrives in (((0.57, 0.25), False), ((0.47, 0.24), False), ((0.57, 0.48), True)):
        judge = ArrivalJudge()
        for i in range(40):
            score, distance = (scores[i - 10], 0.95) if i in (10, 11) else (0.05, math.inf)
            pose = Pose(float(i), 0.0, 0.0, 0.25 * i)
            judge.update(score, distance, pose=pose, sure_score=0.45, bearing=-0.25 * (i - 10))
        assert judge.arrived is arrives
