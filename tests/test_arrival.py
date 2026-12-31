from __future__ import annotations

import math
import sys

import pytest

from vla_ros2.arrival import ArrivalConfig, ArrivalJudge, FloorCamera, OwlVitDetector
from vla_ros2.core.errors import MissingDependencyError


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
