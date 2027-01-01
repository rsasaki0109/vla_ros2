from __future__ import annotations

import pytest

from vla_ros2.detour import Pose
from vla_ros2.goal_search import Glimpses, GoalSearch, GoalSearchConfig


def _check(search: GoalSearch, now: float, what: str) -> None:
    search.on_check(
        now,
        seen=what in {"far", "near"},
        near=what == "near",
        arrived=what == "arrived",
        maybe=what in {"far", "maybe"},
    )


def _run(search: GoalSearch, checks: str) -> list[str]:
    states = []
    for now, what in enumerate(checks.split()):
        _check(search, float(now), what)
        states.append(search.state)
    return states


def test_drives_at_once_when_the_goal_is_in_view() -> None:
    search = GoalSearch()
    assert _run(search, "far far") == ["looking", "driving"]
    assert not search.turn(1.0)


def test_looks_first_then_turns_until_the_goal_is_seen_twice() -> None:
    search = GoalSearch()
    states = _run(search, "none none none far none none far far near arrived")
    assert states == [
        "looking",
        "turning",
        "turning",
        "looking",  # stands still to look again
        "looking",
        "turning",
        "looking",
        "driving",
        "driving",
        "arrived",
    ]


def test_something_near_is_not_the_new_goal() -> None:
    assert _run(GoalSearch(), "near near near") == ["looking", "turning", "turning"]


def test_searches_again_after_losing_the_goal() -> None:
    search = GoalSearch(GoalSearchConfig(lost_sec=3.0))
    _run(search, "far far")
    for now in (2.0, 3.0, 4.0):
        _check(search, now, "none")
        assert search.state == "driving"
    _check(search, 4.5, "none")
    assert search.state == "looking"
    _check(search, 5.0, "none")
    _check(search, 5.5, "none")
    assert search.turn(5.5)


def test_a_doubtful_sight_counts_only_after_a_full_turn() -> None:
    search = GoalSearch(GoalSearchConfig(full_turn_sec=3.0, lost_sec=2.0))
    assert _run(search, "none none maybe maybe maybe") == [
        "looking",
        "turning",
        "turning",
        "turning",
        "driving",  # after three seconds of turning
    ]
    for now in (6.0, 8.0, 10.0):  # and it is enough to keep driving
        _check(search, now, "maybe")
    assert search.state == "driving"
    search.reset()
    assert _run(search, "none none maybe") == ["looking", "turning", "turning"]


def test_a_doubtful_sight_confirms_a_good_one() -> None:
    assert _run(GoalSearch(), "maybe far maybe") == ["looking", "looking", "driving"]


def test_does_not_turn_without_fresh_checks() -> None:
    search = GoalSearch(GoalSearchConfig(stale_check_sec=2.0))
    assert not search.turn(0.0)
    _run(search, "none none")
    assert search.turn(2.0)
    assert not search.turn(3.5)


def test_stays_arrived_until_the_next_goal() -> None:
    search = GoalSearch()
    _run(search, "arrived none none none")
    assert search.state == "arrived"
    search.reset()
    assert search.state == "looking"


def test_rejects_impossible_settings() -> None:
    with pytest.raises(ValueError, match="look_first"):
        GoalSearchConfig(look_first=0)
    with pytest.raises(ValueError, match="full_turn_sec"):
        GoalSearchConfig(full_turn_sec=0.0)
    with pytest.raises(ValueError, match="lost_sec"):
        GoalSearchConfig(lost_sec=0.0)


def test_looks_elsewhere_after_a_full_turn() -> None:
    search = GoalSearch(GoalSearchConfig(full_turn_sec=3.0, lost_sec=2.0, explore=True))
    states = _run(search, "none none none none none maybe")
    assert states == ["looking", "turning", "turning", "turning", "exploring", "exploring"]
    assert not search.turn(5.0)
    # On the way: what resembles the goal is not enough, but it confirms a clear sight.
    for now, sure, state in ((6.0, False, "exploring"), (7.0, True, "exploring")):
        search.on_check(now, seen=True, near=False, arrived=False, sure=sure)
        assert search.state == state
    search.on_check(8.0, seen=True, near=False, arrived=False, sure=False)
    assert search.state == "driving"
    for now in (11.0, 14.0):  # and to keep driving
        search.on_check(now, seen=True, near=False, arrived=False, sure=False)
        assert search.state == "driving"


def test_looks_around_again_at_the_next_place_until_there_is_none() -> None:
    search = GoalSearch(GoalSearchConfig(full_turn_sec=3.0, explore=True))
    _run(search, "none none none none none")
    search.look_again()
    assert search.state == "looking"
    for now in (6.0, 7.0):
        search.on_check(now, seen=True, near=False, arrived=False, sure=False)
    assert search.state == "turning"
    search.stay()
    assert _run(search, "none none none none none maybe")[-2:] == ["turning", "driving"]
    search.reset()  # a new goal: everything from the start
    assert _run(search, "none none none none none")[-1] == "exploring"


def test_follows_a_doubtful_sight_once_before_it_looks_elsewhere() -> None:
    search = GoalSearch(GoalSearchConfig(full_turn_sec=3.0, lost_sec=1.0, explore=True))
    states = _run(search, "none none maybe none none none maybe")
    assert states[-3:] == ["turning", "turning", "driving"]
    for now in (8.0, 9.0):  # it was something else
        search.on_check(now, seen=False, near=False, arrived=False)
    assert search.state == "looking"
    assert _run(search, "none none maybe none none")[-1] == "exploring"

    search.reset()  # not seen again in the second turn
    assert _run(search, "none none maybe none none none none none")[-1] == "exploring"


def test_trusts_a_low_score_where_it_saw_the_goal_before() -> None:
    search = GoalSearch(GoalSearchConfig(full_turn_sec=3.0, explore=True))
    assert _run(search, "none none none none none")[-1] == "exploring"
    search.look_again(known=True)
    for now in (6.0, 7.0):
        search.on_check(now, seen=True, near=False, arrived=False, sure=False)
    assert search.state == "driving"


def test_several_sights_of_one_place_are_worth_a_look() -> None:
    # A wheelchair 7 m away in the simulated hospital, and something else seen twice.
    sights = [(0.23, (-5.1, 2.0)), (0.22, (-4.9, 2.1)), (0.30, (-5.0, 2.0)), (0.26, (-5.3, 1.3))]
    other = [(0.31, (3.0, 4.0)), (0.35, (3.2, 4.1))]
    glimpses = Glimpses()
    for i, (score, position) in enumerate([*sights[:2], *other, *sights[2:]]):
        glimpses.add(score, Pose(float(i), 0.0, 8.0, 0.0), position)
    assert glimpses.take() == (0.30, Pose(4.0, 0.0, 8.0, 0.0), (-5.0, 2.0))
    assert glimpses.take() is None  # once, and not what it saw only twice
