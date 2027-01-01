from __future__ import annotations

import math

import numpy as np
import pytest

from vla_ros2.exploration import OCCUPIED, ExplorationConfig, Explorer

# Two rooms of 5 x 5 m with a door of 1 m between them: lines from (x0, y0) to (x1, y1).
WALLS = [
    ((0, 0), (10, 0)),
    ((0, 5), (10, 5)),
    ((0, 0), (0, 5)),
    ((10, 0), (10, 5)),
    ((5, 0), (5, 3)),
    ((5, 4), (5, 5)),
]


def _scan(x: float, y: float) -> np.ndarray:
    """Ranges to the walls, one beam for each degree from -180."""

    angles = np.radians(np.arange(360) - 180.0)
    ranges = np.full(360, np.inf)
    for (x0, y0), (x1, y1) in WALLS:
        along = complex(x1 - x0, y1 - y0)
        to_wall = complex(x0 - x, y0 - y)
        rays = np.exp(1j * angles)
        cross = (rays.conj() * along).imag
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (to_wall.conjugate() * along).imag / cross
            share = (np.conj(to_wall) * rays).imag / cross
        hit = (distance > 0) & (share >= 0) & (share <= 1)
        ranges[hit] = np.minimum(ranges[hit], distance[hit])
    return ranges


def _look(explorer: Explorer, x: float, y: float) -> None:
    explorer.add_scan((x, y, 0.0), _scan(x, y), -math.pi, math.pi / 180, 0.1, 8.0)
    explorer.looked_around((x, y))


def test_goes_to_the_other_room_and_then_nowhere() -> None:
    explorer = Explorer()
    assert explorer.next_place((1.0, 2.0)) is None  # it knows nothing yet
    _look(explorer, 2.0, 2.0)
    place = explorer.next_place((2.0, 2.0))
    assert place is not None
    assert place[0] > 4.0  # where it can see into the other room
    for _ in range(5):
        _look(explorer, *place)
        following = explorer.next_place(place)
        if following is None:
            break
        place = following
    else:
        pytest.fail("it never has enough")
    assert place[0] > 5.0
    # Another goal may be where the first one was not.
    explorer.new_goal()
    assert explorer.next_place(place) is not None


def test_keeps_clear_of_the_walls_and_of_where_it_could_not_go() -> None:
    explorer = Explorer()
    _look(explorer, 2.0, 2.0)
    places = []
    while (place := explorer.next_place((2.0, 2.0))) is not None and len(places) < 50:
        places.append(place)
        explorer.avoid(place)
    assert 1 < len(places) < 50
    corner = explorer._corner
    assert corner is not None
    walls = (np.argwhere(explorer.grid == OCCUPIED) + 0.5) * 0.1 + (corner.real, corner.imag)
    for place in places:
        assert np.hypot(*(walls - place).T).min() >= 0.3
    assert min(math.dist(a, b) for a in places for b in places if a != b) >= 0.7


def test_points_on_a_long_way_lead_through_the_door() -> None:
    explorer = Explorer()
    for x, y in ((1.0, 1.0), (5.0, 3.5), (8.0, 2.0)):
        _look(explorer, x, y)
    robot, place = (1.0, 1.0), (9.0, 1.0)
    assert explorer.towards(robot, (2.0, 1.0), 2.0) == (2.0, 1.0)
    points = [robot]
    while points[-1] != place:
        following = explorer.towards(points[-1], place, 2.0)
        assert following is not None and len(points) < 12
        assert 0 < math.dist(points[-1], following) <= 2.0
        points.append(following)
    assert min(math.dist(p, (5.0, 3.5)) for p in points) < 1.5
    assert explorer.towards(robot, (12.0, 1.0), 2.0) is None  # behind the wall


def test_a_closed_door_keeps_it_in_the_room() -> None:
    explorer = Explorer()
    WALLS.append(((5, 3), (5, 4)))
    try:
        _look(explorer, 2.0, 2.0)
    finally:
        WALLS.pop()
    assert explorer.next_place((2.0, 2.0)) is None


def test_ignores_invalid_ranges_and_what_is_outside_its_square() -> None:
    explorer = Explorer(ExplorationConfig(size_m=4.0))
    ranges = _scan(2.0, 2.0)
    ranges[:180] = np.nan
    explorer.add_scan((2.0, 2.0, 0.0), ranges, -math.pi, math.pi / 180, 0.1, 8.0)
    assert explorer.grid.any()
    explorer.looked_around((9.0, 2.0))
    assert explorer.next_place((9.0, 2.0)) is None
    with pytest.raises(ValueError, match="positive"):
        ExplorationConfig(speed=0.0)


def test_remembers_a_glass_wall() -> None:
    """The scanner sees through the wall between the rooms, which is glass here."""

    glass = Explorer()
    door, walls = WALLS[4:], WALLS[:4]
    WALLS[:] = walls
    try:
        for _ in range(2):  # a later scan does not clear it again
            _look(glass, 2.0, 2.5)
            glass.new_goal()
            glass.looked_around((2.0, 2.5))
            place = glass.next_place((4.5, 1.5))
            glass.add_unseen_wall((4.7, 1.5, 0.0))
            glass.add_unseen_wall((4.7, 3.5, 0.0))
    finally:
        WALLS[:] = walls + door
    assert place is None or place[0] < 5.0
    assert glass.towards((4.0, 2.5), (8.0, 2.5), 2.0) is None


def test_an_unseen_wall_grows_when_it_holds_the_robot_again() -> None:
    explorer = Explorer()
    _look(explorer, 2.0, 2.5)
    lengths = []
    for y in (2.5, 2.6, 4.0):
        explorer.add_unseen_wall((3.0, y, 0.0))
        lengths.append(float(np.ptp(np.argwhere(explorer._walls)[:, 1])) * 0.1)
    assert lengths == pytest.approx([2.0, 4.0, 8.0], abs=0.15)
    assert np.ptp(np.argwhere(explorer._walls)[:, 0]) <= 1  # all in one line


def test_one_unseen_thing_does_not_close_the_room() -> None:
    explorer = Explorer()
    _look(explorer, 2.0, 2.5)
    explorer.add_unseen_wall((3.0, 2.5, 0.0))
    assert explorer.towards((2.0, 2.5), (4.5, 2.5), 1.0) is not None
