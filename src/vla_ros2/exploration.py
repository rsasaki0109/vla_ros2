"""Choose where a mobile robot should look next for something that it has not found yet.

Needs no map beforehand: it remembers what the laser scanner has seen, and where the robot has
looked around with its camera. The next place is the one that shows the most new floor for the time
that it takes to get there.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UNKNOWN, FREE, OCCUPIED = 0, 1, 2

Place = tuple[float, float]


@dataclass(frozen=True)
class ExplorationConfig:
    clearance_m: float = 0.35  # from the middle of the robot to anything, at a place and on the way
    look_m: float = 4.0  # as far as the camera finds things reliably
    speed: float = 0.25  # m/s on the way
    look_sec: float = 20.0  # to look around at a place
    min_new_m2: float = 6.0  # less is not worth going there
    size_m: float = 40.0  # of the remembered square around the start
    cell_m: float = 0.1

    def __post_init__(self) -> None:
        if min(vars(self).values()) <= 0:
            raise ValueError("every setting of ExplorationConfig must be positive")


class Explorer:
    """All positions are in a frame that does not move with the robot, such as its odometry's."""

    def __init__(self, config: ExplorationConfig | None = None) -> None:
        self.config = config or ExplorationConfig()
        self._cells = round(self.config.size_m / self.config.cell_m)
        self.grid: NDArray[np.uint8] = np.zeros((self._cells, self._cells), dtype=np.uint8)
        self._looked = np.zeros_like(self.grid, dtype=np.bool_)
        self._walls = np.zeros_like(self._looked)  # what the scanner does not see
        self._contacts: list[complex] = []
        self._corner: complex | None = None
        self._avoid: list[Place] = []

    def new_goal(self) -> None:
        """Keeps what is known of the surroundings, but not where the robot has looked."""

        self._looked[:] = False
        self._avoid = []

    def add_scan(
        self,
        scanner: tuple[float, float, float],
        ranges: NDArray[np.floating],
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
    ) -> None:
        """Add a planar scan from ``scanner`` (x, y, yaw)."""

        origin = complex(scanner[0], scanner[1])
        if self._corner is None:
            half = self.config.size_m / 2
            self._corner = origin - complex(half, half)
        values = np.asarray(ranges, dtype=np.float64)
        angles = scanner[2] + angle_min + angle_increment * np.arange(len(values))
        valid = ~np.isnan(values) & (values >= range_min)
        rays = np.exp(1j * angles[valid])
        lengths = np.minimum(values[valid], range_max)
        steps = np.arange(0.0, range_max, self.config.cell_m / 2)
        through = steps[None, :] < lengths[:, None] - self.config.cell_m
        self._set((origin + rays[:, None] * steps)[through], FREE)
        hit = values[valid] <= range_max
        self._set(origin + rays[hit] * lengths[hit], OCCUPIED)

    def looked_around(self, place: Place) -> None:
        x, y = self._index(np.array([complex(*place)]))
        seen = self._visible(int(x[0]), int(y[0]), self._opaque())
        self._looked[seen] = True

    def avoid(self, place: Place) -> None:
        """The robot could not get there."""

        self._avoid.append(place)

    def add_unseen_wall(self, robot: tuple[float, float, float], ahead_m: float = 0.25) -> None:
        """Something that the scanner does not see, such as glass, holds the robot (x, y, yaw).

        At first this is taken for 2 m of wall across its way, and for twice as much each time that
        the robot ends up there again: it was sent around the end of the wall, but the planner,
        which does not know about the wall either, took the shorter way through it. Two places
        further apart show which way the wall goes.
        """

        if self._corner is None:
            return
        forward = complex(math.cos(robot[2]), math.sin(robot[2]))
        here = complex(robot[0], robot[1]) + ahead_m * forward
        half, along = 1.0, 1j * forward
        for other in self._contacts:
            way = other - here
            across = abs((way / forward).imag) > abs((way / forward).real)
            if abs(way) < 1.0 or (abs(way) <= 8.0 and across):
                half *= 2
            if 1.0 <= abs(way) <= 8.0 and across:
                along = way / abs(way)
        half = min(half, self.config.size_m / 2)
        ends = (here - half * along, here + half * along)
        self._contacts.append(here)
        steps = np.linspace(0.0, 1.0, math.ceil(3 * abs(ends[1] - ends[0]) / self.config.cell_m))
        x, y = self._index(ends[0] + (ends[1] - ends[0]) * steps)
        inside = (x >= 0) & (y >= 0) & (x < self._cells) & (y < self._cells)
        self._walls[x[inside], y[inside]] = True

    def next_place(self, robot: Place) -> Place | None:
        """Where to look around next, or None if nothing is worth it."""

        if self._corner is None:
            return None
        config = self.config
        x, y = self._index(np.array([complex(*robot)]))
        if not (0 < x[0] < self._cells - 1 and 0 < y[0] < self._cells - 1):
            return None  # it has left the remembered square
        ways = self._ways(int(x[0]), int(y[0]))
        every = max(1, round(0.5 / config.cell_m))
        opaque = self._opaque()
        best, chosen = 0.0, None
        for i, j in np.argwhere(np.isfinite(ways)):
            if i % every or j % every:
                continue
            place = self._place(int(i), int(j))
            if any(math.dist(place, other) < 2 * config.clearance_m for other in self._avoid):
                continue
            seconds = float(ways[i, j]) / config.speed + config.look_sec
            # Not even a whole circle of new floor would make this one the best.
            if math.pi * config.look_m**2 / seconds <= best:
                continue
            seen = self._visible(int(i), int(j), opaque)
            new = float((~self._looked[seen]).sum()) * config.cell_m**2
            if new >= config.min_new_m2 and new / seconds > best:
                best, chosen = new / seconds, place
        return chosen

    def towards(self, robot: Place, place: Place, distance: float) -> Place | None:
        """A point on the way to ``place``, at most ``distance`` from the robot, or ``place``.

        None if it knows no way.
        """

        if math.dist(robot, place) <= distance:
            return place
        x, y = self._index(np.array([complex(*robot), complex(*place)]))
        if min(*x, *y) <= 0 or max(*x, *y) >= self._cells - 1:
            return None
        # Measured from the far end, so that the way from the robot only ever gets shorter.
        ways = self._ways(int(x[1]), int(y[1]), everywhere=True)
        cell = (int(x[0]), int(y[0]))
        if math.isinf(ways[cell]):
            return None
        while ways[cell] > 0:
            i, j = cell
            following = min(((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)), key=lambda c: ways[c])
            if math.dist(self._place(*following), robot) > distance:
                break
            cell = following
        return self._place(*cell)

    def _index(self, points: NDArray[np.complex128]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        corner = self._corner if self._corner is not None else 0j
        scaled = (points - corner) / self.config.cell_m
        return np.floor(scaled.real).astype(np.int64), np.floor(scaled.imag).astype(np.int64)

    def _place(self, i: int, j: int) -> Place:
        corner = self._corner if self._corner is not None else 0j
        cell = self.config.cell_m
        return corner.real + (i + 0.5) * cell, corner.imag + (j + 0.5) * cell

    def _set(self, points: NDArray[np.complex128], value: int) -> None:
        x, y = self._index(points)
        inside = (x >= 0) & (y >= 0) & (x < self._cells) & (y < self._cells)
        self.grid[x[inside], y[inside]] = value

    def _occupied(self) -> NDArray[np.bool_]:
        occupied: NDArray[np.bool_] = (self.grid == OCCUPIED) | self._walls
        return occupied

    def _opaque(self) -> NDArray[np.bool_]:
        """Walls without the gaps between the beams that hit them."""

        return self._widen(self._occupied(), 1.5)

    @staticmethod
    def _widen(cells: NDArray[np.bool_], by: float) -> NDArray[np.bool_]:
        wide: NDArray[np.bool_] = cells.copy()
        reach = math.floor(by)
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                if 0 < math.hypot(dx, dy) <= by:
                    wide |= np.roll(cells, (dx, dy), axis=(0, 1))
        return wide

    def _visible(
        self, i: int, j: int, opaque: NDArray[np.bool_]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Cells in sight from a cell. What is unknown may be free, so it does not block."""

        steps = np.arange(1, round(self.config.look_m / self.config.cell_m) + 1)
        angles = np.linspace(0.0, 2 * np.pi, 7 * len(steps), endpoint=False)
        x = np.rint(i + np.outer(np.cos(angles), steps)).astype(np.int64)
        y = np.rint(j + np.outer(np.sin(angles), steps)).astype(np.int64)
        inside = (x >= 0) & (y >= 0) & (x < self._cells) & (y < self._cells)
        x, y = x.clip(0, self._cells - 1), y.clip(0, self._cells - 1)
        seen = np.logical_and.accumulate(inside & ~opaque[x, y], axis=1)
        flat = np.unique(x[seen] * self._cells + y[seen])
        return flat // self._cells, flat % self._cells

    def _ways(self, i: int, j: int, *, everywhere: bool = False) -> NDArray[np.float64]:
        """Metres to every cell that the robot can reach through what it knows to be free."""

        reach = self.config.clearance_m / self.config.cell_m
        occupied = self._occupied()
        blocked = self._widen(occupied, reach)
        usable = (self.grid == FREE) & ~blocked
        # The robot may stand closer to something than it would go by itself.
        around = math.ceil(reach) + 1
        box = (
            slice(max(0, i - around), i + around + 1),
            slice(max(0, j - around), j + around + 1),
        )
        usable[box] |= ~occupied[box]
        usable[0, :] = usable[-1, :] = usable[:, 0] = usable[:, -1] = False
        ways = np.full(self.grid.shape, np.inf)
        ways[i, j] = 0.0
        waiting = deque([(i, j)])
        while waiting:
            x, y = waiting.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cell = (x + dx, y + dy)
                if usable[cell] and math.isinf(ways[cell]):
                    ways[cell] = ways[x, y] + self.config.cell_m
                    waiting.append(cell)
        if everywhere:
            return ways
        # Only where it has enough room can it stop to look around.
        ways[blocked | (self.grid != FREE)] = np.inf
        return ways
