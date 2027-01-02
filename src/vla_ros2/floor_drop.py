"""Find where the floor ends, such as a step down, with a laser scanner that is tilted towards it.

Such a scanner sees the floor only along one line ahead. A hole that the robot comes near is then on
this side of the line and out of sight, so its place is remembered, in the frame of the odometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vla_ros2.detour import Pose
from vla_ros2.obstacle_stop import Points

_CELL_M = 0.05


@dataclass(frozen=True)
class FloorScanner:
    """Where it is on the robot, above a flat floor: metres, and radians."""

    x: float
    y: float
    height_m: float
    yaw: float
    tilt: float  # downwards

    def __post_init__(self) -> None:
        if self.height_m <= 0 or not 0 < self.tilt < math.pi / 2:
            raise ValueError("height_m must be positive and tilt between 0 and pi/2")


class FloorDrops:
    """Where the floor is missing, or lower by more than ``max_drop_m``.

    It takes ``min_beams`` side by side: a single one is sometimes lost.
    """

    def __init__(
        self,
        scanner: FloorScanner,
        max_drop_m: float = 0.05,
        min_beams: int = 3,
        keep_m: float = 3.0,
    ) -> None:
        if max_drop_m <= 0 or min_beams < 1 or keep_m <= 0:
            raise ValueError("max_drop_m, min_beams and keep_m must be positive")
        self.scanner = scanner
        self.max_drop_m = max_drop_m
        self.min_beams = min_beams
        self.keep_m = keep_m
        self._cells: dict[tuple[int, int], complex] = {}
        self._floor: Points = np.zeros(0, dtype=np.complex128)  # that the latest scan has seen

    def update(
        self,
        pose: Pose,
        ranges: NDArray[np.floating],
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
    ) -> None:
        """Add a scan; ``pose`` is where the robot was then."""

        scanner = self.scanner
        values = np.asarray(ranges, dtype=np.float64)
        angles = angle_min + angle_increment * np.arange(len(values))
        # How far each beam comes down for each metre of its length.
        down = np.cos(angles) * math.sin(scanner.tilt)
        # Only beams that would surely reach a floor that is max_drop_m lower say anything.
        lowest = scanner.height_m + self.max_drop_m
        useful = down * range_max > lowest
        values, angles, down = values[useful], angles[useful], down[useful]
        # What is nearer than range_min hides the floor. Lost beams (NaN, infinite) found none.
        found = np.isfinite(values) & (values <= range_max)
        missing = ~found | (values * down > lowest)
        missing &= ~(values < range_min)
        floor = found & (np.abs(values * down - scanner.height_m) <= self.max_drop_m)

        # Where the floor should be.
        length = scanner.height_m / down
        along = length * np.cos(angles) * math.cos(scanner.tilt)
        local = along + 1j * length * np.sin(angles)
        mount = complex(scanner.x, scanner.y)
        on_robot = local * np.exp(1j * scanner.yaw) + mount
        points = on_robot * np.exp(1j * pose.yaw) + complex(pose.x, pose.y)
        self._floor = points[floor]
        for point in self._floor:
            self._cells.pop(self._cell(point), None)
        for point in points[self._side_by_side(missing)]:
            self._cells[self._cell(point)] = complex(point)
        here = complex(pose.x, pose.y)
        self._cells = {c: p for c, p in self._cells.items() if abs(p - here) <= self.keep_m}

    def points(self, pose: Pose) -> Points:
        """The drops that it remembers, as seen from the robot at ``pose``."""

        points = np.array(list(self._cells.values()), dtype=np.complex128)
        turned: Points = (points - complex(pose.x, pose.y)) * np.exp(-1j * pose.yaw)
        return turned

    def cloud(self) -> NDArray[np.float32]:
        """Rows of x, y, z in the frame of the odometry, for a costmap.

        The floor of the latest scan is at 0, and each drop that it remembers at ``-max_drop_m``.
        """

        points = np.concatenate([self._floor, np.array([*self._cells.values()], np.complex128)])
        z = np.full(len(points), -self.max_drop_m)
        z[: len(self._floor)] = 0.0
        return np.column_stack([points.real, points.imag, z]).astype(np.float32)

    def _side_by_side(self, missing: NDArray[np.bool_]) -> NDArray[np.bool_]:
        kept = np.zeros(len(missing), dtype=np.bool_)
        index = np.flatnonzero(missing)
        for group in np.split(index, np.flatnonzero(np.diff(index) > 1) + 1):
            if len(group) >= self.min_beams:
                kept[group] = True
        return kept

    @staticmethod
    def _cell(point: complex) -> tuple[int, int]:
        return math.floor(point.real / _CELL_M), math.floor(point.imag / _CELL_M)
