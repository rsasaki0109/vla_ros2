"""Slow a mobile robot down, and stop it, before it drives into what a laser scanner sees.

Learned navigation policies avoid obstacles only as far as their training taught them. This looks at
the path that a velocity command leads along and limits the speed so that the robot can still stop.
It never adds motion and does not steer around anything.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.complex128]  # x + iy in metres: x ahead of the robot's middle, y to the left

_STEP_M = 0.02
_SIDE_BY_SIDE_M = 0.2


@dataclass(frozen=True)
class ObstacleStopConfig:
    robot_radius_m: float  # of a circle around the whole robot, so that it can turn on the spot
    margin_m: float = 0.08  # to keep between the robot and anything else
    deceleration: float = 0.5  # m/s^2 that the robot surely reaches when it brakes
    reaction_sec: float = 0.3  # from a change in front of the scanner until the robot brakes
    # m/s at which something that moves may come towards the robot while it brakes
    moving_speed: float = 1.0

    def __post_init__(self) -> None:
        if min(self.robot_radius_m, self.deceleration) <= 0:
            raise ValueError("robot_radius_m and deceleration must be positive")
        if min(self.margin_m, self.reaction_sec, self.moving_speed) < 0:
            raise ValueError("margin_m, reaction_sec and moving_speed must not be negative")


@dataclass(frozen=True)
class Limited:
    linear_x: float
    linear_y: float
    free_m: float  # to drive until something is too near; infinite if nothing is


def scan_points(
    ranges: NDArray[np.floating],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    mount: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Points:
    """What a planar scan hit; ``mount`` is the scanner's x, y and yaw on the robot."""

    values = np.asarray(ranges, dtype=np.float64)
    angles = angle_min + angle_increment * np.arange(len(values)) + mount[2]
    hit = np.isfinite(values) & (values >= range_min) & (values <= range_max)
    points: Points = values[hit] * np.exp(1j * angles[hit]) + complex(mount[0], mount[1])
    return points


class MovingPoints:
    """Finds what moves: it is now where an earlier scan saw through.

    A single beam often hits something thin, such as the leg of a chair, that it missed before. So
    it takes ``min_points`` side by side.
    """

    def __init__(self, window_sec: float = 0.7, closer_m: float = 0.1, min_points: int = 3) -> None:
        self.min_points = min_points
        self.window_sec = window_sec
        self.closer_m = closer_m
        self._scans: deque[tuple[float, complex, float, float, NDArray[np.float64]]] = deque()

    def update(
        self,
        stamp: float,
        ranges: NDArray[np.floating],
        angle_min: float,
        angle_increment: float,
        scanner: tuple[float, float, float],
        points: Points,
    ) -> NDArray[np.bool_]:
        """Which of ``points`` move. They and ``scanner`` (x, y, yaw) are in a frame that does not
        move with the robot, such as that of its odometry."""

        while self._scans and not 0 <= stamp - self._scans[0][0] <= self.window_sec:
            self._scans.popleft()
        moving = np.zeros(len(points), dtype=np.bool_)
        for _, origin, first, increment, seen in self._scans:
            rays = points - origin
            beams = np.angle(rays * np.exp(-1j * first)) % (2 * math.pi) / increment
            index = np.rint(beams).astype(np.int64)
            known = index < len(seen)
            moving[known] |= seen[index[known]] > np.abs(rays[known]) + self.closer_m
        # Near the edge of something a beam may just miss it, so the nearest of its neighbours
        # counts. NaN and what is below the minimum range (0) say nothing about the space there.
        values = np.asarray(ranges, dtype=np.float64)
        values = np.where(np.isnan(values), 0.0, values)
        nearest = np.stack([np.roll(values, i) for i in range(-2, 3)]).min(axis=0)
        origin = complex(scanner[0], scanner[1])
        self._scans.append((stamp, origin, angle_min + scanner[2], angle_increment, nearest))
        return self._side_by_side(points, moving)

    def _side_by_side(self, points: Points, moving: NDArray[np.bool_]) -> NDArray[np.bool_]:
        index = np.flatnonzero(moving)
        apart = (np.diff(index) > 1) | (np.abs(np.diff(points[index])) > _SIDE_BY_SIDE_M)
        kept = np.zeros(len(points), dtype=np.bool_)
        for group in np.split(index, np.flatnonzero(apart) + 1):
            if len(group) >= self.min_points:
                kept[group] = True
        return kept


class ObstacleStop:
    def __init__(self, config: ObstacleStopConfig) -> None:
        self.config = config

    def free_distance(self, points: Points, velocity: complex, yaw_rate: float) -> float:
        """Metres to drive with this velocity until a point is too near; infinite if none is.

        Something that is too near already counts only if the robot would come nearer still.
        """

        speed = abs(velocity)
        if speed == 0.0 or len(points) == 0:
            return math.inf
        # Twice what the robot needs to stop: beyond that, nothing slows it down.
        reach = 2 * self._stopping_distance(speed) + _STEP_M
        lengths = np.arange(0.0, reach + _STEP_M, _STEP_M)
        path = self._path(velocity, yaw_rate, lengths / speed)
        distances = np.abs(points[None, :] - path[:, None])
        too_near = distances < self.config.robot_radius_m + self.config.margin_m
        hits = (too_near & (distances < distances[0] - 1e-6)).any(axis=1)
        if not hits.any():
            return math.inf
        return float(lengths[max(int(hits.argmax()) - 1, 0)])

    def limit(
        self,
        points: Points,
        linear_x: float,
        linear_y: float,
        yaw_rate: float,
        moving: Points | None = None,
    ) -> Limited:
        """The same command, slower if need be. The turning stays: it may lead out of a dead end.

        ``moving`` are those of ``points`` that move.
        """

        velocity = complex(linear_x, linear_y)
        free = math.inf
        # Slower at the same yaw rate is a tighter curve, which has to be free as well.
        for _ in range(8):
            ahead = self.free_distance(points, velocity, yaw_rate)
            allowed = self._allowed_speed(ahead)
            free = min(free, ahead)
            if abs(velocity) <= allowed:
                break
            velocity *= allowed / abs(velocity) if allowed > 0.01 else 0.0
        else:
            velocity = 0j
        if moving is not None and len(moving):
            for share in np.linspace(1.0, 0.0, 11):
                if not self._may_meet(moving, share * velocity, yaw_rate):
                    velocity *= share
                    break
        return Limited(velocity.real, velocity.imag, free)

    def _may_meet(self, moving: Points, velocity: complex, yaw_rate: float) -> bool:
        """Whether something can come too near before the robot has braked from this velocity."""

        speed = abs(velocity)
        if speed < 0.01:
            return False
        config = self.config
        braking = config.reaction_sec + speed / config.deceleration
        lengths = np.arange(0.0, self._stopping_distance(speed) + _STEP_M, _STEP_M)
        path = self._path(velocity, yaw_rate, lengths / speed)
        distances = np.abs(moving[None, :] - path[:, None])
        reach = config.robot_radius_m + config.margin_m + config.moving_speed * braking
        return bool(((distances < reach) & (distances < distances[0] - 1e-6)).any())

    @staticmethod
    def _path(velocity: complex, yaw_rate: float, times: NDArray[np.float64]) -> Points:
        if abs(yaw_rate) < 1e-6:
            return np.asarray(velocity * times, dtype=np.complex128)
        curve = velocity * (np.exp(1j * yaw_rate * times) - 1) / (1j * yaw_rate)
        return np.asarray(curve, dtype=np.complex128)

    def _stopping_distance(self, speed: float) -> float:
        return speed * self.config.reaction_sec + speed**2 / (2 * self.config.deceleration)

    def _allowed_speed(self, free_m: float) -> float:
        """The inverse of ``_stopping_distance``."""

        if math.isinf(free_m):
            return math.inf
        lost = self.config.deceleration * self.config.reaction_sec
        return math.sqrt(lost**2 + 2 * self.config.deceleration * free_m) - lost
