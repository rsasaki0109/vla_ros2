"""Slow a mobile robot down, and stop it, before it drives into what a laser scanner sees.

Learned navigation policies avoid obstacles only as far as their training taught them. This looks at
the path that a velocity command leads along and limits the speed so that the robot can still stop.
It never adds motion and does not steer around anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.complex128]  # x + iy in metres: x ahead of the robot's middle, y to the left

_STEP_M = 0.02


@dataclass(frozen=True)
class ObstacleStopConfig:
    robot_radius_m: float  # of a circle around the whole robot, so that it can turn on the spot
    margin_m: float = 0.08  # to keep between the robot and anything else
    deceleration: float = 0.5  # m/s^2 that the robot surely reaches when it brakes
    reaction_sec: float = 0.3  # from a change in front of the scanner until the robot brakes

    def __post_init__(self) -> None:
        if min(self.robot_radius_m, self.deceleration) <= 0:
            raise ValueError("robot_radius_m and deceleration must be positive")
        if min(self.margin_m, self.reaction_sec) < 0:
            raise ValueError("margin_m and reaction_sec must not be negative")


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
        times = lengths / speed
        if abs(yaw_rate) < 1e-6:
            path = velocity * times
        else:
            path = velocity * (np.exp(1j * yaw_rate * times) - 1) / (1j * yaw_rate)
        distances = np.abs(points[None, :] - path[:, None])
        too_near = distances < self.config.robot_radius_m + self.config.margin_m
        hits = (too_near & (distances < distances[0] - 1e-6)).any(axis=1)
        if not hits.any():
            return math.inf
        return float(lengths[max(int(hits.argmax()) - 1, 0)])

    def limit(self, points: Points, linear_x: float, linear_y: float, yaw_rate: float) -> Limited:
        """The same command, slower if need be. The turning stays: it may lead out of a dead end."""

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
        return Limited(velocity.real, velocity.imag, free)

    def _stopping_distance(self, speed: float) -> float:
        return speed * self.config.reaction_sec + speed**2 / (2 * self.config.deceleration)

    def _allowed_speed(self, free_m: float) -> float:
        """The inverse of ``_stopping_distance``."""

        if math.isinf(free_m):
            return math.inf
        lost = self.config.deceleration * self.config.reaction_sec
        return math.sqrt(lost**2 + 2 * self.config.deceleration * free_m) - lost
