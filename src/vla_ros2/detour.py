"""Decide when a policy is stuck in front of an obstacle, and where its goal is.

Policies such as OmniVLA-edge head for what they see. When something else is in the way, a planner
has to take over, and that needs the goal as a position instead of a description.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    stamp: float  # seconds, on the same clock as the camera images
    x: float
    y: float
    yaw: float


class PoseHistory:
    """Where the robot was when an image was taken; a detection takes a while."""

    def __init__(self, keep_sec: float = 10.0, max_gap_sec: float = 0.3) -> None:
        self.keep_sec = keep_sec
        self.max_gap_sec = max_gap_sec
        self._poses: deque[Pose] = deque()

    def add(self, pose: Pose) -> None:
        if self._poses and pose.stamp < self._poses[-1].stamp:
            self._poses.clear()  # the clock was set back
        self._poses.append(pose)
        while pose.stamp - self._poses[0].stamp > self.keep_sec:
            self._poses.popleft()

    @property
    def last(self) -> Pose | None:
        return self._poses[-1] if self._poses else None

    def at(self, stamp: float) -> Pose | None:
        """The nearest known pose, or None if none is near enough."""

        pose = min(self._poses, key=lambda p: abs(p.stamp - stamp), default=None)
        if pose is None or abs(pose.stamp - stamp) > self.max_gap_sec:
            return None
        return pose


def object_position(pose: Pose, distance_m: float, bearing_rad: float) -> tuple[float, float]:
    """Of something seen from ``pose``; a positive bearing is to the left."""

    angle = pose.yaw + bearing_rad
    return pose.x + distance_m * math.cos(angle), pose.y + distance_m * math.sin(angle)


def stand_off(
    robot: Pose, target: tuple[float, float], stand_off_m: float
) -> tuple[float, float, float]:
    """A pose in front of ``target``, on the robot's side and facing it."""

    dx, dy = target[0] - robot.x, target[1] - robot.y
    distance = math.hypot(dx, dy)
    if distance <= stand_off_m:
        return robot.x, robot.y, math.atan2(dy, dx)
    keep = 1.0 - stand_off_m / distance
    return robot.x + keep * dx, robot.y + keep * dy, math.atan2(dy, dx)


class StuckJudge:
    """Stuck: blocked once, and still in the same place some seconds later.

    It need not be blocked all the time: with the goal hidden behind the obstacle, the robot may
    turn on the spot to look for it.
    """

    def __init__(self, stuck_sec: float = 4.0, moved_m: float = 0.2) -> None:
        if stuck_sec <= 0 or moved_m <= 0:
            raise ValueError("stuck_sec and moved_m must be positive")
        self.stuck_sec = stuck_sec
        self.moved_m = moved_m
        self.reset()

    def reset(self) -> None:
        self._since: float | None = None
        self._place = (0.0, 0.0)

    def update(self, now: float, blocked: bool, pose: Pose) -> bool:
        if self._since is not None and (
            math.hypot(pose.x - self._place[0], pose.y - self._place[1]) > self.moved_m
        ):
            self._since = None
        if blocked and self._since is None:
            self._since = now
            self._place = (pose.x, pose.y)
        return self._since is not None and now - self._since >= self.stuck_sec


class HeldJudge:
    """Held: told to drive forward with nothing in sight, but the robot does not move.

    Laser scanners do not see glass, nor what is lower or higher than they are.
    """

    def __init__(self, expected_m: float = 0.6, moved_m: float = 0.1) -> None:
        if not 0 < moved_m < expected_m:
            raise ValueError("moved_m must be positive and less than expected_m")
        self.expected_m = expected_m
        self.moved_m = moved_m
        self.reset()

    def reset(self) -> None:
        self._from: Pose | None = None
        self._expected = self._at = 0.0

    def update(self, now: float, speed: float, pose: Pose) -> bool:
        """``speed`` (m/s) is the present command; call it at least a few times per second."""

        start = self._from
        if speed <= 0:
            self.reset()
        elif start is None or math.hypot(pose.x - start.x, pose.y - start.y) > self.moved_m:
            self._from, self._expected = pose, 0.0
        else:
            self._expected += speed * (now - self._at)
        self._at = now
        return self._expected >= self.expected_m
