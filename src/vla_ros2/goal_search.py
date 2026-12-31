"""Turn a mobile robot on the spot until its goal comes into view, then let the policy drive.

Navigation policies such as OmniVLA-edge head for what they see; they do not look for a goal behind
the robot. The checks come from ``vla_ros2.arrival``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoalSearchConfig:
    required_consecutive: int = 2  # checks that see the goal before the policy drives
    look_first: int = 2  # checks without the goal before the robot starts to turn
    lost_sec: float = 5.0  # not seen for this long while driving: search again
    stale_check_sec: float = 3.0  # do not turn blindly without checks

    def __post_init__(self) -> None:
        if min(self.required_consecutive, self.look_first) < 1:
            raise ValueError("required_consecutive and look_first must be at least 1")
        if min(self.lost_sec, self.stale_check_sec) <= 0:
            raise ValueError("lost_sec and stale_check_sec must be positive")


class GoalSearch:
    """``looking`` / ``turning`` -> ``driving`` -> ``arrived``; one instance per robot."""

    def __init__(self, config: GoalSearchConfig | None = None) -> None:
        self.config = config or GoalSearchConfig()
        self.reset()

    def reset(self) -> None:
        """Start over, for a new goal."""

        self.state = "looking"
        self._seen = 0
        self._not_seen = 0
        self._last_check: float | None = None
        self._last_seen = 0.0

    def on_check(self, now: float, *, seen: bool, near: bool, arrived: bool) -> None:
        """Add one arrival check: is the goal in view, is it near, has the robot arrived?"""

        self._last_check = now
        if arrived:
            self.state = "arrived"
        if self.state == "arrived":
            return
        if self.state == "driving":
            if seen:
                self._last_seen = now
            elif now - self._last_seen > self.config.lost_sec:
                self.reset()
                self._last_check = now
            return
        # What is near before the robot has moved is often the previous goal, taken for this one.
        if seen and not near:
            self._seen += 1
            self._not_seen = 0
            self.state = "looking"  # stand still to look again
            if self._seen >= self.config.required_consecutive:
                self.state = "driving"
                self._last_seen = now
        else:
            self._seen = 0
            self._not_seen += 1
            if self._not_seen >= self.config.look_first:
                self.state = "turning"

    def turn(self, now: float) -> bool:
        """Whether the robot should turn at this moment."""

        fresh = self._last_check is not None and (
            now - self._last_check <= self.config.stale_check_sec
        )
        return self.state == "turning" and fresh
