"""Turn a mobile robot on the spot until its goal comes into view, then let the policy drive.

Navigation policies such as OmniVLA-edge head for what they see; they do not look for a goal behind
the robot. The checks come from ``vla_ros2.arrival``. When a full turn did not show the goal,
``vla_ros2.exploration`` knows where else to look.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vla_ros2.detour import Pose


@dataclass(frozen=True)
class GoalSearchConfig:
    required_consecutive: int = 2  # checks that see the goal before the policy drives
    look_first: int = 2  # checks without the goal before the robot starts to turn
    full_turn_sec: float = 16.0  # turning time after which a doubtful sight of the goal is enough
    lost_sec: float = 5.0  # not seen for this long while driving: search again
    stale_check_sec: float = 3.0  # do not turn blindly without checks
    explore: bool = False  # go and look elsewhere after a full turn without the goal

    def __post_init__(self) -> None:
        if min(self.required_consecutive, self.look_first) < 1:
            raise ValueError("required_consecutive and look_first must be at least 1")
        if min(self.full_turn_sec, self.lost_sec, self.stale_check_sec) <= 0:
            raise ValueError("full_turn_sec, lost_sec and stale_check_sec must be positive")


class Glimpses:
    """Where the goal may be, from sights that were too doubtful to follow.

    A detector that is wrong tends to be wrong here and there; several sights that put the object in
    the same place are worth a look from close by.
    """

    def __init__(self, required: int = 3, same_object_m: float = 1.0) -> None:
        self._required = required
        self._same_m = same_object_m
        self.clear()

    def clear(self) -> None:
        # For each object: how many sights, and the best one: score, robot, position of the object.
        self._objects: list[tuple[int, float, Pose, tuple[float, float]]] = []

    def add(self, score: float, robot: Pose, position: tuple[float, float]) -> None:
        for i, (count, best, pose, at) in enumerate(self._objects):
            if math.dist(at, position) <= self._same_m:
                if score > best:
                    best, pose, at = score, robot, position
                self._objects[i] = (count + 1, best, pose, at)
                return
        self._objects.append((1, score, robot, position))

    def take(self) -> tuple[float, Pose, tuple[float, float]] | None:
        """The best object with enough sights, which is then forgotten."""

        enough = [o for o in self._objects if o[0] >= self._required]
        if not enough:
            return None
        chosen = max(enough, key=lambda o: o[1])
        self._objects.remove(chosen)
        return chosen[1:]


class GoalSearch:
    """``looking`` / ``turning`` -> ``driving`` -> ``arrived``; one instance per robot.

    With ``explore``, a full turn in vain leads to ``exploring``: the caller then takes the robot to
    another place and calls ``look_again``, or ``stay`` if there is none left. If there was a
    doubtful sight where the goal came, it follows that first, once.
    """

    def __init__(self, config: GoalSearchConfig | None = None) -> None:
        self.config = config or GoalSearchConfig()
        self.reset()

    def reset(self) -> None:
        """Start over, for a new goal."""

        self.state = "looking"
        self._elsewhere = False  # it is no longer where the goal came
        self._stays = not self.config.explore
        self._maybe = False  # there was a doubtful sight, and it has not followed it yet
        self.look_again()

    def look_again(self, *, known: bool = False) -> None:
        """Look around from the present place.

        ``known``: it has seen the goal from here before, so a less certain sight is enough.
        """

        if known:
            self._elsewhere = False
            self._maybe = False
        self.state = "looking"
        self._seen = 0
        self._not_seen = 0
        self._turned_sec = 0.0
        self._last_check: float | None = None
        self._last_seen = 0.0

    def stay(self) -> None:
        """There is nowhere else to look, so from now on doubtful sights have to do."""

        self._stays = True
        self.look_again()

    def on_check(
        self,
        now: float,
        *,
        seen: bool,
        near: bool,
        arrived: bool,
        maybe: bool = False,
        sure: bool = True,
    ) -> None:
        """Add one arrival check: is the goal in view, is it near, has the robot arrived?

        ``maybe`` is a sight of the goal that is too doubtful for the first full turn. How sure a
        detector is depends on the object, so after a turn without a better sight one is enough. If
        it was wrong, the robot loses it on the way and searches again.

        ``sure`` is a sight that is clear enough while there are other places to look at. The more
        the robot sees on its way, the more there is that resembles the goal.
        """

        if self.state == "turning" and self._last_check is not None:
            self._turned_sec += min(now - self._last_check, self.config.stale_check_sec)
        self._last_check = now
        turned = self._turned_sec >= self.config.full_turn_sec
        sight = seen  # enough to follow it
        if self._elsewhere and not self._stays:
            seen = seen and sure
        self._maybe |= maybe and not near and not self._elsewhere
        if turned and (self._stays or self._maybe):
            required = 1
            seen = seen or maybe
        else:
            required = self.config.required_consecutive
            seen = seen or ((sight or maybe) and self._seen > 0)  # confirms the sight before
        if arrived:
            self.state = "arrived"
        if self.state == "arrived":
            return
        if self.state == "driving":
            if seen or sight:
                self._last_seen = now
            elif now - self._last_seen > self.config.lost_sec:
                self.look_again()
                self._last_check = now
            return
        # What is near before the robot has moved is often the previous goal, taken for this one.
        if seen and not near:
            self._seen += 1
            self._not_seen = 0
            if self.state != "exploring":
                self.state = "looking"  # stand still to look again
            if self._seen >= required:
                self.state = "driving"
                if turned:
                    self._maybe = False
                    self._elsewhere = True
                self._last_seen = now
        else:
            self._seen = 0
            self._not_seen += 1
            if self.state == "exploring":
                return
            turns = 2 if self._maybe else 1
            if not self._stays and self._turned_sec >= turns * self.config.full_turn_sec:
                self.state = "exploring"
                self._elsewhere = True
                self._maybe = False
            elif self._not_seen >= self.config.look_first:
                self.state = "turning"

    def turn(self, now: float) -> bool:
        """Whether the robot should turn at this moment."""

        fresh = self._last_check is not None and (
            now - self._last_check <= self.config.stale_check_sec
        )
        return self.state == "turning" and fresh
