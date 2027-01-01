"""Tell when a mobile robot has arrived at the object that its instruction names.

An open-vocabulary detector (OWL-ViT, https://huggingface.co/google/owlvit-base-patch32) finds the
object in the forward camera. Where the bottom of its box meets the floor gives the distance, so the
camera must look straight ahead at a known height, and the object must stand on a flat floor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vla_ros2.core.errors import MissingDependencyError
from vla_ros2.detour import Pose, object_position

MODEL_ID = "google/owlvit-base-patch32"
REVISION = "cbc355fb364588351c5d51c7f74465e8e7ec6f72"

Box = tuple[float, float, float, float]  # left, top, right, bottom as fractions of the image


@dataclass(frozen=True)
class Detection:
    score: float
    box: Box


@dataclass(frozen=True)
class FloorCamera:
    """A camera that looks straight ahead over a flat floor, with square pixels."""

    height_m: float
    horizontal_fov_rad: float

    def __post_init__(self) -> None:
        if self.height_m <= 0 or not 0 < self.horizontal_fov_rad < math.pi:
            raise ValueError("height_m must be positive and horizontal_fov_rad between 0 and pi")

    def distance(self, box: Box, width: int, height: int) -> float:
        """Metres along the floor to the bottom of ``box``; infinite at or above the horizon."""

        focal = width / 2 / math.tan(self.horizontal_fov_rad / 2)
        below_horizon = (box[3] - 0.5) * height
        if below_horizon <= 0:
            return math.inf
        ahead = self.height_m * focal / below_horizon
        aside = ahead * ((box[0] + box[2]) / 2 - 0.5) * width / focal
        return math.hypot(ahead, aside)

    def bearing(self, box: Box) -> float:
        """Radians to the middle of ``box``; positive to the left."""

        return -math.atan((box[0] + box[2] - 1) * math.tan(self.horizontal_fov_rad / 2))


@dataclass(frozen=True)
class ArrivalConfig:
    near_m: float = 1.5  # to the front of the object; the robot needs two checks inside this
    # A box that reaches this close is cut off by the image or is the floor itself.
    min_m: float = 0.5
    min_score: float = 0.15
    # Perhaps the object. Enough to follow it on the way, and for vla_ros2.goal_search when a full
    # turn showed nothing better.
    maybe_score: float = 0.1
    max_step_m: float = 1.0  # between two checks that follow the same object
    required_consecutive: int = 2
    # Seen this often in a row without a jump, and from this much further away, it is the object
    # that the robot has come to, also if it scores only maybe_score from close by.
    tracked_checks: int = 5
    tracked_m: float = 2.0
    # For something near from the start, which needs the pose of the robot: see NearFromStart.
    near_start_score: float = 0.28
    near_start_ratio: float = 3.5  # to the best sight further away
    look_around_rad: float = 2 * math.pi  # less the field of view is enough
    same_object_m: float = 0.6  # two sights within this are of the same object
    moved_m: float = 0.3  # further from where it began, it has to look around again

    def __post_init__(self) -> None:
        if not 0 <= self.min_m < self.near_m or self.required_consecutive < 1:
            raise ValueError("need 0 <= min_m < near_m and required_consecutive >= 1")


class NearFromStart:
    """Whether the robot was at its goal already when the goal came.

    The detector always finds something, so something near may be another object. This needs a look
    all around from one place. The object of the best sight must be near in two sights, and that one
    much better than any of something further away. It must not be where the robot arrived at
    another goal before.
    """

    def __init__(self, config: ArrivalConfig) -> None:
        self.config = config
        self._reached: dict[str, tuple[float, float]] = {}
        self.reset("")

    def reset(self, goal: str) -> None:
        self._goal = goal
        self._start: Pose | None = None

    def reached(self, position: tuple[float, float]) -> None:
        self._reached[self._goal] = position

    def update(
        self,
        pose: Pose,
        score: float,
        distance_m: float,
        bearing: float,
        sure_score: float = 0.0,
    ) -> bool:
        config = self.config
        start = self._start
        if start is None or math.dist((pose.x, pose.y), (start.x, start.y)) > config.moved_m:
            self._start = pose
            self._yaw = pose.yaw
            self._turned = 0.0
            self._sights: list[tuple[float, tuple[float, float], bool]] = []
        self._turned += abs(math.remainder(pose.yaw - self._yaw, 2 * math.pi))
        self._yaw = pose.yaw
        if config.min_m <= distance_m < math.inf:
            position = object_position(pose, distance_m, bearing)
            self._sights.append((score, position, distance_m < config.near_m))
        if self._turned < config.look_around_rad or not self._sights:
            return False
        best, position, _ = max(self._sights)

        def same(other: tuple[float, float]) -> bool:
            return math.dist(position, other) <= config.same_object_m

        # Just at near_m, some sights of the same object are near and others are not.
        enough = max(config.min_score, sure_score)
        near = sum(s >= enough and near and same(p) for s, p, near in self._sights)
        other = max((s for s, p, near in self._sights if not near and not same(p)), default=0.0)
        if (
            best < max(config.near_start_score, config.near_start_ratio * other)
            or near < config.required_consecutive
            or any(same(at) for goal, at in self._reached.items() if goal != self._goal)
        ):
            return False
        self.reached(position)  # it may be behind the robot now
        return True


class ArrivalJudge:
    """Turns detections into ``searching`` -> ``approaching`` -> ``arrived``.

    A robot arrives by coming near. Something that is already near when the instruction comes is
    often the previous goal, taken for the new one; it counts only with the robot's pose and after
    a look around, see ``NearFromStart``.
    """

    def __init__(self, config: ArrivalConfig | None = None) -> None:
        self.config = config or ArrivalConfig()
        self._near_start = NearFromStart(self.config)
        self.reset()

    def reset(self, goal: str = "") -> None:
        self._near_start.reset(goal)
        self.phase = "searching"
        self.consecutive = 0
        self._far = 0  # checks in a row that saw it further away
        self._followed = 0  # the same, counting also what is only perhaps the object
        self._tracked = 0  # checks in a row that may have seen the same object, near ones too
        self._tracked_from = 0.0  # how far away that was at first
        self._missed = 0  # checks since then; one does not matter
        self._last_m = math.inf
        self._sure = 0  # sights since it came into view that scored enough
        # It came near something, but without enough such sights; the score that they need.
        self._doubt = 0.0
        self.seen = False  # in the latest check
        self.maybe = False  # perhaps, further away: the score alone is too low to be sure

    @property
    def arrived(self) -> bool:
        return self.phase == "arrived"

    def update(
        self,
        score: float,
        distance_m: float,
        *,
        bearing: float = 0.0,
        pose: Pose | None = None,
        sure_score: float = 0.0,
    ) -> bool:
        """Add one check; returns whether this one says that the object is near.

        ``pose`` is where the robot was when the image was taken. ``sure_score`` is for a robot that
        does not drive to the object but only passes by, or came to have a closer look at something
        doubtful: two sights must have this score.
        """

        self.seen = score >= self.config.min_score and (self.config.min_m <= distance_m < math.inf)
        self.maybe = score >= self.config.maybe_score and (
            self.config.near_m <= distance_m < math.inf
        )
        near = self.seen and distance_m < self.config.near_m
        if not near and self._is_tracked(score, distance_m, sure_score):
            near = self.seen = True
        if self.arrived:
            return near
        # It has passed what it doubted, or stopped beside it and turned away: that was no approach.
        lost = self._missed > 0 and not (self.seen or self.maybe)
        left = sure_score <= 0 and self.maybe  # now it drives there from further away
        if self._doubt > 0 and (lost or left):
            self._doubt = 0.0
            self.phase = "searching"
            self.consecutive = self._far = self._followed = 0
        # When the robot stops there, the doubt remains as long as it sees the object.
        sure_score = max(sure_score, self._doubt)
        self._far = self._far + 1 if self.seen and not near else 0
        # A doubtful object must come near without a jump: that would be another object.
        steady = abs(distance_m - self._last_m) <= self.config.max_step_m
        followed = self._followed >= self.config.required_consecutive and near and steady
        if self._far >= self.config.required_consecutive or followed:
            self.phase = "approaching"
        if self.seen or self.maybe:
            self._followed = (self._followed + 1 if steady else 1) if self.maybe else 0
            self._tracked = self._tracked + 1 if steady else 1
            if self._tracked == 1:
                self._tracked_from = distance_m
            self._missed, self._last_m = 0, distance_m
            self._sure += score >= sure_score
        else:
            self._missed += 1
            if self._missed > 1:
                self._followed, self._last_m, self._sure = 0, math.inf, 0
                self._tracked = 0
        self.consecutive = self.consecutive + 1 if near and self.phase == "approaching" else 0
        if self.consecutive >= self.config.required_consecutive:
            if sure_score <= 0 or self._sure >= self.config.required_consecutive:
                self.phase = "arrived"
            else:
                self._doubt = sure_score
        if pose is not None:
            if self._near_start.update(pose, score, distance_m, bearing, sure_score):
                self.phase = "arrived"
            if self.arrived and near:
                self._near_start.reached(object_position(pose, distance_m, bearing))
        return near

    def _is_tracked(self, score: float, distance_m: float, sure_score: float) -> bool:
        """Whether a doubtful sight from close by is of what the robot has come to."""

        config = self.config
        return (
            sure_score <= 0
            and self.phase == "approaching"
            and score >= config.maybe_score
            and config.min_m <= distance_m < config.near_m
            and abs(distance_m - self._last_m) <= config.max_step_m
            and self._tracked >= config.tracked_checks
            and self._tracked_from - distance_m >= config.tracked_m
        )


class OwlVitDetector:
    """The best box for a short description, on a CPU in about half a second."""

    model_id = MODEL_ID

    def __init__(self, *, device: str = "cpu", num_threads: int | None = None) -> None:
        try:
            import torch
            from PIL import Image
            from transformers import OwlViTForObjectDetection, OwlViTProcessor
        except ImportError as exc:
            msg = (
                "Arrival detection requires torch and transformers. "
                'Install them with: pip install "vla_ros2[omnivla]"'
            )
            raise MissingDependencyError(msg) from exc
        if num_threads is not None:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self._image_cls = Image
        self.device = device
        self._processor = OwlViTProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        model = OwlViTForObjectDetection.from_pretrained(MODEL_ID, revision=REVISION)
        self._model = model.eval().to(device)

    def detect(self, image: NDArray[np.uint8], description: str) -> Detection:
        return self.detect_all(image, [description])[0]

    def detect_all(self, image: NDArray[np.uint8], descriptions: Sequence[str]) -> list[Detection]:
        """The best box for each description. More of them take hardly longer than one."""

        texts = [[f"a photo of a {description}" for description in descriptions]]
        inputs: Any = self._processor(
            images=self._image_cls.fromarray(image),
            text=texts,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.inference_mode():
            output = self._model(**inputs)
        detections = []
        for scores in output.logits[0].sigmoid().T:
            best = int(scores.argmax())
            x, y, w, h = (float(v) for v in output.pred_boxes[0, best])
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            detections.append(Detection(float(scores[best]), box))
        return detections
