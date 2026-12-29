"""Turn an ``eef_delta`` action into a bounded velocity for MoveIt Servo. No ROS2 needed."""

from __future__ import annotations

import math
from dataclasses import dataclass

from vla_ros2_ros.action_parse import ParsedVLAAction, parsed_twist_from_eef_delta

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class ServoCommand:
    frame_id: str
    linear: Vector  # m/s
    angular: Vector  # rad/s
    clipped: bool = False


class RejectedAction(ValueError):
    """The action must not move the robot."""


def _limit(vector: Vector, maximum: float) -> tuple[Vector, bool]:
    """Shorten the vector to ``maximum``; its direction does not change."""

    norm = math.hypot(*vector)
    if norm <= maximum:
        return vector, False
    x, y, z = (value * maximum / norm for value in vector)
    return (x, y, z), True


def servo_command(
    parsed: ParsedVLAAction,
    *,
    max_linear: float,
    max_angular: float,
    command_frame: str = "",
) -> ServoCommand:
    """Velocity that covers the action's displacement in its ``dt``, within the limits."""

    if parsed.metadata.get("dry_run"):
        raise RejectedAction("the runtime is in dry run")
    if parsed.action_space != "eef_delta":
        raise RejectedAction(f"action_space is {parsed.action_space!r}, not 'eef_delta'")
    if not all(math.isfinite(value) for value in parsed.data):
        raise RejectedAction("the action has a NaN or infinite value")
    if not (math.isfinite(parsed.dt) and parsed.dt > 0):
        raise RejectedAction(f"dt is {parsed.dt}, so a displacement has no velocity")
    frame_id = command_frame or parsed.frame_id
    if not frame_id:
        raise RejectedAction("the action has no frame_id; set command_frame")
    delta = parsed_twist_from_eef_delta(parsed)
    if delta is None:
        raise RejectedAction(f"no x/y/z/roll/pitch/yaw in names {parsed.names}")

    dt = parsed.dt
    linear, linear_clipped = _limit(
        (delta.linear_x / dt, delta.linear_y / dt, delta.linear_z / dt), max_linear
    )
    angular, angular_clipped = _limit(
        (delta.angular_x / dt, delta.angular_y / dt, delta.angular_z / dt), max_angular
    )
    return ServoCommand(frame_id, linear, angular, linear_clipped or angular_clipped)
