from __future__ import annotations

import math
from typing import Any

import pytest
from vla_ros2_ros.action_parse import ParsedVLAAction, parse_action_fields
from vla_ros2_ros.servo_command import RejectedAction, ServoCommand, servo_command

_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


def _parsed(**changes: Any) -> ParsedVLAAction:
    fields: dict[str, Any] = {
        "model_name": "m",
        "adapter_name": "a",
        "action_space": "eef_delta",
        "control_mode": "eef_delta",
        "frame_id": "base_link",
        "dt": 0.2,
        "data": [0.002, 0.0, -0.004, 0.0, 0.0, 0.02, 1.0],
        "names": _NAMES,
    }
    return parse_action_fields(**{**fields, **changes})


def _command(parsed: ParsedVLAAction, **changes: Any) -> ServoCommand:
    return servo_command(parsed, **{"max_linear": 0.05, "max_angular": 0.25, **changes})


def test_displacement_becomes_velocity() -> None:
    command = _command(_parsed())
    assert command.linear == pytest.approx((0.01, 0.0, -0.02))
    assert command.angular == pytest.approx((0.0, 0.0, 0.1))
    assert (command.frame_id, command.clipped) == ("base_link", False)
    assert _command(_parsed(), command_frame="panda_link0").frame_id == "panda_link0"


def test_limit_keeps_the_direction() -> None:
    command = _command(_parsed(data=[0.3, 0.4, 0.0, 0.0, 0.0, 9.0, 1.0]))
    assert command.linear == pytest.approx((0.03, 0.04, 0.0))
    assert command.angular == pytest.approx((0.0, 0.0, 0.25))
    assert command.clipped


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"action_space": "joint_position"}, "action_space"),
        ({"action_space": ""}, "action_space"),
        ({"data": [math.nan] + [0.0] * 6}, "NaN"),
        ({"data": [0.0] * 6 + [math.inf]}, "NaN or infinite"),
        ({"dt": 0.0}, "dt"),
        ({"dt": math.nan}, "dt"),
        ({"frame_id": ""}, "frame_id"),
        ({"names": []}, "names"),
        ({"metadata_json": '{"dry_run": true}'}, "dry run"),
    ],
)
def test_rejected(changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(RejectedAction, match=reason):
        _command(_parsed(**changes))
