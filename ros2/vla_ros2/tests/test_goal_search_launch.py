"""Launch test: vla_goal_search_node turns until the goal is seen, then hands it on, then stops."""

from __future__ import annotations

import json
import os
import time
import unittest
from pathlib import Path

import launch
import launch_testing.actions
import pytest
import rclpy
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from vla_ros2_msgs.msg import VLAAction, VLAInstruction, VLATaskStatus
from vla_ros2_ros.qos import action_qos, instruction_qos, status_qos

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(p for p in (_REPO_SRC, os.environ.get("PYTHONPATH", "")) if p)
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_goal_search_node",
                parameters=[{"dry_run": False, "publish_hz": 20.0, "stale_goal_sec": 0.5}],
            ),
            Node(  # dry_run is the default: never turns the robot
                package="vla_ros2",
                executable="vla_goal_search_node",
                name="dry",
                parameters=[{"publish_hz": 20.0}],
                remappings=[("/vla/action", "/dry/action"), ("/vla/instruction", "/dry/out")],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestGoalSearch(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("goal_search_test")
        self.actions: list[VLAAction] = []
        self.dry_actions: list[VLAAction] = []
        self.instructions: list[VLAInstruction] = []
        create = self.node.create_subscription
        create(VLAAction, "/vla/action", self.actions.append, action_qos(10))
        create(VLAAction, "/dry/action", self.dry_actions.append, action_qos(10))
        create(VLAInstruction, "/vla/instruction", self.instructions.append, instruction_qos(10))
        self.goal_pub = self.node.create_publisher(VLAInstruction, "/vla/goal", instruction_qos(10))
        self.check_pub = self.node.create_publisher(
            VLATaskStatus, "/vla/task_status", status_qos(10)
        )

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _send(self, done, *, seen: bool, success: bool = False, task_id: str = "a") -> bool:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not done():
            self.goal_pub.publish(VLAInstruction(text="blue chair", task_id="a"))
            self.check_pub.publish(
                VLATaskStatus(
                    instruction="blue chair",
                    task_id=task_id,
                    success=success,
                    metadata_json=json.dumps({"seen": seen}),
                )
            )
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return done()

    def _spin(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def test_turn_then_drive_then_stop(self) -> None:
        self.assertTrue(self._send(lambda: len(self.actions) >= 5, seen=False))
        self.assertEqual(self.actions[-1].action_space, "base_twist")
        self.assertEqual(list(self.actions[-1].names), ["linear_x", "angular_z"])
        self.assertEqual(self.actions[-1].data[0], 0.0)
        self.assertGreater(self.actions[-1].data[1], 0.0)
        self.assertEqual(self.instructions, [])
        self.assertEqual(self.dry_actions, [])

        # A check of another task changes nothing.
        before = len(self.actions)
        self._send(lambda: len(self.actions) >= before + 5, seen=True, task_id="old")
        self.assertEqual(self.instructions, [])

        self.assertTrue(self._send(lambda: len(self.instructions) >= 5, seen=True))
        self.assertEqual(self.instructions[-1].text, "blue chair")
        turned = len(self.actions)
        self.assertTrue(self._send(lambda: len(self.instructions) >= 15, seen=True))
        self.assertEqual(len(self.actions), turned)

        until = time.monotonic() + 0.5
        self._send(lambda: time.monotonic() > until, seen=True, success=True)
        self._spin(0.3)
        handed_on = len(self.instructions)
        until = time.monotonic() + 0.5
        self._send(lambda: time.monotonic() > until, seen=True, success=True)
        self.assertEqual(len(self.instructions), handed_on)
