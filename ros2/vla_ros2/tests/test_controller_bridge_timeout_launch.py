"""Launch test: vla_controller_bridge_node stops /cmd_vel when actions stop."""

from __future__ import annotations

import os
import time
import unittest
from collections.abc import Callable
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from geometry_msgs.msg import Twist
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from vla_ros2_msgs.msg import VLAAction
from vla_ros2_ros.qos import action_qos

_REPO_SRC = Path(__file__).resolve().parents[3] / "src"
_TIMEOUT_SEC = 0.5


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(filter(None, (str(_REPO_SRC), os.environ.get("PYTHONPATH"))))
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_controller_bridge_node",
                parameters=[
                    {
                        "action_topic": "/bridge_timeout/action",
                        "cmd_vel_topic": "/bridge_timeout/cmd_vel",
                        "enable_actuation": True,
                        "publish_cmd_vel": True,
                        "cmd_vel_timeout_sec": _TIMEOUT_SEC,
                    }
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestBridgeTimeout(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("bridge_timeout_probe")
        self.received: list[tuple[float, float]] = []  # (arrival time, linear.x)
        self.node.create_subscription(
            Twist,
            "/bridge_timeout/cmd_vel",
            lambda msg: self.received.append((time.monotonic(), msg.linear.x)),
            10,
        )
        self.publisher = self.node.create_publisher(
            VLAAction, "/bridge_timeout/action", action_qos(10)
        )

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _spin(self, seconds: float, until: Callable[[], bool] = lambda: False) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if until():
                return True
        return False

    def _send(self) -> None:
        self.publisher.publish(VLAAction(action_space="eef_delta", data=[0.25], names=["x"]))

    def test_stops_once_and_resumes(self) -> None:
        discovered = self._spin(
            20.0,
            until=lambda: (
                self.publisher.get_subscription_count() > 0
                and self.node.count_publishers("/bridge_timeout/cmd_vel") > 0
            ),
        )
        assert discovered, "bridge did not come up"
        self._spin(1.0)
        assert not self.received, "nothing may be sent before the first action"

        for _ in range(8):  # 0.8 s of actions, longer than the timeout
            self._send()
            self._spin(0.1)
        assert len(self.received) == 8
        assert all(x == 0.25 for _, x in self.received), "stopped while actions were arriving"
        last_action = self.received[-1][0]

        self._spin(_TIMEOUT_SEC + 1.0)
        assert [x for _, x in self.received[8:]] == [0.0], "expected exactly one stop"
        assert self.received[8][0] - last_action >= _TIMEOUT_SEC - 0.1

        self._send()
        assert self._spin(2.0, until=lambda: self.received[-1][1] == 0.25), "did not resume"


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info: launch_testing.ProcInfoHandler) -> None:
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
