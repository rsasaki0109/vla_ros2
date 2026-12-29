"""Launch test: vla_servo_bridge_node repeats, limits and stops; disabled it only previews."""

from __future__ import annotations

import math
import time
import unittest
from collections.abc import Callable

import launch
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from geometry_msgs.msg import TwistStamped
from launch_ros.actions import Node
from vla_ros2_msgs.msg import VLAAction
from vla_ros2_ros.qos import action_qos

_TIMEOUT_SEC = 0.5


def _bridge(name: str, enabled: bool) -> Node:
    return Node(
        package="vla_ros2",
        executable="vla_servo_bridge_node",
        name=f"servo_bridge_{name}",
        parameters=[
            {
                "action_topic": "/servo_test/action",
                "servo_topic": f"/servo_test/{name}/servo",
                "preview_topic": f"/servo_test/{name}/preview",
                "enable_actuation": enabled,
                "action_timeout_sec": _TIMEOUT_SEC,
            }
        ],
    )


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    return launch.LaunchDescription(
        [_bridge("on", True), _bridge("off", False), launch_testing.actions.ReadyToTest()]
    )


class TestServoBridge(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("servo_bridge_probe")
        self.servo: list[tuple[float, TwistStamped]] = []
        self.preview: list[tuple[float, TwistStamped]] = []
        for topic, rows in (("on/servo", self.servo), ("off/preview", self.preview)):
            self.node.create_subscription(
                TwistStamped,
                f"/servo_test/{topic}",
                lambda msg, rows=rows: rows.append((time.monotonic(), msg)),
                50,
            )
        self.publisher = self.node.create_publisher(VLAAction, "/servo_test/action", action_qos(10))

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _spin(self, seconds: float, until: Callable[[], bool] = lambda: False) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if until():
                return True
        return False

    def _send(self, x: float, metadata_json: str = "") -> float:
        self.publisher.publish(
            VLAAction(
                action_space="eef_delta",
                frame_id="base_link",
                dt=0.2,
                data=[x],
                names=["x"],
                metadata_json=metadata_json,
            )
        )
        return time.monotonic()

    def test_repeat_limit_stop(self) -> None:
        ready = self._spin(
            20.0,
            until=lambda: (
                self.publisher.get_subscription_count() == 2
                and self.node.count_publishers("/servo_test/on/servo") == 1
                and self.node.count_publishers("/servo_test/off/preview") == 1
            ),
        )
        assert ready, "the bridges did not come up"
        self._spin(0.5)
        assert not self.servo and not self.preview, "nothing may be sent before an action"
        assert self.node.count_publishers("/servo_test/off/servo") == 0

        # 5 Hz actions, as a policy would send them: 0.002 m in 0.2 s is 0.01 m/s.
        for _ in range(5):
            last_action = self._send(0.002)
            self._spin(0.2)
        assert all(math.isclose(m.twist.linear.x, 0.01, rel_tol=1e-4) for _, m in self.servo)
        gaps = [b[0] - a[0] for a, b in zip(self.servo, self.servo[1:], strict=False)]
        assert len(self.servo) > 25 and max(gaps) < 0.1, "Servo would time out between actions"
        assert self.servo[-1][1].header.frame_id == "base_link"
        assert self.preview[-1][1].twist.linear.x == self.servo[-1][1].twist.linear.x

        # Actions stop: zeros after the timeout, then silence.
        self._spin(_TIMEOUT_SEC + 0.6)
        zeros = [at for at, m in self.servo if m.twist.linear.x == 0.0]
        assert len(zeros) == 10
        assert _TIMEOUT_SEC - 0.05 <= zeros[0] - last_action < _TIMEOUT_SEC + 0.2
        assert self.servo[-1][0] == zeros[-1]

        self._send(5.0)
        assert self._spin(2.0, until=lambda: self.servo[-1][1].twist.linear.x > 0)
        assert math.isclose(self.servo[-1][1].twist.linear.x, 0.05, rel_tol=1e-6)

        # A dry-run action stops the arm at once but is still previewed.
        self._send(0.002, '{"dry_run": true}')
        assert self._spin(0.3, until=lambda: self.servo[-1][1].twist.linear.x == 0.0)
        assert self._spin(
            0.3, until=lambda: math.isclose(self.preview[-1][1].twist.linear.x, 0.01, rel_tol=1e-4)
        )


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info: launch_testing.ProcInfoHandler) -> None:
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
