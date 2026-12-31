"""Launch test: vla_obstacle_stop_node passes commands on, stops for obstacles and without scans."""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from pathlib import Path

import launch
import launch_testing.actions
import pytest
import rclpy
from geometry_msgs.msg import Twist
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from vla_ros2_ros.qos import status_qos

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(p for p in (_REPO_SRC, os.environ.get("PYTHONPATH", "")) if p)
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_obstacle_stop_node",
                parameters=[
                    {"robot_radius_m": 0.2, "scan_timeout_sec": 0.4, "odom_topic": "/odom"}
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestObstacleStop(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("obstacle_stop_test")
        self.out: list[Twist] = []
        self.states: list[str] = []
        self.moving: list[int | None] = []
        self.node.create_subscription(Twist, "/cmd_vel", self.out.append, 10)
        self.node.create_subscription(
            String,
            "/vla/obstacle_stop",
            self._status_cb,
            status_qos(10),
        )
        self.command_pub = self.node.create_publisher(Twist, "/cmd_vel_raw", 10)
        self.odom_pub = self.node.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.node.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _status_cb(self, msg: String) -> None:
        status = json.loads(msg.data)
        self.states.append(status["state"])
        self.moving.append(status["moving_points"])

    def _until(
        self,
        state: str,
        *,
        ahead: float | None,
        x: float = 0.3,
        commands: bool = True,
        half_view: float = math.pi,
    ) -> Twist:
        """Send until the node reports the state three times; returns the last command it sent.

        ``ahead``: metres to a wall in front, or None for no scans.
        """

        command = Twist()
        command.linear.x, command.angular.z = x, 0.1
        scan = LaserScan(range_min=0.1, range_max=8.0, angle_min=-half_view)
        scan.angle_increment = 2 * half_view / 180
        self.states.clear()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and self.states[-3:] != [state] * 3:
            if commands:
                self.command_pub.publish(command)
            if ahead is not None:
                angles = [scan.angle_min + i * scan.angle_increment for i in range(181)]
                scan.ranges = [ahead / math.cos(a) if abs(a) < 0.5 else math.inf for a in angles]
                self.scan_pub.publish(scan)
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if not commands and state in self.states:
                break
        self.assertIn(state, self.states)
        return self.out[-1]

    def test_stops_when_it_must(self) -> None:
        # Without a scan the robot must not move, not even turn.
        out = self._until("no_scan", ahead=None)
        self.assertEqual((out.linear.x, out.angular.z), (0.0, 0.0))

        out = self._until("clear", ahead=5.0)
        self.assertAlmostEqual(out.linear.x, 0.3)
        self.assertAlmostEqual(out.angular.z, 0.1)

        out = self._until("slowing", ahead=0.4)
        self.assertTrue(0.0 < out.linear.x < 0.3)

        out = self._until("blocked", ahead=0.28)
        self.assertEqual(out.linear.x, 0.0)
        self.assertAlmostEqual(out.angular.z, 0.1)  # may turn away
        self.assertLess(self._until("clear", ahead=0.28, x=-0.2).linear.x, 0.0)

        # A scanner that only looks ahead does not see what is behind.
        out = self._until("not_in_view", ahead=5.0, x=-0.2, half_view=1.5)
        self.assertEqual(out.linear.x, 0.0)

        out = self._until("no_scan", ahead=None)
        self.assertEqual((out.linear.x, out.angular.z), (0.0, 0.0))

        self._until("clear", ahead=5.0)
        out = self._until("no_command", ahead=5.0, commands=False)
        self.assertEqual((out.linear.x, out.angular.z), (0.0, 0.0))

    def test_keeps_further_away_from_what_moves(self) -> None:
        self._until("clear", ahead=0.9)
        self.assertIsNone(self.moving[-1])  # no odometry yet

        command = Twist()
        command.linear.x = 0.3
        scan = LaserScan(range_min=0.1, range_max=8.0, angle_min=-math.pi)
        scan.angle_increment = math.pi / 90
        angles = [scan.angle_min + i * scan.angle_increment for i in range(181)]
        self.states.clear()
        start = time.monotonic()
        # A wall comes to 0.9 m again and again, where a still one does not matter.
        while time.monotonic() < start + 15 and "slowing" not in self.states:
            ahead = 1.9 - (time.monotonic() - start) % 1.0
            scan.ranges = [ahead / math.cos(a) if abs(a) < 0.5 else math.inf for a in angles]
            odom = Odometry()
            odom.pose.pose.orientation.w = 1.0
            scan.header.stamp = odom.header.stamp = self.node.get_clock().now().to_msg()
            self.odom_pub.publish(odom)
            self.scan_pub.publish(scan)
            self.command_pub.publish(command)
            rclpy.spin_once(self.node, timeout_sec=0.05)
        self.assertIn("slowing", self.states)
        self.assertGreater(self.moving[-1], 0)
