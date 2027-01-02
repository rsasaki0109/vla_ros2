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
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Twist
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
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
            Node(
                package="vla_ros2",
                executable="vla_obstacle_stop_node",
                name="floor_stop",
                parameters=[
                    {
                        "robot_radius_m": 0.2,
                        "odom_topic": "/odom",
                        "floor_scan_topic": "/floor_scan",
                        "floor_scanner_pose": [0.1, 0.0, 0.4, 0.0, 0.5],
                        "input_topic": "/floor/cmd_vel_raw",
                        "cmd_vel_topic": "/floor/cmd_vel",
                        "status_topic": "/floor/status",
                        "floor_points_topic": "/floor/points",
                    }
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

    def test_stops_where_the_floor_ends(self) -> None:
        states: list[dict[str, object]] = []
        out: list[Twist] = []
        self.node.create_subscription(
            String, "/floor/status", lambda m: states.append(json.loads(m.data)), status_qos(10)
        )
        self.node.create_subscription(Twist, "/floor/cmd_vel", out.append, 10)
        commands = self.node.create_publisher(Twist, "/floor/cmd_vel_raw", 10)
        floor_pub = self.node.create_publisher(LaserScan, "/floor_scan", qos_profile_sensor_data)
        clouds: list[PointCloud2] = []
        self.node.create_subscription(
            PointCloud2, "/floor/points", clouds.append, qos_profile_sensor_data
        )
        scan = LaserScan(range_min=0.1, range_max=8.0, angle_min=-math.pi)
        scan.angle_increment = math.pi / 90
        scan.ranges = [5.0] * 181
        floor = LaserScan(range_min=0.1, range_max=5.0, angle_min=-1.0, angle_increment=0.02)
        command = Twist()
        command.linear.x, command.angular.z = 0.3, 0.1
        x = 0.0

        def until(state: str, *, floor_ends: float | None) -> Twist:
            states.clear()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and [s["state"] for s in states[-3:]] != [state] * 3:
                odom = Odometry()
                odom.header.frame_id = "map_of_odom"
                odom.pose.pose.position.x = x
                odom.pose.pose.orientation.w = 1.0
                stamp = self.node.get_clock().now().to_msg()
                scan.header.stamp = floor.header.stamp = odom.header.stamp = stamp
                self.odom_pub.publish(odom)
                self.scan_pub.publish(scan)
                if floor_ends is not None:
                    line = x + 0.1 + 0.4 / math.tan(0.5)
                    down = [math.cos(-1.0 + 0.02 * i) * math.sin(0.5) for i in range(101)]
                    floor.ranges = [0.4 / d if line < floor_ends else math.inf for d in down]
                    floor_pub.publish(floor)
                commands.publish(command)
                rclpy.spin_once(self.node, timeout_sec=0.05)
            self.assertEqual([s["state"] for s in states[-3:]], [state] * 3)
            return out[-1]

        stopped = until("no_floor_scan", floor_ends=None)
        self.assertEqual((stopped.linear.x, stopped.angular.z), (0.0, 0.0))
        self.assertAlmostEqual(until("clear", floor_ends=0.8).linear.x, 0.3)
        # The scanner sees past the edge from here on; the robot has to remember it.
        x = 0.1
        until("clear", floor_ends=0.8)
        self.assertGreater(states[-1]["drop_points"], 3)
        # Nav2 gets them too, below the floor.
        cloud = clouds[-1]
        self.assertEqual(cloud.header.frame_id, "map_of_odom")
        points = np.frombuffer(bytes(cloud.data), "<f4").reshape(cloud.width, 3)
        drops = points[points[:, 2] < -0.01]
        self.assertEqual(len(drops), states[-1]["drop_points"])
        self.assertTrue(np.all((drops[:, 0] > 0.8) & (drops[:, 0] < 1.0)))
        x = 0.7
        stopped = until("blocked", floor_ends=0.8)
        self.assertEqual(stopped.linear.x, 0.0)
        self.assertAlmostEqual(stopped.angular.z, 0.1)  # may turn away
