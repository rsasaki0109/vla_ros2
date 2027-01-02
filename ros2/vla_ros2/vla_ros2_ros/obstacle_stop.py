"""Sits between a velocity source and the robot, and stops it in front of what the laser sees.

    vla_controller_bridge_node -> input_topic -> [this node + LaserScan] -> cmd_vel_topic -> robot

It passes the Twist on, slower or with no linear part when something is in the way, and sends zero
when the scans or the commands stop. With ``odom_topic`` it also keeps further away from what moves,
such as people, because it may come nearer while the robot brakes.

With ``floor_scan_topic``, from a second scanner that is tilted towards the floor ahead, it also
stops before a step down or a hole. This needs ``odom_topic``. What it knows of them goes to
``floor_points_topic``, so that Nav2 can plan around them.

This is an aid, not a certified safety function: a planar scanner sees only what crosses its plane,
not a table top above it.
"""

from __future__ import annotations

import json
import math
from time import monotonic
from typing import Any

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Header, String

from vla_ros2.detour import PoseHistory
from vla_ros2.floor_drop import FloorDrops, FloorScanner
from vla_ros2.obstacle_stop import (
    MovingPoints,
    ObstacleStop,
    ObstacleStopConfig,
    Points,
    scan_points,
)
from vla_ros2_ros.converters import odometry_to_pose, points_to_cloud
from vla_ros2_ros.qos import status_qos
from vla_ros2_ros.spin import spin_node


class ObstacleStopNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_obstacle_stop_node")
        self.declare_parameter("input_topic", "/cmd_vel_raw")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("status_topic", "/vla/obstacle_stop")
        self.declare_parameter("robot_radius_m", 0.0)  # required
        self.declare_parameter("margin_m", 0.08)
        self.declare_parameter("deceleration", 0.5)
        self.declare_parameter("reaction_sec", 0.3)
        # Odometry on the same clock as the scans. Without it (empty), everything counts as still.
        self.declare_parameter("odom_topic", "")
        self.declare_parameter("moving_speed", 1.0)
        # Where the scanner is on the robot: x, y (metres), yaw (radians).
        self.declare_parameter("scanner_pose", [0.0, 0.0, 0.0])
        # Nearer than this it sees the robot itself. 0: only the range_min of the scan.
        self.declare_parameter("min_range_m", 0.0)
        # Empty: the robot does not notice where the floor ends.
        self.declare_parameter("floor_scan_topic", "")
        # Where that scanner is: x, y, height (metres), yaw, and how far it is tilted downwards
        # (radians). Required with floor_scan_topic.
        self.declare_parameter("floor_scanner_pose", [0.0, 0.0, 0.0, 0.0, 0.0])
        self.declare_parameter("max_drop_m", 0.05)  # that the robot can drive down
        # The floor that it sees (z = 0) and the drops that it remembers (z = -max_drop_m).
        self.declare_parameter("floor_points_topic", "/vla/floor_points")
        self.declare_parameter("scan_timeout_sec", 0.5)
        self.declare_parameter("command_timeout_sec", 0.6)
        self.declare_parameter("publish_hz", 20.0)

        def value(name: str) -> Any:
            return self.get_parameter(name).value

        self._stop = ObstacleStop(
            ObstacleStopConfig(
                robot_radius_m=float(value("robot_radius_m")),
                margin_m=float(value("margin_m")),
                deceleration=float(value("deceleration")),
                reaction_sec=float(value("reaction_sec")),
                moving_speed=float(value("moving_speed")),
            )
        )
        x, y, yaw = (float(v) for v in value("scanner_pose"))
        self._mount = (x, y, yaw)
        self._min_range = float(value("min_range_m"))
        self._scan_timeout = float(value("scan_timeout_sec"))
        self._command_timeout = float(value("command_timeout_sec"))

        floor_topic = str(value("floor_scan_topic"))
        self._drops: FloorDrops | None = None
        if floor_topic:
            if not str(value("odom_topic")):
                raise ValueError("floor_scan_topic needs odom_topic")
            scanner = FloorScanner(*(float(v) for v in value("floor_scanner_pose")))
            self._drops = FloorDrops(scanner, max_drop_m=float(value("max_drop_m")))
            self._cloud_pub = self.create_publisher(
                PointCloud2, str(value("floor_points_topic")), qos_profile_sensor_data
            )
        self._floor_at = -math.inf
        self._frame = "odom"

        self._poses = PoseHistory()
        self._finder = MovingPoints()
        self._moving: Points | None = None  # None: unknown
        self._points: Points | None = None
        self._seen = (0.0, 0.0)  # first and last angle of the scan, on the robot
        self._scan_at = 0.0
        self._command: Twist | None = None  # None: the robot was told to stop
        self._command_at = 0.0
        self._drop_points = 0
        self._state = ""

        self.create_subscription(
            LaserScan, str(value("scan_topic")), self._scan_cb, qos_profile_sensor_data
        )
        if floor_topic:
            self.create_subscription(
                LaserScan, floor_topic, self._floor_cb, qos_profile_sensor_data
            )
        if str(value("odom_topic")):
            self.create_subscription(
                Odometry,
                str(value("odom_topic")),
                self._odom_cb,
                qos_profile_sensor_data,
            )
        self.create_subscription(Twist, str(value("input_topic")), self._command_cb, 10)
        self._cmd_vel_pub = self.create_publisher(Twist, str(value("cmd_vel_topic")), 10)
        self._status_pub = self.create_publisher(String, str(value("status_topic")), status_qos(10))
        self.create_timer(1.0 / max(1.0, float(value("publish_hz"))), self._tick)
        self.get_logger().info("vla_obstacle_stop_node ready")

    def _odom_cb(self, msg: Odometry) -> None:
        self._poses.add(odometry_to_pose(msg))
        self._frame = msg.header.frame_id or self._frame

    def _scan_cb(self, msg: LaserScan) -> None:
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        # Infinite means that nothing is there. A scan without any valid value is a broken one.
        if not ((ranges >= msg.range_min) & ~np.isnan(ranges)).any():
            return
        self._points = scan_points(
            ranges,
            msg.angle_min,
            msg.angle_increment,
            max(msg.range_min, self._min_range),
            msg.range_max,
            self._mount,
        )
        self._moving = self._find_moving(msg, ranges, self._points)
        ends = (msg.angle_min, msg.angle_min + msg.angle_increment * (len(ranges) - 1))
        self._seen = (min(ends) + self._mount[2], max(ends) + self._mount[2])
        self._scan_at = monotonic()

    def _floor_cb(self, msg: LaserScan) -> None:
        pose = self._poses.at(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if self._drops is None or pose is None:
            return
        self._drops.update(
            pose,
            np.asarray(msg.ranges, dtype=np.float64),
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
        )
        self._floor_at = monotonic()
        header = Header(stamp=msg.header.stamp, frame_id=self._frame)
        self._cloud_pub.publish(points_to_cloud(self._drops.cloud(), header))

    def _find_moving(self, msg: LaserScan, ranges: np.ndarray, points: Points) -> Points | None:
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = self._poses.at(stamp)
        if pose is None:
            return None
        at, turned = complex(pose.x, pose.y), np.exp(1j * pose.yaw)
        scanner = at + complex(*self._mount[:2]) * turned
        moving = self._finder.update(
            stamp,
            ranges,
            msg.angle_min,
            msg.angle_increment,
            (scanner.real, scanner.imag, pose.yaw + self._mount[2]),
            points * turned + at,
        )
        return points[moving]

    def _command_cb(self, msg: Twist) -> None:
        self._command = msg
        self._command_at = monotonic()

    def _tick(self) -> None:
        command = self._command
        if command is None:
            return
        now = monotonic()
        if now - self._command_at > self._command_timeout:
            self._command = None
            self._cmd_vel_pub.publish(Twist())
            self._report("no_command", math.inf)
            return
        if self._points is None or now - self._scan_at > self._scan_timeout:
            self._cmd_vel_pub.publish(Twist())
            self._report("no_scan", math.inf)
            return
        points = self._points
        if self._drops is not None:
            pose = self._poses.last
            if pose is None or now - self._floor_at > self._scan_timeout:
                self._cmd_vel_pub.publish(Twist())
                self._report("no_floor_scan", math.inf)
                return
            drops = self._drops.points(pose)
            self._drop_points = len(drops)
            points = np.concatenate([points, drops])
        x, y, yaw_rate = command.linear.x, command.linear.y, command.angular.z
        out = Twist()
        out.angular.z = yaw_rate
        speed = math.hypot(x, y)
        if speed > 0 and not self._sees(math.atan2(y, x)):
            self._cmd_vel_pub.publish(out)
            self._report("not_in_view", math.inf)
            return
        limited = self._stop.limit(points, x, y, yaw_rate, self._moving)
        out.linear.x, out.linear.y = limited.linear_x, limited.linear_y
        self._cmd_vel_pub.publish(out)
        left = math.hypot(limited.linear_x, limited.linear_y)
        state = "clear" if left >= speed - 1e-6 else "slowing" if left > 0 else "blocked"
        self._report(state, limited.free_m)

    def _sees(self, direction: float) -> bool:
        """Whether the scan covers what is ahead when driving in this direction."""

        first, last = self._seen
        return (direction - first) % (2 * math.pi) <= last - first + 0.02

    def _report(self, state: str, free_m: float) -> None:
        if state != self._state:
            log = self.get_logger()
            text = f"{self._state or 'start'} -> {state}"
            if state in {"no_scan", "no_floor_scan", "not_in_view", "blocked"}:
                log.warning(text)
            else:
                log.info(text)
            self._state = state
        status = {
            "state": state,
            "free_m": None if math.isinf(free_m) else round(free_m, 2),
            # How many scan points move; null without odometry.
            "moving_points": None if self._moving is None else len(self._moving),
            # In how many places nearby the floor is missing; null without floor_scan_topic.
            "drop_points": None if self._drops is None else self._drop_points,
        }
        self._status_pub.publish(String(data=json.dumps(status)))


def main(args: list[str] | None = None) -> None:
    spin_node(ObstacleStopNode, args)


if __name__ == "__main__":
    main()
