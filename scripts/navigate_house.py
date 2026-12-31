#!/usr/bin/env python3
"""Send one instruction to the robot in the simulated house and report whether it arrived.

``run_navigation_demo.sh`` starts everything this needs. The instruction is repeated until
``vla_arrival_node`` sees that the robot has arrived; without it the runtime node stops, because the
model never does.
"""

from __future__ import annotations

import argparse
import json
from math import atan2, hypot
from pathlib import Path
from time import monotonic
from typing import Any

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction, VLAStatus, VLATaskStatus
from vla_ros2_ros.qos import action_qos, instruction_qos, status_qos

PREFIX = "/house"
# Where the objects are, only to check the result; the robot does not get this.
GOALS = {
    "refrigerator": [(8.70, -1.03)],
    "blue chair": [(7.12, 0.21), (6.26, 0.22)],
    "wooden door": [(6.00, -5.55)],
}


class Navigator(Node):
    def __init__(self, instruction: str) -> None:
        super().__init__("house_navigator")
        self.instruction = instruction
        self.instruction_pub = self.create_publisher(
            String, f"{PREFIX}/instruction", instruction_qos(1)
        )
        self.create_subscription(Odometry, f"{PREFIX}/odom", self._odom_cb, 10)
        self.create_subscription(VLAAction, f"{PREFIX}/action", self._action_cb, action_qos(10))
        self.create_subscription(VLAStatus, f"{PREFIX}/status", self._status_cb, status_qos(10))
        self.create_subscription(
            VLATaskStatus, f"{PREFIX}/task_status", self._task_status_cb, status_qos(10)
        )
        self.create_timer(0.2, self._send)
        self.status: VLAStatus | None = None
        self.path: list[tuple[float, float, float, float]] = []  # sim time, x, y, yaw
        self.plans: list[tuple[float, list[list[float]]]] = []  # sim time, waypoints
        self.checks: list[dict[str, Any]] = []  # of vla_arrival_node
        self.stopped = False
        self.first_action_at: float | None = None

    def _send(self) -> None:
        if not self.stopped:
            self.instruction_pub.publish(String(data=self.instruction))

    def _status_cb(self, msg: VLAStatus) -> None:
        self.status = msg

    def _task_status_cb(self, msg: VLATaskStatus) -> None:
        if msg.instruction != self.instruction:
            return
        self.stopped = self.stopped or msg.success
        if self.path:
            check = {"time": self.path[-1][0], "score": msg.confidence, "phase": msg.answer_text}
            self.checks.append({**check, **json.loads(msg.metadata_json)})

    def _action_cb(self, msg: VLAAction) -> None:
        self.first_action_at = self.first_action_at or monotonic()
        if self.path:
            waypoints = json.loads(msg.metadata_json).get("waypoints_m", [])
            self.plans.append((self.path[-1][0], waypoints))

    def _odom_cb(self, msg: Odometry) -> None:
        # Gazebo's odometry publisher reports the pose in the coordinates of the house.
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.path.append((stamp, p.x, p.y, 2 * atan2(q.z, q.w)))


def distance(
    goals: list[tuple[float, float]] | None, pose: tuple[float, float, float, float]
) -> float | None:
    """From the robot to the middle of the object; its front is up to half a metre nearer."""

    if goals is None:
        return None
    return round(min(hypot(x - pose[1], y - pose[2]) for x, y in goals), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instruction", nargs="?", default="refrigerator")
    parser.add_argument(
        "--goal", type=float, nargs=2, metavar=("X", "Y"), help="where it is, to check the result"
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds of driving")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--save", type=Path, help="save the run for record_navigation.py")
    args = parser.parse_args()
    goals = [tuple(args.goal)] if args.goal else GOALS.get(args.instruction)

    rclpy.init()
    node = Navigator(args.instruction)
    started = monotonic()
    stop_at: float | None = None
    try:
        while stop_at is None or monotonic() < stop_at:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = monotonic()
            if node.first_action_at is None:
                if now - started > args.startup_timeout:
                    text = node.status.status_text if node.status else "no status received"
                    raise TimeoutError(f"no action on {PREFIX}/action; runtime: {text}")
            elif stop_at is None and (node.stopped or now - node.first_action_at > args.timeout):
                stop_at = now + 2.0  # let the robot come to rest
        driven = sum(
            hypot(b[1] - a[1], b[2] - a[2])
            for a, b in zip(node.path[:-1], node.path[1:], strict=True)
        )
        result = {
            "instruction": args.instruction,
            "stopped": node.stopped,
            "start_distance_m": distance(goals, node.path[0]),
            "final_distance_m": distance(goals, node.path[-1]),
            "driven_m": round(driven, 2),
            "seconds": round((stop_at or 0) - 2.0 - (node.first_action_at or 0), 1),
            "actions": len(node.plans),
            "avg_latency_ms": round(node.status.avg_latency_ms) if node.status else None,
        }
        print(json.dumps(result), flush=True)
        if args.save:
            args.save.write_text(
                json.dumps(
                    {**result, "path": node.path, "plans": node.plans, "checks": node.checks}
                ),
                encoding="utf-8",
            )
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
