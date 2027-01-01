#!/usr/bin/env python3
"""Watch the robot in the simulated house and report whether it reached its goals.

``run_navigation_demo.sh`` starts everything this needs. ``vla_task_sequencer_node`` sends one goal
after another; this script only watches, and compares with where the objects really are.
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
from vla_ros2_ros.qos import action_qos, status_qos

PREFIX = "/house"
# Where the objects are, only to check the result; the robot does not get this.
GOALS = {
    "house": {
        "refrigerator": [(8.70, -1.03)],
        "blue chair": [(7.12, 0.21), (6.26, 0.22), (6.07, 1.68), (7.0, 1.67), (-8.27, 1.92)],
        "wooden door": [(6.00, -5.55)],
        # Not in sight from where the robot starts.
        "blue ball": [(3.3, 4.2), (-6.9, -4.2)],
        "bed": [(-6.2, 2.0)],
        "orange chair": [(-8.3, -4.5), (-1.4, 4.1), (-0.6, 4.1), (0.3, 4.1)],
    },
    "bookstore": {
        "stool": [(x, y) for x in (4.65, 6.64) for y in (-0.21, -1.62, -3.25, -4.68)]
        + [(x, y) for x in (-4.6, -6.11) for y in (5.02, 3.28, 1.82, 0.2)],
        "glass door": [(-2.49, 7.22)],
    },
    "hospital": {
        "wheelchair": [(-5.46, 1.24)],
        "blue chair": [(x, y) for x in (-7.9, -6.35, -4.85) for y in (6.48, 8.02)]
        + [(x, y) for x in (5.18, 6.77, 8.19) for y in (6.6, 8.15)],
    },
}
REST_SEC = 2.0  # to let the robot come to rest at the last goal


class Watcher(Node):
    def __init__(self) -> None:
        super().__init__("house_watcher")
        self.create_subscription(Odometry, f"{PREFIX}/odom", self._odom_cb, 10)
        self.create_subscription(VLAAction, f"{PREFIX}/action", self._action_cb, action_qos(10))
        self.create_subscription(VLAStatus, f"{PREFIX}/status", self._status_cb, status_qos(10))
        self.create_subscription(
            VLATaskStatus, f"{PREFIX}/task_status", self._check_cb, status_qos(10)
        )
        self.create_subscription(String, f"{PREFIX}/search_status", self._search_cb, status_qos(10))
        self.create_subscription(String, f"{PREFIX}/detour", self._detour_cb, status_qos(10))
        self.create_subscription(
            String, f"{PREFIX}/obstacle_stop", self._obstacle_cb, status_qos(10)
        )
        self.status: VLAStatus | None = None
        self.obstacles: list[dict[str, Any]] = []  # changes of vla_obstacle_stop_node
        self.detours: list[dict[str, Any]] = []  # changes of vla_detour_node
        self.path: list[tuple[float, float, float, float]] = []  # sim time, x, y, yaw
        self.plans: list[tuple[float, list[list[float]]]] = []  # sim time, waypoints
        self.checks: list[dict[str, Any]] = []  # of vla_arrival_node
        self.states: list[dict[str, Any]] = []  # changes of vla_goal_search_node
        self.arrivals: dict[str, tuple[float, float, float, float]] = {}  # task_id -> pose
        self.first_check_at: float | None = None

    def _status_cb(self, msg: VLAStatus) -> None:
        self.status = msg

    def _check_cb(self, msg: VLATaskStatus) -> None:
        self.first_check_at = self.first_check_at or monotonic()
        if not self.path:
            return
        if msg.success:
            self.arrivals.setdefault(msg.task_id, self.path[-1])
        check = {"time": self.path[-1][0], "goal": msg.instruction, "score": msg.confidence}
        self.checks.append({**check, "phase": msg.answer_text, **json.loads(msg.metadata_json)})

    def _search_cb(self, msg: String) -> None:
        state = json.loads(msg.data)
        if self.path and (not self.states or {**self.states[-1], **state} != self.states[-1]):
            self.states.append({"time": self.path[-1][0], **state})

    def _detour_cb(self, msg: String) -> None:
        state = json.loads(msg.data)
        if self.path and (not self.detours or state["state"] != self.detours[-1]["state"]):
            self.detours.append({"time": self.path[-1][0], **state})

    def _obstacle_cb(self, msg: String) -> None:
        state = json.loads(msg.data)
        if self.path and (not self.obstacles or state["state"] != self.obstacles[-1]["state"]):
            self.obstacles.append({"time": self.path[-1][0], **state})

    def _action_cb(self, msg: VLAAction) -> None:
        waypoints = json.loads(msg.metadata_json).get("waypoints_m")
        if self.path and waypoints:
            self.plans.append((self.path[-1][0], waypoints))

    def _odom_cb(self, msg: Odometry) -> None:
        # Gazebo's odometry publisher reports the pose in the coordinates of the house.
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.path.append((stamp, p.x, p.y, 2 * atan2(q.z, q.w)))


def distance(
    objects: dict[str, list[tuple[float, float]]],
    goal: str,
    pose: tuple[float, float, float, float],
) -> float | None:
    """From the robot to the middle of the object; its front is up to half a metre nearer."""

    if goal not in objects:
        return None
    return round(min(hypot(x - pose[1], y - pose[2]) for x, y in objects[goal]), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("goals", nargs="+")
    parser.add_argument("--world", choices=GOALS, default="house")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds for each goal")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--save", type=Path, help="save the run for record_navigation.py")
    args = parser.parse_args()

    rclpy.init()
    node = Watcher()
    started = monotonic()
    arrived_at = started
    done = 0
    try:
        while done < len(args.goals):
            rclpy.spin_once(node, timeout_sec=0.05)
            now = monotonic()
            if node.first_check_at is None:
                if now - started > args.startup_timeout:
                    raise TimeoutError(f"no check on {PREFIX}/task_status")
                arrived_at = now
            elif len(node.arrivals) > done:
                done, arrived_at = len(node.arrivals), now
            elif now - arrived_at > args.timeout:
                break
        rest_until = monotonic() + REST_SEC
        while monotonic() < rest_until:
            rclpy.spin_once(node, timeout_sec=0.05)
        poses = list(node.arrivals.values())
        result = {
            "goals": args.goals,
            "arrived": done,
            "distances_m": [
                distance(GOALS[args.world], goal, pose)
                for goal, pose in zip(args.goals, poses, strict=False)
            ],
            "detours": sum(d["state"] == "detour" for d in node.detours),
            "driven_m": round(
                sum(
                    hypot(b[1] - a[1], b[2] - a[2])
                    for a, b in zip(node.path[:-1], node.path[1:], strict=True)
                ),
                2,
            ),
            "seconds": round(node.path[-1][0] - node.checks[0]["time"]) if node.checks else None,
            "avg_latency_ms": round(node.status.avg_latency_ms) if node.status else None,
        }
        print(json.dumps(result), flush=True)
        if args.save:
            record = {
                "path": node.path,
                "plans": node.plans,
                "checks": node.checks,
                "states": node.states,
                "detour_states": node.detours,
                "obstacle_states": node.obstacles,
            }
            args.save.write_text(json.dumps({**result, **record}), encoding="utf-8")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
