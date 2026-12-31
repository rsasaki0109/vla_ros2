"""Stands between whoever names a goal and ``vla_runtime_node``, and finds the goal first.

    goal_topic -> [turn until vla_arrival_node sees the goal] -> instruction_topic -> runtime

While it searches, the runtime gets no instruction and stays idle, and this node publishes turning
actions instead, unless ``dry_run`` is set (the default). Once the goal is in view it passes the
instruction on until the robot has arrived.
"""

from __future__ import annotations

import json
import math
from time import monotonic
from typing import Any

import numpy as np
from rclpy.node import Node
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction as VLAActionMsg
from vla_ros2_msgs.msg import VLAInstruction as VLAInstructionMsg
from vla_ros2_msgs.msg import VLATaskStatus as VLATaskStatusMsg

from vla_ros2.core.types import ActionSpec, VLAAction
from vla_ros2.goal_search import GoalSearch, GoalSearchConfig
from vla_ros2_ros.converters import action_to_msg
from vla_ros2_ros.qos import action_qos, instruction_qos, status_qos
from vla_ros2_ros.spin import spin_node


class GoalSearchNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_goal_search_node")
        self.declare_parameter("dry_run", True)
        self.declare_parameter("goal_topic", "/vla/goal")
        self.declare_parameter("instruction_topic", "/vla/instruction")
        self.declare_parameter("task_status_topic", "/vla/task_status")
        self.declare_parameter("action_topic", "/vla/action")
        self.declare_parameter("search_status_topic", "/vla/search_status")
        # rad/s; positive turns left. A turn between two checks must not skip the goal.
        self.declare_parameter("turn_rate", 0.4)
        self.declare_parameter("lost_sec", 5.0)
        self.declare_parameter("stale_goal_sec", 3.0)
        self.declare_parameter("publish_hz", 5.0)

        def value(name: str) -> Any:
            return self.get_parameter(name).value

        self._stale_goal_sec = float(value("stale_goal_sec"))
        self._dry_run = bool(value("dry_run"))
        turn_rate = float(value("turn_rate"))
        if turn_rate == 0.0:
            raise ValueError("turn_rate must not be 0")
        self._search = GoalSearch(
            GoalSearchConfig(
                full_turn_sec=2 * math.pi / abs(turn_rate), lost_sec=float(value("lost_sec"))
            )
        )
        self._turn = VLAAction(
            data=np.array([0.0, turn_rate], dtype=np.float32),
            spec=ActionSpec(
                action_space="base_twist",
                shape=(2,),
                names=("linear_x", "angular_z"),
                frame_id="base_link",
            ),
            metadata={"source": "vla_goal_search_node"},
        )
        self._goal: VLAInstructionMsg | None = None
        self._goal_at = 0.0

        self.create_subscription(
            VLAInstructionMsg, str(value("goal_topic")), self._goal_cb, instruction_qos(10)
        )
        self.create_subscription(
            VLATaskStatusMsg, str(value("task_status_topic")), self._check_cb, status_qos(10)
        )
        self._instruction_pub = self.create_publisher(
            VLAInstructionMsg, str(value("instruction_topic")), instruction_qos(10)
        )
        self._action_pub = self.create_publisher(
            VLAActionMsg, str(value("action_topic")), action_qos(10)
        )
        self._status_pub = self.create_publisher(
            String, str(value("search_status_topic")), status_qos(10)
        )
        self.create_timer(1.0 / max(1e-3, float(value("publish_hz"))), self._tick)
        self.get_logger().info(f"vla_goal_search_node ready: dry_run={self._dry_run}")

    def _goal_cb(self, msg: VLAInstructionMsg) -> None:
        current = self._goal
        if current is None or (msg.text, msg.task_id) != (current.text, current.task_id):
            self._search.reset()
        self._goal = msg
        self._goal_at = monotonic()

    def _check_cb(self, msg: VLATaskStatusMsg) -> None:
        goal = self._goal
        if goal is None or (msg.instruction, msg.task_id) != (goal.text.strip(), goal.task_id):
            return
        check = json.loads(msg.metadata_json or "{}")
        self._search.on_check(
            monotonic(),
            seen=bool(check.get("seen", False)),
            maybe=bool(check.get("maybe", False)),
            near=msg.last_check_success,
            arrived=msg.success,
        )

    def _tick(self) -> None:
        now = monotonic()
        if self._goal is None or now - self._goal_at > self._stale_goal_sec:
            return  # no goal any more: publish nothing, and the robot stops
        if self._search.turn(now) and not self._dry_run:
            self._action_pub.publish(
                action_to_msg(
                    self._turn,
                    stamp=self.get_clock().now().to_msg(),
                    model_name="goal_search",
                    adapter_name="GoalSearchNode",
                )
            )
        elif self._search.state == "driving":
            self._goal.header.stamp = self.get_clock().now().to_msg()
            self._instruction_pub.publish(self._goal)
        status = {
            "state": self._search.state,
            "goal": self._goal.text,
            "task_id": self._goal.task_id,
        }
        self._status_pub.publish(String(data=json.dumps(status)))


def main(args: list[str] | None = None) -> None:
    spin_node(GoalSearchNode, args)


if __name__ == "__main__":
    main()
