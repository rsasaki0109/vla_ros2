"""Lets Nav2 drive around an obstacle when the policy is stuck in front of it.

    policy_cmd_topic --+
                       +-> [this node] -> cmd_vel_topic -> vla_obstacle_stop_node -> robot
    nav_cmd_topic -----+

The policy drives as long as it gets on. When ``vla_obstacle_stop_node`` stops it and it stays
there, this node sends Nav2 to where ``vla_arrival_node`` last saw the goal, and passes on Nav2's
velocity instead.
It also sends Nav2 to where ``vla_goal_search_node`` wants to look around next.
With ``dry_run`` (the default) it only reports that the policy is stuck.
"""

from __future__ import annotations

import json
import math
from time import monotonic
from typing import Any

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAInstruction as VLAInstructionMsg
from vla_ros2_msgs.msg import VLATaskStatus as VLATaskStatusMsg

from vla_ros2.detour import HeldJudge, Pose, PoseHistory, StuckJudge, object_position, stand_off
from vla_ros2_ros.converters import odometry_to_pose
from vla_ros2_ros.qos import instruction_qos, status_qos
from vla_ros2_ros.spin import spin_node


class DetourNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_detour_node")
        self.declare_parameter("dry_run", True)
        self.declare_parameter("policy_cmd_topic", "/cmd_vel_policy")
        self.declare_parameter("nav_cmd_topic", "/cmd_vel_nav")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel_raw")
        self.declare_parameter("goal_topic", "/vla/goal")
        self.declare_parameter("task_status_topic", "/vla/task_status")
        self.declare_parameter("obstacle_status_topic", "/vla/obstacle_stop")
        self.declare_parameter("search_status_topic", "/vla/search_status")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("detour_status_topic", "/vla/detour")
        self.declare_parameter("navigate_action", "/navigate_to_pose")
        self.declare_parameter("stuck_sec", 4.0)
        # Nav2 drives to this far in front of where the goal was seen.
        self.declare_parameter("stand_off_m", 0.8)
        # First straight back by this much: right in front of an obstacle there is no room to turn
        # away. Each time that Nav2 fails it is that much more. The speed is in m/s.
        self.declare_parameter("back_off_m", 0.25)
        self.declare_parameter("back_off_speed", 0.1)
        self.declare_parameter("detour_timeout_sec", 60.0)
        # The policy is stuck, so when Nav2 fails, it tries again this often before giving up.
        self.declare_parameter("retries", 2)
        self.declare_parameter("stale_goal_sec", 3.0)

        def value(name: str) -> Any:
            return self.get_parameter(name).value

        self._dry_run = bool(value("dry_run"))
        self._stand_off_m = float(value("stand_off_m"))
        self._back_off_m = float(value("back_off_m"))
        self._back_off_speed = float(value("back_off_speed"))
        self._timeout = float(value("detour_timeout_sec"))
        self._retries = int(value("retries"))
        self._failures = 0  # of the present detour
        self._stale_goal_sec = float(value("stale_goal_sec"))
        self._stuck = StuckJudge(float(value("stuck_sec")))
        self._poses = PoseHistory()
        self._frame = "odom"
        self._goal = ("", "")  # instruction, task_id
        self._goal_at = -math.inf
        self._arrived = False
        self._target: tuple[float, float] | None = None
        self._blocked = False
        self._clear = True  # nothing near in front, as far as vla_obstacle_stop_node sees
        self._speed = 0.0  # that Nav2 asks for
        self._speed_at = -math.inf
        self._held = HeldJudge()
        self._explore: list[float] | None = None  # the place that vla_goal_search_node wants
        self._explore_at = -math.inf
        self._exploring: list[float] | None = None  # the place that Nav2 drives to
        self._explored: dict[str, Any] | None = None  # the last one, and whether it got there
        # Counts detours, so that answers about an earlier one are ignored.
        self._detour = 0
        self._active = False
        self._started_at = self._backing_at = 0.0
        self._backing_from: Pose | None = None
        self._handle: Any = None

        self.create_subscription(
            VLAInstructionMsg, str(value("goal_topic")), self._goal_cb, instruction_qos(10)
        )
        self.create_subscription(
            VLATaskStatusMsg, str(value("task_status_topic")), self._check_cb, status_qos(10)
        )
        self.create_subscription(
            String, str(value("obstacle_status_topic")), self._obstacle_cb, status_qos(10)
        )
        self.create_subscription(
            String, str(value("search_status_topic")), self._search_cb, status_qos(10)
        )
        self.create_subscription(Odometry, str(value("odom_topic")), self._odom_cb, 10)
        self.create_subscription(
            Twist, str(value("policy_cmd_topic")), lambda msg: self._pass_on(msg, False), 10
        )
        self.create_subscription(
            Twist, str(value("nav_cmd_topic")), lambda msg: self._pass_on(msg, True), 10
        )
        self._cmd_vel_pub = self.create_publisher(Twist, str(value("cmd_vel_topic")), 10)
        self._status_pub = self.create_publisher(
            String, str(value("detour_status_topic")), status_qos(10)
        )
        self._navigate = ActionClient(self, NavigateToPose, str(value("navigate_action")))
        self.create_timer(0.1, self._tick)
        self.get_logger().info(f"vla_detour_node ready: dry_run={self._dry_run}")

    def _pass_on(self, msg: Twist, from_nav: bool) -> None:
        if from_nav:
            self._speed, self._speed_at = msg.linear.x, monotonic()
        if from_nav == self._active and self._backing_from is None:
            self._cmd_vel_pub.publish(msg)

    def _goal_cb(self, msg: VLAInstructionMsg) -> None:
        goal = (msg.text.strip(), msg.task_id)
        if goal != self._goal:
            self._end("new goal")
            self._goal = goal
            self._target = None
            self._arrived = False
            self._explore = self._explored = None
            self._stuck.reset()
        self._goal_at = monotonic()

    def _check_cb(self, msg: VLATaskStatusMsg) -> None:
        if (msg.instruction, msg.task_id) != self._goal:
            return
        if msg.success:
            self._arrived = True
            self._end("arrived")
            return
        check = json.loads(msg.metadata_json or "{}")
        if not (check.get("seen") or check.get("maybe")) or "image_stamp" not in check:
            return
        pose = self._poses.at(float(check["image_stamp"]))
        if pose is None:
            self.get_logger().warning(
                "no odometry from the time of the image; do both use the same clock?",
                throttle_duration_sec=10.0,
            )
            return
        if msg.last_check_success:
            return  # near, but not an arrival: probably something else
        target = object_position(pose, float(check["distance_m"]), float(check["bearing_rad"]))
        # A doubtful sight only corrects the position.
        if self._target is None or check.get("seen") or math.dist(target, self._target) < 1.0:
            self._target = target

    def _obstacle_cb(self, msg: String) -> None:
        state = json.loads(msg.data).get("state")
        self._blocked = state == "blocked"
        self._clear = state == "clear"

    def _search_cb(self, msg: String) -> None:
        self._explore = json.loads(msg.data).get("explore")
        self._explore_at = monotonic()

    def _odom_cb(self, msg: Odometry) -> None:
        self._poses.add(odometry_to_pose(msg))
        self._frame = msg.header.frame_id or self._frame

    def _tick(self) -> None:
        now = monotonic()
        pose = self._poses.last
        has_goal = bool(self._goal[0]) and now - self._goal_at <= self._stale_goal_sec
        if self._active:
            if not has_goal:
                self._end("no goal any more")
            elif self._exploring is not None and self._explore != self._exploring:
                self._end("not exploring any more")
            elif now - self._started_at > self._timeout:
                self._end("took too long")
            elif self._backing_from is not None and pose is not None:
                self._back_off(self._backing_from, pose, now)
            elif self._exploring is not None and pose is not None and self._is_held(now, pose):
                self._end("held")
        elif (
            self._explore is not None
            and now - self._explore_at < 1.0
            and (self._explored is None or self._explored["place"] != self._explore)
            and not self._dry_run
            and pose is not None
            and has_goal
            and self._navigate.server_is_ready()
        ):
            self._exploring = self._explore
            self._begin()
            self._ask_nav2(pose)
        stuck = False
        if pose is not None and has_goal and not self._arrived and not self._active:
            stuck = self._stuck.update(now, self._blocked, pose)
            if stuck and self._target is not None and not self._dry_run:
                self._start(pose)
        state = "stuck" if stuck else "policy"
        if self._active:
            state = "detour" if self._exploring is None else "exploring"
        status = {
            "state": state,
            "detours": self._detour,
            "target": self._target,
            "exploring": self._exploring,
            "explored": self._explored,
        }
        self._status_pub.publish(String(data=json.dumps(status)))

    def _start(self, pose: Pose) -> None:
        self._stuck.reset()
        if not self._navigate.server_is_ready():
            self.get_logger().warning("stuck, but Nav2 is not ready", throttle_duration_sec=10.0)
            return
        self._begin()
        self._backing_from = pose

    def _begin(self) -> None:
        self._detour += 1
        self._active = True
        self._started_at = self._backing_at = monotonic()
        self._failures = 0
        self._speed = 0.0
        self._held.reset()

    def _is_held(self, now: float, pose: Pose) -> bool:
        drives = self._clear and now - self._speed_at < 0.5
        return self._held.update(now, self._speed if drives else 0.0, pose)

    def _back_off(self, start: Pose, pose: Pose, now: float) -> None:
        moved = math.hypot(pose.x - start.x, pose.y - start.y)
        # Twice the time that it takes: something behind the robot may stop it.
        distance = self._back_off_m * (1 + self._failures)
        enough = 2 * distance / max(self._back_off_speed, 1e-3)
        back = Twist()
        if moved < distance and now - self._backing_at < enough:
            back.linear.x = -self._back_off_speed
            self._cmd_vel_pub.publish(back)
            return
        self._cmd_vel_pub.publish(back)
        self._backing_from = None
        self._ask_nav2(pose)

    def _ask_nav2(self, pose: Pose) -> None:
        detour = self._detour
        if self._exploring is not None:
            why, (x, y) = "exploring", self._exploring
            yaw = math.atan2(y - pose.y, x - pose.x)
        elif self._target is not None:
            why = "stuck"
            x, y, yaw = stand_off(pose, self._target, self._stand_off_m)
        else:
            return
        self.get_logger().info(f"{why}: Nav2 drives to ({x:.2f}, {y:.2f}) in {self._frame}")
        request = NavigateToPose.Goal()
        request.pose.header.frame_id = self._frame  # no stamp: the latest transform
        request.pose.pose.position.x, request.pose.pose.position.y = x, y
        request.pose.pose.orientation.z = math.sin(yaw / 2)
        request.pose.pose.orientation.w = math.cos(yaw / 2)
        self._navigate.send_goal_async(request).add_done_callback(
            lambda future: self._accepted(detour, future.result())
        )

    def _accepted(self, detour: int, handle: Any) -> None:
        if not self._active or detour != self._detour:
            if handle.accepted:
                handle.cancel_goal_async()  # ended before the answer came
            return
        if not handle.accepted:
            self._end("Nav2 refused")
            return
        self._handle = handle
        handle.get_result_async().add_done_callback(
            lambda future: self._finished(detour, future.result().status)
        )

    def _finished(self, detour: int, status: int) -> None:
        if self._active and detour == self._detour:
            self._handle = None
            if status == GoalStatus.STATUS_SUCCEEDED:
                self._end("done")
                return
            self._failures += 1
            # Elsewhere may be easier to get to, and it is not stuck in front of anything.
            retries = self._retries if self._exploring is None else min(1, self._retries)
            if self._failures > retries:
                self._end("Nav2 failed")
                return
            self.get_logger().info("Nav2 failed; trying again")
            self._backing_at = monotonic()
            self._backing_from = self._poses.last

    def _end(self, reason: str) -> None:
        """Hand back to the policy."""

        if not self._active:
            return
        self._active = False
        self._backing_from = None
        if self._exploring is not None:
            self._explored = {
                "place": self._exploring,
                "reached": reason == "done",
                # Something that the laser scanner does not see is in the way.
                "held": reason == "held",
            }
            self._exploring = None
        if self._handle is not None:
            self._handle.cancel_goal_async()
            self._handle = None
        self._cmd_vel_pub.publish(Twist())
        self._stuck.reset()
        self.get_logger().info(f"detour over: {reason}")


def main(args: list[str] | None = None) -> None:
    spin_node(DetourNode, args)


if __name__ == "__main__":
    main()
