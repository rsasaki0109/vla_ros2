"""Stands between whoever names a goal and ``vla_runtime_node``, and finds the goal first.

    goal_topic -> [turn until vla_arrival_node sees the goal] -> instruction_topic -> runtime

While it searches, the runtime gets no instruction and stays idle, and this node publishes turning
actions instead, unless ``dry_run`` is set (the default). Once the goal is in view it passes the
instruction on until the robot has arrived.

With ``explore``, a full turn that did not show the goal is followed by others elsewhere. This node
then names the next place in its status, and ``vla_detour_node`` lets Nav2 drive there. If it lost
the goal on the way to it, it first goes to where the goal was, or to where several doubtful sights
agree that it may be. When nowhere is left, it goes back to where the best of the doubtful sights
was.

It also remembers from where it saw later goals on its way. When such a goal comes and is not in
view, it looks from there first.
"""

from __future__ import annotations

import json
import math
from time import monotonic
from typing import Any

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction as VLAActionMsg
from vla_ros2_msgs.msg import VLAInstruction as VLAInstructionMsg
from vla_ros2_msgs.msg import VLATaskStatus as VLATaskStatusMsg

from vla_ros2.core.types import ActionSpec, VLAAction
from vla_ros2.detour import Pose, PoseHistory, object_position, stand_off
from vla_ros2.exploration import Explorer, Place
from vla_ros2.goal_search import Glimpses, GoalSearch, GoalSearchConfig
from vla_ros2_ros.converters import action_to_msg, odometry_to_pose
from vla_ros2_ros.qos import action_qos, instruction_qos, status_qos
from vla_ros2_ros.spin import spin_node

# vla_detour_node has to answer within this time.
_ANSWER_SEC = 5.0
# How far from a lost goal it looks for it again, and how far apart two of them are at least. In the
# simulated house the detector tells a bed from a sofa best from 1.5 to 2 m.
_LOST_STAND_OFF_M = 1.7
_LOST_APART_M = 1.5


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
        # Look elsewhere when the goal is not in view. Needs vla_detour_node with Nav2, a laser
        # scanner and odometry, all with time stamps from the same clock.
        self.declare_parameter("explore", False)
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("scanner_pose", [0.0, 0.0, 0.0])  # x, y, yaw on the robot
        # Nearer than this the scanner sees the robot itself. 0: only the range_min of the scan.
        self.declare_parameter("min_range_m", 0.0)
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("detour_status_topic", "/vla/detour")
        # Nav2 plans no further than its costmap reaches, so it gets points on the way.
        self.declare_parameter("explore_step_m", 6.0)
        # Away from where it began, the detector must be this sure before the robot follows it.
        self.declare_parameter("sure_score", 0.45)

        def value(name: str) -> Any:
            return self.get_parameter(name).value

        self._stale_goal_sec = float(value("stale_goal_sec"))
        self._dry_run = bool(value("dry_run"))
        turn_rate = float(value("turn_rate"))
        if turn_rate == 0.0:
            raise ValueError("turn_rate must not be 0")
        self._search = GoalSearch(
            GoalSearchConfig(
                full_turn_sec=2 * math.pi / abs(turn_rate),
                lost_sec=float(value("lost_sec")),
                explore=bool(value("explore")) and not self._dry_run,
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
        self._sure_score = float(value("sure_score"))
        self._explorer = Explorer()
        self._poses = PoseHistory()
        self._step_m = float(value("explore_step_m"))
        self._target: Place | None = None  # to look around next
        self._place: Place | None = None  # there, or a point on the way
        # The best sight of each goal, also of later ones: its score, and from where.
        self._sights: dict[str, tuple[float, Place]] = {}
        self._recall: Place | None = None  # from where it saw the goal before the goal came
        self._recalling = False  # on the way to there
        self._returning = False  # to there, as nowhere else is left
        # What the policy has driven to: the best score, from where, and the position of the object.
        self._followed: tuple[float, Pose, Place] | None = None
        self._glimpses = Glimpses()  # of what it did not drive to
        self._returned: list[Place] = []  # objects that it has lost or glimpsed, and gone to
        self._at_lost = False  # on the way to one, or looking for it there
        # It could not get to where it saw the goal (and whether it is recalled, not lost), and
        # tries again after it has looked from elsewhere; once for each goal.
        self._again: tuple[Place, bool] | None = None
        self._tried_again = False
        self._looked_elsewhere = False
        self._place_at = 0.0  # when it was chosen, or vla_detour_node last confirmed it
        if self._search.config.explore:
            x, y, yaw = (float(v) for v in value("scanner_pose"))
            self._mount = (x, y, yaw)
            self._min_range = float(value("min_range_m"))
            self.create_subscription(
                Odometry,
                str(value("odom_topic")),
                lambda msg: self._poses.add(odometry_to_pose(msg)),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                LaserScan, str(value("scan_topic")), self._scan_cb, qos_profile_sensor_data
            )
            self.create_subscription(
                String, str(value("detour_status_topic")), self._detour_cb, status_qos(10)
            )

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
            self._explorer.new_goal()
            self._place = self._target = None
            sight = self._sights.get(msg.text.strip())
            self._recall = sight[1] if sight is not None else None
            self._recalling = False
            self._returning = False
            self._followed, self._returned, self._at_lost = None, [], False
            self._glimpses.clear()
            self._again, self._tried_again = None, False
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
            sure=msg.confidence >= self._sure_score,
        )
        sights = dict(check.get("others", {}))
        if (check.get("seen") or check.get("maybe")) and not msg.last_check_success:
            sights[goal.text.strip()] = msg.confidence
        pose = self._poses.at(float(check["image_stamp"])) if "image_stamp" in check else None
        if pose is None:
            return
        distance = check.get("distance_m")
        position = None
        if check.get("seen") and not msg.last_check_success and distance is not None:
            position = object_position(pose, distance, check["bearing_rad"])
        if self._search.state == "driving":
            self._at_lost = False
            if position and (self._followed is None or msg.confidence > self._followed[0]):
                self._followed = (msg.confidence, pose, position)
        elif position:
            self._glimpses.add(msg.confidence, pose, position)
        for text, score in sights.items():
            if text not in self._sights or score > self._sights[text][0]:
                self._sights[text] = (score, (pose.x, pose.y))

    def _scan_cb(self, msg: LaserScan) -> None:
        pose = self._poses.at(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if pose is None:
            return
        x, y, yaw = self._mount
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        self._explorer.add_scan(
            (pose.x + c * x - s * y, pose.y + s * x + c * y, pose.yaw + yaw),
            np.asarray(msg.ranges),
            msg.angle_min,
            msg.angle_increment,
            max(msg.range_min, self._min_range),
            msg.range_max,
        )

    def _detour_cb(self, msg: String) -> None:
        """How the drive to the next place is getting on."""

        if self._place is None or self._search.state != "exploring":
            return
        status = json.loads(msg.data)
        # It may first have to finish driving around something.
        if status.get("state") == "detour" or status.get("exploring") == list(self._place):
            self._place_at = monotonic()
        explored = status.get("explored")
        if explored is None or explored["place"] != list(self._place):
            return
        on_the_way = self._place != self._target
        self._place = None
        if explored["reached"] and on_the_way:
            return
        if self._returning:
            self._search.stay()
        elif explored["reached"]:
            self._search.look_again(known=self._recalling)
            self._looked_elsewhere = True
        elif self._target is not None:
            pose = self._poses.last
            if explored.get("held") and pose is not None:
                self.get_logger().info("something that the scanner does not see is in the way")
                self._explorer.add_unseen_wall((pose.x, pose.y, pose.yaw))
            self._give_up(self._target)
        self._target = None

    def _give_up(self, target: Place) -> None:
        if (self._recalling or self._at_lost) and not self._tried_again:
            self._again, self._tried_again = (target, self._recalling), True
            self._looked_elsewhere = False
        else:
            self._explorer.avoid(target)

    def _explore(self, now: float) -> None:
        pose = self._poses.last
        if self._place is not None:
            if now - self._place_at > _ANSWER_SEC:
                self.get_logger().warning("vla_detour_node does not drive; not exploring")
                self._place = self._target = None
                self._search.stay()
            return
        if pose is None:
            self._search.stay()
            return
        robot = (pose.x, pose.y)
        if self._target is None:
            self._explorer.looked_around(robot)
            recall, self._recall = self._recall, None
            self._recalling = recall is not None and math.dist(recall, robot) > 0.5
            lost = None if self._recalling else self._lost() or self._glimpsed()
            following = recall if self._recalling else lost
            if following is None and not (self._again and self._looked_elsewhere):
                following = self._explorer.next_place(robot)
            if following is None and self._again is not None:
                following, self._recalling = self._again
                lost = None if self._recalling else following
                self._again = None
            self._at_lost = lost is not None
            self._target = following
            best = self._sights.get(self._goal.text.strip()) if self._goal is not None else None
            if self._target is not None and self._recalling:
                x, y = self._target
                self.get_logger().info(f"not here; it was in view from ({x:.1f}, {y:.1f})")
            elif lost is not None:
                self.get_logger().info(
                    f"it may be near; looking from ({lost[0]:.1f}, {lost[1]:.1f})"
                )
            elif self._target is not None:
                x, y = self._target
                self.get_logger().info(f"not here; looking from ({x:.1f}, {y:.1f}) next")
            elif best is not None and math.dist(best[1], robot) > 0.5:
                self._target, self._returning = best[1], True
                x, y = self._target
                self.get_logger().info(f"nowhere else to look; back to ({x:.1f}, {y:.1f})")
            else:
                self.get_logger().info("nowhere else to look")
                self._search.stay()
                return
        self._place = self._explorer.towards(robot, self._target, self._step_m)
        self._place_at = now
        if self._place is None:  # no way there any more
            if self._returning:
                self._search.stay()
            else:
                self._give_up(self._target)
            self._target = None

    def _lost(self) -> Place | None:
        """In front of what the policy drove to without getting there; only once for each."""

        followed, self._followed = self._followed, None
        return self._in_front_of(followed) if followed is not None else None

    def _glimpsed(self) -> Place | None:
        """In front of what it saw several times, but never well enough to drive to."""

        while (glimpse := self._glimpses.take()) is not None:
            place = self._in_front_of(glimpse)
            if place is not None:
                return place
        return None

    def _in_front_of(self, sight: tuple[float, Pose, Place]) -> Place | None:
        _, pose, position = sight
        if any(math.dist(position, other) < _LOST_APART_M for other in self._returned):
            return None
        self._returned.append(position)
        x, y, _ = stand_off(pose, position, _LOST_STAND_OFF_M)
        return x, y

    def _tick(self) -> None:
        now = monotonic()
        if self._goal is None or now - self._goal_at > self._stale_goal_sec:
            return  # no goal any more: publish nothing, and the robot stops
        if self._search.state == "exploring":
            self._explore(now)
        else:
            self._place = self._target = None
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
        # It is going to look at something again that may be something else.
        doubt = self._search.state == "exploring" or self._at_lost
        status = {
            "state": self._search.state,
            "goal": self._goal.text,
            "task_id": self._goal.task_id,
            "explore": self._place,
            # For vla_arrival_node: what an arrival takes at present.
            "sure_score": self._sure_score if doubt else 0.0,
        }
        self._status_pub.publish(String(data=json.dumps(status)))


def main(args: list[str] | None = None) -> None:
    spin_node(GoalSearchNode, args)


if __name__ == "__main__":
    main()
