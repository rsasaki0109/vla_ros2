"""Launch test: vla_detour_node hands a stuck robot to Nav2 (a fake one here) and back."""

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
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAInstruction, VLATaskStatus
from vla_ros2_ros.qos import instruction_qos, status_qos

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(p for p in (_REPO_SRC, os.environ.get("PYTHONPATH", "")) if p)
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_detour_node",
                parameters=[
                    {
                        "dry_run": False,
                        "stuck_sec": 0.5,
                        "stale_goal_sec": 1.0,
                        "back_off_speed": 0.5,
                    }
                ],
            ),
            Node(  # dry_run is the default: never asks Nav2
                package="vla_ros2",
                executable="vla_detour_node",
                name="dry",
                parameters=[{"stuck_sec": 0.5}],
                remappings=[
                    ("/navigate_to_pose/_action/send_goal", "/dry/send_goal"),
                    ("/vla/detour", "/dry/detour"),
                    ("/cmd_vel_raw", "/dry/cmd_vel"),
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestDetour(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("detour_test")
        self.executor = MultiThreadedExecutor(num_threads=3)
        self.executor.add_node(self.node)
        self.out: list[float] = []
        self.state = self.dry_state = ""
        self.requests: list[tuple[float, float]] = []
        self.finish = self.canceled = False
        self.explore: list[float] | None = None
        self.explored: dict | None = None
        create = self.node.create_subscription
        create(Twist, "/cmd_vel_raw", lambda msg: self.out.append(msg.linear.x), 10)
        create(String, "/vla/detour", self._state_cb, status_qos(10))
        create(String, "/dry/detour", self._dry_state_cb, status_qos(10))
        publisher = self.node.create_publisher
        self.goal_pub = publisher(VLAInstruction, "/vla/goal", instruction_qos(10))
        self.check_pub = publisher(VLATaskStatus, "/vla/task_status", status_qos(10))
        self.obstacle_pub = publisher(String, "/vla/obstacle_stop", status_qos(10))
        self.search_pub = publisher(String, "/vla/search_status", status_qos(10))
        self.odom_pub = publisher(Odometry, "/odom", 10)
        self.policy_pub = publisher(Twist, "/cmd_vel_policy", 10)
        self.nav_pub = publisher(Twist, "/cmd_vel_nav", 10)
        self.server = ActionServer(
            self.node,
            NavigateToPose,
            "/navigate_to_pose",
            self._navigate,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup(),
        )

    def tearDown(self) -> None:
        self.finish = True
        self.executor.shutdown()
        self.server.destroy()
        self.node.destroy_node()
        rclpy.shutdown()

    def _state_cb(self, msg: String) -> None:
        status = json.loads(msg.data)
        self.state, self.explored = status["state"], status["explored"]

    def _dry_state_cb(self, msg: String) -> None:
        self.dry_state = json.loads(msg.data)["state"]

    def _navigate(self, handle) -> NavigateToPose.Result:
        position = handle.request.pose.pose.position
        self.requests.append((position.x, position.y))
        while not self.finish and not handle.is_cancel_requested:
            time.sleep(0.02)
        if handle.is_cancel_requested:
            self.canceled = True
            handle.canceled()
        else:
            handle.succeed()
        return NavigateToPose.Result()

    def _until(self, done, *, blocked: bool, text: str = "door", success: bool = False) -> None:
        """The robot stands at (1, 2), looks to the left (+y) and sees the goal 3 m ahead."""

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not done():
            stamp = self.node.get_clock().now()
            seconds = stamp.nanoseconds * 1e-9
            odom = Odometry()
            odom.header.stamp, odom.header.frame_id = stamp.to_msg(), "odom"
            odom.pose.pose.position.x, odom.pose.pose.position.y = 1.0, 2.0
            odom.pose.pose.orientation.z = odom.pose.pose.orientation.w = math.sqrt(0.5)
            self.odom_pub.publish(odom)
            self.goal_pub.publish(VLAInstruction(text=text, task_id="a"))
            check = {"seen": True, "distance_m": 3.0, "bearing_rad": 0.0, "image_stamp": seconds}
            self.check_pub.publish(
                VLATaskStatus(
                    instruction=text,
                    task_id="a",
                    success=success,
                    metadata_json=json.dumps(check),
                )
            )
            state = "blocked" if blocked else "clear"
            self.obstacle_pub.publish(String(data=json.dumps({"state": state})))
            self.search_pub.publish(String(data=json.dumps({"explore": self.explore})))
            for publisher, speed in ((self.policy_pub, 0.1), (self.nav_pub, 0.2)):
                twist = Twist()
                twist.linear.x = speed
                publisher.publish(twist)
            # Several messages come back for each round.
            until = time.monotonic() + 0.03
            while time.monotonic() < until:
                self.executor.spin_once(timeout_sec=0.01)
        self.assertTrue(done())

    def _last(self, speed: float) -> bool:
        """Whether the last commands all came from the one source."""

        return len(self.out) >= 5 and all(abs(v - speed) < 1e-6 for v in self.out[-5:])

    def test_detours(self) -> None:
        self._until(lambda: self.state == "policy" and self._last(0.1), blocked=False)
        self.assertEqual(self.requests, [])

        # Stuck: first a little back. The robot here does not move, so that ends after a while.
        self._until(lambda: self._last(-0.5), blocked=True)
        self.assertEqual(self.requests, [])
        # Then Nav2 gets a place 0.8 m in front of the goal, and its velocity counts.
        self._until(lambda: bool(self.requests) and self._last(0.2), blocked=True)
        self.assertAlmostEqual(self.requests[0][0], 1.0, places=2)
        self.assertAlmostEqual(self.requests[0][1], 4.2, places=2)
        self.assertEqual(self.state, "detour")
        self._until(lambda: self.dry_state == "stuck", blocked=True)

        self.finish = True
        self._until(lambda: self.state == "policy" and self._last(0.1), blocked=False)
        self.assertEqual(len(self.requests), 1)

        # An arrival and a new goal both end a detour.
        self.finish = False
        self._until(lambda: len(self.requests) == 2 and self._last(0.2), blocked=True)
        self._until(lambda: self.canceled, blocked=False, success=True)
        self._until(lambda: self._last(0.1), blocked=False, success=True)

        self.canceled = False
        self._until(lambda: len(self.requests) == 3 and self._last(0.2), blocked=True, text="chair")
        self._until(lambda: self.canceled and self._last(0.1), blocked=False, text="sofa")
        self.assertEqual(self.dry_state, "policy")

    def test_explores(self) -> None:
        """Nav2 drives to where vla_goal_search_node wants to look around, without being stuck."""

        self._until(lambda: self._last(0.1), blocked=False, text="bed")
        self.explore = [4.0, 2.0]
        self._until(lambda: len(self.requests) == 1 and self._last(0.2), blocked=False, text="bed")
        self.assertEqual(self.requests, [(4.0, 2.0)])
        self.assertEqual(self.state, "exploring")
        self.finish = True
        self._until(lambda: self._last(0.1), blocked=False, text="bed")
        self.assertEqual(self.explored, {"place": [4.0, 2.0], "reached": True, "held": False})

        # The goal came into view on the way to the next place.
        self.finish = False
        self.explore = [5.0, 2.0]
        self._until(lambda: len(self.requests) == 2 and self._last(0.2), blocked=False, text="bed")
        self.explore = None
        self._until(lambda: self.canceled and self._last(0.1), blocked=False, text="bed")
        self.assertEqual(self.explored, {"place": [5.0, 2.0], "reached": False, "held": False})
        self.assertNotEqual(self.dry_state, "exploring")

    def test_notices_what_the_scanner_does_not_see(self) -> None:
        """Nav2 drives on, nothing is in sight, and the robot does not move."""

        self.explore = [6.0, 2.0]
        self._until(lambda: bool(self.requests), blocked=False, text="lamp")
        # Held by something that is in sight: that is for Nav2 to solve.
        later = time.monotonic() + 4.0
        self._until(lambda: time.monotonic() > later, blocked=True, text="lamp")
        self.assertEqual(self.state, "exploring")
        self._until(lambda: self.canceled, blocked=False, text="lamp")
        self._until(lambda: self.explored is not None, blocked=False, text="lamp")
        self.assertEqual(self.explored, {"place": [6.0, 2.0], "reached": False, "held": True})
