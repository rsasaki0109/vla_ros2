"""Launch test: vla_goal_search_node names the next place to look around from."""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from collections.abc import Callable
from pathlib import Path

import launch
import launch_testing.actions
import pytest
import rclpy
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAInstruction, VLATaskStatus
from vla_ros2_ros.qos import instruction_qos, status_qos

_REPO_SRC = str(Path(__file__).resolve().parents[3] / "src")


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(p for p in (_REPO_SRC, os.environ.get("PYTHONPATH", "")) if p)
    search = {"explore": True, "publish_hz": 20.0, "turn_rate": 6.0, "explore_step_m": 20.0}
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_goal_search_node",
                parameters=[{**search, "dry_run": False}],
            ),
            Node(  # dry_run is the default: never sends the robot anywhere
                package="vla_ros2",
                executable="vla_goal_search_node",
                name="dry",
                parameters=[search],
                remappings=[
                    ("/vla/search_status", "/dry/search_status"),
                    ("/vla/instruction", "/dry/instruction"),
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestExplore(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("explore_test")
        self.status: dict = {}
        self.dry_explored = False
        self.instructions: list[VLAInstruction] = []
        self.at = (1.0, 2.0)
        self.wall = math.inf  # as far away as this, all around
        self.distance: float | None = None  # to what it sees, straight ahead
        self.others: dict[str, float] = {}  # later goals in view
        self.explored: dict | None = None
        self.detour = False  # vla_detour_node drives around something
        create = self.node.create_subscription
        create(String, "/vla/search_status", self._status_cb, status_qos(10))
        create(String, "/dry/search_status", self._dry_cb, status_qos(10))
        create(VLAInstruction, "/vla/instruction", self.instructions.append, instruction_qos(10))
        publisher = self.node.create_publisher
        self.goal_pub = publisher(VLAInstruction, "/vla/goal", instruction_qos(10))
        self.check_pub = publisher(VLATaskStatus, "/vla/task_status", status_qos(10))
        self.odom_pub = publisher(Odometry, "/odom", 10)
        self.scan_pub = publisher(LaserScan, "/scan", 10)
        self.detour_pub = publisher(String, "/vla/detour", status_qos(10))

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _status_cb(self, msg: String) -> None:
        self.status = json.loads(msg.data)

    def _dry_cb(self, msg: String) -> None:
        self.dry_explored |= json.loads(msg.data).get("explore") is not None

    def _until(self, done: Callable[[], bool], *, score: float = 0.0, text: str = "bed") -> None:
        """The robot stands still in the open."""

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not done():
            now = self.node.get_clock().now()
            stamp = now.to_msg()
            odom = Odometry()
            odom.header.stamp = stamp
            odom.pose.pose.position.x, odom.pose.pose.position.y = self.at
            odom.pose.pose.orientation.w = 1.0
            self.odom_pub.publish(odom)
            scan = LaserScan(
                angle_min=-math.pi,
                angle_max=math.pi,
                angle_increment=math.pi / 180,
                range_min=0.1,
                range_max=8.0,
                ranges=[self.wall] * 360,
            )
            scan.header.stamp = stamp
            self.scan_pub.publish(scan)
            self.goal_pub.publish(VLAInstruction(text=text, task_id="a"))
            self.check_pub.publish(
                VLATaskStatus(
                    instruction=text,
                    task_id="a",
                    confidence=score,
                    metadata_json=json.dumps(
                        {
                            "seen": score >= 0.15,
                            "image_stamp": now.nanoseconds * 1e-9,
                            "others": self.others,
                            "distance_m": self.distance,
                            "bearing_rad": 0.0,
                        }
                    ),
                )
            )
            place = self.status.get("explore")
            self.detour_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "state": "detour" if self.detour else "exploring",
                            "exploring": None if self.detour else place,
                            "explored": self.explored,
                        }
                    )
                )
            )
            until = time.monotonic() + 0.05
            while time.monotonic() < until:
                rclpy.spin_once(self.node, timeout_sec=0.01)
        self.assertTrue(done())

    def test_explores(self) -> None:
        self._until(lambda: self.status.get("explore") is not None)
        first = self.status["explore"]
        self.assertEqual(self.status["state"], "exploring")
        self.assertEqual(self.status["sure_score"], 0.45)
        self.assertLess(math.dist(first, (1.0, 2.0)), 8.0)
        self.assertGreater(math.dist(first, (1.0, 2.0)), 1.0)

        # Nav2 cannot get there: another place. A doubtful sight does not stop it.
        self.explored = {"place": first, "reached": False}
        self._until(lambda: self.status["explore"] not in (None, first), score=0.2)
        self.assertEqual(self.instructions, [])

        # It is there, and looks around again.
        self.explored = {"place": self.status["explore"], "reached": True}
        self._until(lambda: self.status["state"] in ("looking", "turning"))
        self.assertIsNone(self.status["explore"])
        self._until(lambda: bool(self.instructions), score=0.5)
        self.assertEqual(self.status["state"], "driving")
        self.assertEqual(self.status["sure_score"], 0.0)
        self.assertFalse(self.dry_explored)

    def test_waits_for_a_detour_to_end(self) -> None:
        self.detour = True
        self._until(
            lambda: self.status.get("goal") == "vase" and self.status["explore"] is not None,
            text="vase",
        )
        place = self.status["explore"]
        later = time.monotonic() + 6.0
        self._until(lambda: time.monotonic() > later, text="vase")
        self.assertEqual(self.status["explore"], place)

    def test_goes_back_to_the_best_doubtful_sight(self) -> None:
        self.wall = 5.0
        self._until(lambda: self.status.get("explore") is not None, text="sofa")
        seen = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > seen, score=0.2, text="sofa")
        self.at, self.wall = (3.0, 2.0), 3.0
        later = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > later, text="sofa")

        def back() -> bool:  # Nav2 gets nowhere, until nowhere is left
            self.explored = {"place": self.status["explore"], "reached": False}
            return self.status["explore"] == [1.0, 2.0]

        self._until(back, text="sofa")
        self.assertNotIn("sofa", [msg.text for msg in self.instructions])
        self.at = (1.0, 2.0)
        self.explored = {"place": [1.0, 2.0], "reached": True}
        self._until(
            lambda: "sofa" in [msg.text for msg in self.instructions], score=0.2, text="sofa"
        )

    def test_goes_to_where_it_lost_the_goal(self) -> None:
        self.distance = 4.3
        self._until(
            lambda: "ball" in [msg.text for msg in self.instructions], score=0.3, text="ball"
        )
        # The policy turns away and loses it.
        self._until(lambda: self.status["explore"] is not None, text="ball")
        place = self.status["explore"]
        self.assertAlmostEqual(place[0], 3.6, places=2)  # 1.7 m in front of it
        self.assertAlmostEqual(place[1], 2.0, places=2)

        # There it must see it clearly: it may have been something else.
        self.at = (3.6, 2.0)
        self.explored = {"place": place, "reached": True}
        self._until(lambda: self.status["state"] in ("looking", "turning"), text="ball")
        self.assertEqual(self.status["sure_score"], 0.45)
        self.instructions.clear()
        self._until(lambda: self.status["explore"] not in (None, place), score=0.3, text="ball")
        self.assertEqual(self.instructions, [])

        # It goes there only once.
        self.distance = 1.7
        self._until(lambda: bool(self.instructions), score=0.5, text="ball")
        self.assertEqual(self.status["state"], "driving")
        self.assertEqual(self.status["sure_score"], 0.0)
        self.at = (2.0, 2.0)
        self._until(lambda: self.status["explore"] is not None, text="ball")
        self.assertGreater(math.dist(self.status["explore"], (3.6, 2.0)), 0.5)

    def test_goes_to_what_it_glimpsed_several_times(self) -> None:
        # The first place may show a doubtful goal; that is another case.
        self._until(lambda: self.status.get("explore") is not None, text="vase")
        self.explored = {"place": self.status["explore"], "reached": True}
        self._until(lambda: self.status["state"] in ("looking", "turning"), text="vase")
        self.explored, self.distance = None, 4.3
        seen = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > seen, score=0.25, text="vase")
        self._until(lambda: self.status["explore"] is not None, text="vase")
        place = self.status["explore"]
        self.assertAlmostEqual(place[0], 3.6, places=2)  # 1.7 m in front of it
        self.assertAlmostEqual(place[1], 2.0, places=2)
        self.assertEqual(self.status["sure_score"], 0.45)
        self.assertNotIn("vase", [msg.text for msg in self.instructions])

    def test_first_looks_from_where_it_saw_the_goal_before(self) -> None:
        self.at = (1.0, 2.0)
        self.others = {"lamp": 0.25}
        later = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > later, text="table")
        self.at, self.others = (4.0, 2.0), {"lamp": 0.2}  # not as good
        later = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > later, text="table")
        self.others = {}
        self._until(
            lambda: self.status.get("goal") == "lamp" and self.status["explore"] is not None,
            text="lamp",
        )
        self.assertEqual(self.status["explore"], [1.0, 2.0])
        self.at = (1.0, 2.0)
        self.explored = {"place": [1.0, 2.0], "reached": True}
        # There, a score is enough that would be too low elsewhere.
        self._until(
            lambda: "lamp" in [msg.text for msg in self.instructions], score=0.2, text="lamp"
        )

    def test_tries_again_to_get_to_where_it_saw_the_goal(self) -> None:
        self.at, self.others = (1.0, 2.0), {"cup": 0.25}
        later = time.monotonic() + 0.5
        self._until(lambda: time.monotonic() > later, text="plate")
        self.at, self.others = (4.0, 2.0), {}
        self._until(
            lambda: self.status.get("goal") == "cup" and self.status["explore"] is not None,
            text="cup",
        )
        seen_from = [1.0, 2.0]
        self.assertEqual(self.status["explore"], seen_from)
        self.explored = {"place": seen_from, "reached": False}
        self._until(lambda: self.status["explore"] not in (None, seen_from), text="cup")
        # It gets there and looks around in vain, then tries again, but only once more.
        self.at = tuple(self.status["explore"])
        self.explored = {"place": self.status["explore"], "reached": True}
        self._until(lambda: self.status["state"] != "exploring", text="cup")
        self._until(lambda: self.status["explore"] is not None, text="cup")
        self.assertEqual(self.status["explore"], seen_from)
        self.explored = {"place": seen_from, "reached": False, "held": True}
        self._until(lambda: self.status["explore"] not in (None, seen_from), text="cup")
