"""vla_arrival_node reports an approach, and starts over with a new instruction."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pytest
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLATaskStatus

# The other tests give this path to the nodes that they launch.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from vla_ros2_ros import arrival  # noqa: E402
from vla_ros2_ros.qos import image_qos, instruction_qos, status_qos  # noqa: E402

from vla_ros2.arrival import Detection  # noqa: E402


class _FakeDetector:
    """The object fills more of the image with every check; "sofa" is near all the time.

    "bed" is in view, and "ghost" scores too little.
    """

    model_id = "fake"

    def __init__(self, **_: object) -> None:
        self.bottom = 0.5

    def detect_all(self, image: object, descriptions: list[str]) -> list[Detection]:
        self.bottom = 0.7 if descriptions[0] == "sofa" else min(self.bottom + 0.02, 0.7)
        box = (0.4, 0.1, 0.6, self.bottom)
        return [Detection(0.05 if d == "ghost" else 0.4, box) for d in descriptions]


@pytest.fixture
def ros(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(arrival, "OwlVitDetector", _FakeDetector)
    overrides = {
        "camera_height_m": 0.4,
        "camera_horizontal_fov_rad": 1.9,
        "check_hz": 50.0,
        "odom_topic": "/odom",
        "search_status_topic": "/vla/search_status",
    }
    rclpy.init(args=["--ros-args"] + [a for k, v in overrides.items() for a in ("-p", f"{k}:={v}")])
    node = arrival.ArrivalNode()
    probe = rclpy.create_node("arrival_probe", use_global_arguments=False)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    yield executor, probe
    executor.shutdown()
    node.destroy_node()
    probe.destroy_node()
    rclpy.try_shutdown()


def test_reports_the_arrival_once_per_instruction(ros) -> None:
    executor, probe = ros
    statuses: list[VLATaskStatus] = []
    probe.create_subscription(VLATaskStatus, "/vla/task_status", statuses.append, status_qos(50))
    images = probe.create_publisher(Image, "/camera/image_raw", image_qos())
    instructions = probe.create_publisher(String, "/vla/instruction", instruction_qos(10))
    image = Image(height=64, width=64, encoding="rgb8", step=192, data=bytes(64 * 64 * 3))

    def run(text: str, done) -> None:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not done():
            images.publish(image)
            instructions.publish(String(data=text))
            executor.spin_once(timeout_sec=0.02)
        assert done()

    run("blue chair", lambda: bool(statuses) and statuses[-1].success)
    assert "approaching" in [status.answer_text for status in statuses]
    assert statuses[-1].answer_text == "arrived"
    assert statuses[-1].instruction == "blue chair"
    assert json.loads(statuses[-1].metadata_json)["distance_m"] < 1.2

    # Near something from the start: that is not an arrival.
    statuses.clear()
    run("sofa", lambda: sum(s.instruction == "sofa" for s in statuses) >= 5)
    sofa = [s for s in statuses if s.instruction == "sofa"]
    assert not any(s.success for s in sofa)
    assert sofa[-1].answer_text == "searching" and sofa[-1].last_check_success


def test_at_the_goal_from_the_start(ros) -> None:
    executor, probe = ros
    statuses: list[VLATaskStatus] = []
    probe.create_subscription(VLATaskStatus, "/vla/task_status", statuses.append, status_qos(50))
    images = probe.create_publisher(Image, "/camera/image_raw", image_qos())
    instructions = probe.create_publisher(String, "/vla/instruction", instruction_qos(10))
    odometry = probe.create_publisher(Odometry, "/odom", 10)
    image = Image(height=64, width=64, encoding="rgb8", step=192, data=bytes(64 * 64 * 3))
    odom = Odometry()

    def run(rate: float, done) -> None:
        start = time.monotonic()
        while time.monotonic() < start + 8 and not done():
            yaw = rate * (time.monotonic() - start)
            image.header.stamp = odom.header.stamp = probe.get_clock().now().to_msg()
            odom.pose.pose.position.x = 0.1 * math.sin(yaw)
            odom.pose.pose.orientation.z = math.sin(yaw / 2)
            odom.pose.pose.orientation.w = math.cos(yaw / 2)
            odometry.publish(odom)
            images.publish(image)
            instructions.publish(String(data="sofa"))
            executor.spin_once(timeout_sec=0.01)
        assert done()

    run(0.0, lambda: len(statuses) >= 10)
    assert statuses[-1].last_check_success and not any(s.success for s in statuses)
    run(2.0, lambda: statuses[-1].success)


def test_reports_later_goals_that_are_in_view(ros, monkeypatch: pytest.MonkeyPatch) -> None:
    assert arrival._next_goals("") == arrival._next_goals("no json") == []
    assert arrival._next_goals("[1]") == arrival._next_goals('{"next": "bed"}') == []
    assert len(arrival._next_goals(json.dumps({"next": ["a", "b"] * 20}))) <= 8

    executor, probe = ros
    node = next(n for n in executor.get_nodes() if n.get_name() == "vla_arrival_node")
    statuses: list[VLATaskStatus] = []
    probe.create_subscription(VLATaskStatus, "/vla/task_status", statuses.append, status_qos(50))
    images = probe.create_publisher(Image, "/camera/image_raw", image_qos())
    image = Image(height=64, width=64, encoding="rgb8", step=192, data=bytes(64 * 64 * 3))
    node._set_goal("sofa", "a", json.dumps({"next": ["bed", "ghost"]}))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not statuses:
        images.publish(image)
        executor.spin_once(timeout_sec=0.02)
    assert json.loads(statuses[-1].metadata_json)["others"] == {"bed": 0.4}


def test_asks_for_a_clearer_sight_while_the_robot_explores(ros) -> None:
    executor, probe = ros
    statuses: list[VLATaskStatus] = []
    probe.create_subscription(VLATaskStatus, "/vla/task_status", statuses.append, status_qos(50))
    images = probe.create_publisher(Image, "/camera/image_raw", image_qos())
    instructions = probe.create_publisher(String, "/vla/instruction", instruction_qos(10))
    searches = probe.create_publisher(String, "/vla/search_status", status_qos(10))
    image = Image(height=64, width=64, encoding="rgb8", step=192, data=bytes(64 * 64 * 3))
    search = {"goal": "blue chair", "task_id": "", "sure_score": 0.45}
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and sum(s.last_check_success for s in statuses) < 6:
        instructions.publish(String(data="blue chair"))
        searches.publish(String(data=json.dumps(search)))
        if statuses or probe.count_subscribers("/vla/search_status"):
            images.publish(image)
        executor.spin_once(timeout_sec=0.02)
    assert "approaching" in [status.answer_text for status in statuses]
    assert sum(s.last_check_success for s in statuses) >= 6  # near, but it scores only 0.4
    assert not any(status.success for status in statuses)


def test_camera_is_required() -> None:
    rclpy.init()
    try:
        with pytest.raises(ValueError, match="height_m"):
            arrival.ArrivalNode()
    finally:
        rclpy.try_shutdown()
