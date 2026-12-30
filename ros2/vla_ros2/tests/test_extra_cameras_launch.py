"""Launch test: every configured camera is required, and one that stops blocks the actions.

Also: a plan starts at its first action, however long the robot waited for the inference.
"""

from __future__ import annotations

import json
import os
import time
import unittest
from collections.abc import Callable
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction, VLAActionChunk, VLAStatus
from vla_ros2_ros.qos import action_qos, image_qos, instruction_qos, status_qos

_REPO_SRC = Path(__file__).resolve().parents[3] / "src"


@pytest.mark.launch_test
def generate_test_description() -> launch.LaunchDescription:
    pythonpath = os.pathsep.join(filter(None, (str(_REPO_SRC), os.environ.get("PYTHONPATH"))))
    return launch.LaunchDescription(
        [
            SetEnvironmentVariable("PYTHONPATH", pythonpath),
            Node(
                package="vla_ros2",
                executable="vla_runtime_node",
                parameters=[
                    {
                        "model_name": "dummy",
                        "model_kwargs_json": json.dumps({"chunk_size": 30, "latency_sec": 0.4}),
                        "image_topic": "/cameras/front",
                        "extra_image_topics_json": json.dumps({"wrist": "/cameras/wrist"}),
                        "instruction_topic": "/cameras/instruction",
                        "publish_actions_in_dry_run": True,
                        "action_topic": "/cameras/action",
                        "action_chunk_topic": "/cameras/action_chunk",
                        "status_topic": "/cameras/status",
                        "control_hz": 20.0,
                        "require_image": True,
                        "stale_image_timeout_sec": 0.5,
                        "stale_instruction_timeout_sec": 0.0,
                        "async_chunks": True,
                    }
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestExtraCameras(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("extra_cameras_probe")
        self.chunks: list[list[str]] = []  # image names each prediction was made from
        self.steps: list[int] = []  # chunk index of each published action
        self.status = ""
        self.node.create_subscription(
            VLAAction,
            "/cameras/action",
            lambda msg: self.steps.append(msg.chunk_index),
            action_qos(10),
        )
        self.node.create_subscription(
            VLAActionChunk,
            "/cameras/action_chunk",
            lambda msg: self.chunks.append(json.loads(msg.metadata_json)["image_keys"]),
            action_qos(10),
        )
        self.node.create_subscription(
            VLAStatus,
            "/cameras/status",
            lambda msg: setattr(self, "status", msg.status_text),
            status_qos(10),
        )
        self.instruction = self.node.create_publisher(
            String, "/cameras/instruction", instruction_qos(1)
        )
        self.cameras = {
            name: self.node.create_publisher(Image, f"/cameras/{name}", image_qos())
            for name in ("front", "wrist")
        }

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _feed(self, seconds: float, *names: str, until: Callable[[], bool]) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            for name in names:
                image = Image(height=2, width=2, encoding="rgb8", step=6)
                image.data = bytes(12)
                self.cameras[name].publish(image)
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if until():
                return True
        return False

    def test_all_cameras_are_required(self) -> None:
        self.instruction.publish(String(data="go"))
        waiting = "no image 'wrist' on /cameras/wrist yet"
        assert self._feed(20.0, "front", until=lambda: waiting in self.status), self.status
        assert not self.chunks

        assert self._feed(10.0, "front", "wrist", until=lambda: bool(self.chunks)), self.status
        assert self.chunks[0] == ["primary", "wrist"]

        # The robot stood still during the 0.4 s (8 ticks) of inference: nothing to skip.
        assert self._feed(5.0, "front", "wrist", until=lambda: len(self.steps) >= 3), self.status
        assert self.steps[:3] == [0, 1, 2]

        # The front camera alone does not keep the inputs fresh.
        stale = self._feed(5.0, "front", until=lambda: self.status.startswith("stale image"))
        assert stale, self.status


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info: launch_testing.ProcInfoHandler) -> None:
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
