"""Launch test: a chunk still being inferred for the old instruction is not executed."""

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
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAActionChunk
from vla_ros2_ros.qos import action_qos, instruction_qos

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
                        "model_kwargs_json": json.dumps({"chunk_size": 30, "latency_sec": 1.0}),
                        "instruction_msg_type": "string",
                        "instruction_topic": "/change/instruction",
                        "action_chunk_topic": "/change/action_chunk",
                        "control_hz": 10.0,
                        "require_image": False,
                        "async_chunks": True,
                        # Always refill, so an inference is in flight at any time.
                        "chunk_refill_steps": 100,
                    }
                ],
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestInstructionChange(unittest.TestCase):
    def setUp(self) -> None:
        rclpy.init()
        self.node = rclpy.create_node("instruction_change_probe")
        self.instructions: list[str] = []  # of each chunk the runtime accepted
        self.node.create_subscription(
            VLAActionChunk,
            "/change/action_chunk",
            lambda msg: self.instructions.append(json.loads(msg.metadata_json)["instruction"]),
            action_qos(10),
        )
        self.publisher = self.node.create_publisher(
            String, "/change/instruction", instruction_qos(10)
        )

    def tearDown(self) -> None:
        self.node.destroy_node()
        rclpy.shutdown()

    def _spin(self, seconds: float, until: Callable[[], bool] = lambda: False) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if until():
                return True
        return False

    def test_old_plan_in_flight_is_dropped(self) -> None:
        assert self._spin(
            20.0,
            until=lambda: (
                self.publisher.get_subscription_count() > 0
                and self.node.count_publishers("/change/action_chunk") > 0
            ),
        ), "runtime did not come up"
        self.publisher.publish(String(data="old"))
        assert self._spin(10.0, until=lambda: bool(self.instructions)), "no chunk"

        self._spin(0.4)  # the next 1 s inference is now running with "old"
        self.instructions.clear()
        self.publisher.publish(String(data="new"))
        self._spin(3.5)
        assert self.instructions, "no chunk after the change"
        assert set(self.instructions) == {"new"}, str(self.instructions)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info: launch_testing.ProcInfoHandler) -> None:
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
