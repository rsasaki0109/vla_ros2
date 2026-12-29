"""Play recorded camera / joint / instruction topics into a runtime node and measure it.

Everything is published and read on private ``/vla/bag_benchmark/...`` topics (see
``bag_benchmark.launch.py``), so a connected robot neither feeds nor follows the run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any

import rclpy
import rosbag2_py
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction, VLAActionChunk, VLAInstruction, VLAStatus

from vla_ros2.runtime.bag_report import summarize
from vla_ros2_ros.qos import action_qos, image_qos, instruction_qos, status_qos

PREFIX = "/vla/bag_benchmark"
_IMAGE = "sensor_msgs/msg/Image"
_JOINTS = "sensor_msgs/msg/JointState"
_TEXT = {"std_msgs/msg/String": String, "vla_ros2_msgs/msg/VLAInstruction": VLAInstruction}


def _open(path: str) -> Any:
    # An empty storage_id lets rosbag2 detect sqlite3 / mcap from the bag.
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=path, storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    return reader


class BagBenchmarkNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_bag_benchmark_node")
        defaults: dict[str, Any] = {
            "bag": "",
            "output": "bag_benchmark.jsonl",
            # Topic names inside the bag.
            "image_topic": "/camera/image_raw",
            "joint_state_topic": "/joint_states",
            "instruction_topic": "/vla/instruction",
            # Used instead of the recorded instructions when not empty.
            "instruction": "",
            "rate": 1.0,
            "max_duration_sec": 0.0,
            "startup_timeout_sec": 300.0,
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        self._options = {name: self.get_parameter(name).value for name in defaults}
        if not self._options["bag"]:
            raise ValueError("set the bag parameter to a rosbag2 directory")
        if self._options["rate"] <= 0:
            raise ValueError("rate must be positive")

        self._instruction = str(self._options["instruction"])
        self._types = {
            t.name: t.type for t in _open(self._options["bag"]).get_all_topics_and_types()
        }
        self._check_topics()

        self._image_pub = self.create_publisher(Image, f"{PREFIX}/image", image_qos())
        self._joint_pub = self.create_publisher(
            JointState, f"{PREFIX}/joint_states", action_qos(10)
        )
        self._instruction_pub = self.create_publisher(
            VLAInstruction, f"{PREFIX}/instruction", instruction_qos(10)
        )
        self.create_subscription(VLAAction, f"{PREFIX}/action", self._action_cb, action_qos(100))
        self.create_subscription(
            VLAActionChunk, f"{PREFIX}/action_chunk", self._chunk_cb, action_qos(100)
        )
        self.create_subscription(VLAStatus, f"{PREFIX}/status", self._status_cb, status_qos(100))

        self._rows: list[dict[str, Any]] = []
        self._start: float | None = None
        self._status: VLAStatus | None = None
        self._status_metadata: dict[str, Any] = {}
        self._max_lag = 0.0

    def _check_topics(self) -> None:
        image, joints = self._options["image_topic"], self._options["joint_state_topic"]
        found = f"the bag has {self._types}"
        if self._types.get(image) != _IMAGE:
            raise ValueError(f"image_topic {image!r} is not a {_IMAGE} topic; {found}")
        if self._types.get(joints, _JOINTS) != _JOINTS:
            raise ValueError(f"joint_state_topic {joints!r} is not a {_JOINTS} topic; {found}")
        recorded = self._types.get(self._options["instruction_topic"])
        if not self._instruction and recorded not in _TEXT:
            raise ValueError(f"no recorded instruction; set the instruction parameter; {found}")

    def _elapsed(self) -> float:
        return 0.0 if self._start is None else monotonic() - self._start

    def _record(self, kind: str, **values: Any) -> None:
        if self._start is not None:
            self._rows.append({"type": kind, "t": round(self._elapsed(), 4), **values})

    def _action_cb(self, msg: VLAAction) -> None:
        self._record("action", chunk_index=msg.chunk_index, data=[float(x) for x in msg.data])

    def _chunk_cb(self, msg: VLAActionChunk) -> None:
        self._record("chunk", steps=len(msg.actions), metadata=json.loads(msg.metadata_json))

    def _status_cb(self, msg: VLAStatus) -> None:
        metadata = json.loads(msg.metadata_json)
        if metadata["inferences"] > self._status_metadata.get("inferences", 0):
            self._record("inference", latency_ms=round(msg.last_latency_ms, 2))
        if self._status is None or msg.status_text != self._status.status_text:
            self._record("status", text=msg.status_text)
        self._status, self._status_metadata = msg, metadata

    def _events(self) -> Iterator[tuple[float, Any, Any]]:
        """(seconds into the bag, publisher, message) in recorded order."""

        image, joints = self._options["image_topic"], self._options["joint_state_topic"]
        instruction = self._options["instruction_topic"]
        reader = _open(self._options["bag"])
        first: int | None = None
        while reader.has_next():
            topic, data, stamp = reader.read_next()
            if topic == image:
                publisher, msg = self._image_pub, data
            elif topic == joints:
                publisher, msg = self._joint_pub, data
            elif topic == instruction and not self._instruction:
                recorded = deserialize_message(data, _TEXT[self._types[topic]])
                if isinstance(recorded, String):
                    recorded = VLAInstruction(text=recorded.data)
                publisher, msg = self._instruction_pub, recorded
            else:
                continue
            first = stamp if first is None else first
            yield (stamp - first) / 1e9, publisher, msg

    def _spin_until(self, deadline: float) -> None:
        while (left := deadline - monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=left)

    def _wait_for_runtime(self) -> None:
        deadline = monotonic() + float(self._options["startup_timeout_sec"])
        while self._status is None or not self._image_pub.get_subscription_count():
            if monotonic() > deadline:
                raise TimeoutError(f"no runtime node on {PREFIX}")
            rclpy.spin_once(self, timeout_sec=0.1)

    def run(self) -> dict[str, Any]:
        self._wait_for_runtime()
        rate = float(self._options["rate"])
        limit = float(self._options["max_duration_sec"])
        next_instruction = 0.0
        self._start = monotonic()
        for offset, publisher, msg in self._events():
            due = offset / rate
            if limit > 0 and due > limit:
                break
            self._spin_until(self._start + due)
            if self._instruction and due >= next_instruction:
                # Repeated, or the runtime would report it as stale.
                self._instruction_pub.publish(VLAInstruction(text=self._instruction))
                next_instruction = due + 1.0
            self._max_lag = max(self._max_lag, self._elapsed() - due)
            publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.0)
        duration = self._elapsed()
        assert self._status is not None

        rows, self._start = self._rows, None
        summary = summarize(rows, control_hz=self._status.action_rate_hz, duration_sec=duration)
        status = self._status_metadata
        summary.update(
            # How late playback itself ran; large values make the numbers unreliable.
            max_playback_lag_sec=round(self._max_lag, 3),
            starved_ticks=status["chunk_starved_ticks"],
            rejected_predictions=status["rejected_predictions"],
            clipped_actions=status["clipped_actions"],
            statuses=sorted({row["text"] for row in rows if row["type"] == "status"}),
        )
        header = {
            "type": "run",
            "bag": Path(self._options["bag"]).name,
            "rate": rate,
            "model": self._status.model_name,
            "adapter": self._status.adapter_name,
            "async_chunks": status["async_chunks"],
            "rtc_overlap_steps": status["rtc_overlap_steps"],
        }
        output = Path(self._options["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        lines = [header, *rows, {"type": "summary", **summary}]
        output.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        self.get_logger().info(f"wrote {output}\n{json.dumps(summary, indent=2)}")
        return summary


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = BagBenchmarkNode()
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            with suppress(Exception):
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
