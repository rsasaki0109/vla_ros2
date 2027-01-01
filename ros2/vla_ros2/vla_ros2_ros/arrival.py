"""Reports on ``/vla/task_status`` when a mobile robot has arrived at the instructed object.

Runs ``vla_ros2.arrival`` on the forward camera beside ``vla_runtime_node``. It never publishes
actions: whoever sends the instruction stops sending it on success, and the runtime then stops.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import Future, ThreadPoolExecutor
from time import monotonic, perf_counter
from typing import Any

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAInstruction as VLAInstructionMsg
from vla_ros2_msgs.msg import VLATaskStatus as VLATaskStatusMsg

from vla_ros2.arrival import ArrivalConfig, ArrivalJudge, Detection, FloorCamera, OwlVitDetector
from vla_ros2.detour import PoseHistory
from vla_ros2_ros.converters import odometry_to_pose, ros_image_to_numpy
from vla_ros2_ros.qos import image_qos, instruction_qos, status_qos
from vla_ros2_ros.spin import spin_node

_MAX_NEXT = 8


def _next_goals(metadata_json: str) -> list[str]:
    """What vla_task_sequencer_node says will come after the present goal."""

    try:
        metadata = json.loads(metadata_json or "{}")
    except ValueError:
        return []
    goals = metadata.get("next") if isinstance(metadata, dict) else None
    if not isinstance(goals, list):
        return []
    return [goal for goal in goals if isinstance(goal, str) and goal][:_MAX_NEXT]


class ArrivalNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_arrival_node")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("instruction_topic", "/vla/instruction")
        self.declare_parameter("instruction_msg_type", "string")
        self.declare_parameter("task_status_topic", "/vla/task_status")
        # With odometry, on the same clock as the images, the robot can also find that it was at its
        # goal from the start. Without it (empty), something near from the start never counts.
        self.declare_parameter("odom_topic", "")
        # Status of vla_goal_search_node, for when it explores (empty: it does not). While Nav2
        # takes the robot elsewhere, what it passes must score higher to count as the goal.
        self.declare_parameter("search_status_topic", "")
        # The camera must look straight ahead. Both are required: a wrong one gives wrong distances.
        self.declare_parameter("camera_height_m", 0.0)
        self.declare_parameter("camera_horizontal_fov_rad", 0.0)
        self.declare_parameter("near_m", 1.5)
        self.declare_parameter("min_score", 0.15)
        self.declare_parameter("maybe_score", 0.1)
        self.declare_parameter("required_consecutive", 2)
        self.declare_parameter("check_hz", 2.0)
        self.declare_parameter("stale_image_timeout_sec", 1.0)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("num_threads", 2)

        def value(name: str) -> Any:
            return self.get_parameter(name).value

        self._camera = FloorCamera(
            float(value("camera_height_m")), float(value("camera_horizontal_fov_rad"))
        )
        self._judge = ArrivalJudge(
            ArrivalConfig(
                near_m=float(value("near_m")),
                min_score=float(value("min_score")),
                maybe_score=float(value("maybe_score")),
                required_consecutive=int(value("required_consecutive")),
                look_around_rad=2 * math.pi - self._camera.horizontal_fov_rad / 2,
            )
        )
        self._stale_image_timeout_sec = float(value("stale_image_timeout_sec"))
        self._detector = OwlVitDetector(
            device=str(value("device")), num_threads=int(value("num_threads"))
        )
        self._poses = PoseHistory()
        self._image: Image | None = None
        self._image_received_at = -math.inf
        self._goal = ("", "")  # instruction, task_id
        self._next: list[str] = []  # later goals, which it may see on the way
        self._sure_score = 0.0
        self._checks = 0
        self._status: VLATaskStatusMsg | None = None  # the arrival, for repeating it
        self._last_check_at = -math.inf
        self._period = 1.0 / max(1e-3, float(value("check_hz")))
        self._pending: tuple[tuple[str, str], tuple[int, int], float, Future[Any]] | None = None
        self._worker = ThreadPoolExecutor(max_workers=1)

        self.create_subscription(Image, str(value("image_topic")), self._image_cb, image_qos())
        if str(value("odom_topic")):
            self.create_subscription(
                Odometry,
                str(value("odom_topic")),
                lambda msg: self._poses.add(odometry_to_pose(msg)),
                10,
            )
        if str(value("search_status_topic")):
            self.create_subscription(
                String, str(value("search_status_topic")), self._search_cb, status_qos(10)
            )
        instruction_topic = str(value("instruction_topic"))
        if str(value("instruction_msg_type")) == "vla_instruction":
            self.create_subscription(
                VLAInstructionMsg,
                instruction_topic,
                lambda msg: self._set_goal(msg.text, msg.task_id, msg.metadata_json),
                instruction_qos(10),
            )
        else:
            self.create_subscription(
                String,
                instruction_topic,
                lambda msg: self._set_goal(msg.data, ""),
                instruction_qos(10),
            )
        self._status_pub = self.create_publisher(
            VLATaskStatusMsg, str(value("task_status_topic")), status_qos(10)
        )
        self.create_timer(min(0.05, self._period), self._tick)
        self.get_logger().info(f"vla_arrival_node ready: {self._judge.config} {self._camera}")

    def _image_cb(self, msg: Image) -> None:
        self._image = msg
        self._image_received_at = monotonic()

    def _set_goal(self, text: str, task_id: str, metadata_json: str = "") -> None:
        goal = (text.strip(), task_id)
        if goal != self._goal:
            self._goal = goal
            self._next = _next_goals(metadata_json)
            self._judge.reset(goal[0])
            self._sure_score = 0.0
            self._checks = 0
            self._status = None

    def _search_cb(self, msg: String) -> None:
        status = json.loads(msg.data)
        if (status.get("goal", "").strip(), status.get("task_id")) == self._goal:
            self._sure_score = float(status.get("sure_score", 0.0))

    def _detect(
        self, image: np.ndarray, descriptions: list[str]
    ) -> tuple[dict[str, Detection], float]:
        start = perf_counter()
        detections = self._detector.detect_all(image, descriptions)
        latency_ms = (perf_counter() - start) * 1000.0
        return dict(zip(descriptions, detections, strict=True)), latency_ms

    def _tick(self) -> None:
        if self._pending is not None:
            goal, size, image_stamp, future = self._pending
            if not future.done():
                return
            self._pending = None
            if goal == self._goal:  # otherwise it is about the previous goal
                self._finish_check(size, image_stamp, future)
        now = monotonic()
        if self._status is not None:
            # Arrived: nothing left to detect, but a node that starts late should still learn it.
            if now - self._last_check_at >= self._period:
                self._last_check_at = now
                self._status_pub.publish(self._status)
            return
        if (
            not self._goal[0]
            or self._image is None
            or now - self._image_received_at > self._stale_image_timeout_sec
            or now - self._last_check_at < self._period
        ):
            return
        self._last_check_at = now
        try:
            image = ros_image_to_numpy(self._image)[..., :3]
        except ValueError as exc:
            self.get_logger().warning(str(exc))
            return
        size = (image.shape[1], image.shape[0])
        stamp = self._image.header.stamp
        self._pending = (
            self._goal,
            size,
            stamp.sec + stamp.nanosec * 1e-9,
            self._worker.submit(self._detect, image, [self._goal[0], *self._next]),
        )

    def _finish_check(self, size: tuple[int, int], image_stamp: float, future: Future[Any]) -> None:
        try:
            detections, latency_ms = future.result()
        except Exception as exc:
            self.get_logger().error(f"arrival check failed: {exc}")
            return
        detection = detections.pop(self._goal[0])
        distance = self._camera.distance(detection.box, *size)
        bearing = self._camera.bearing(detection.box)
        near = self._judge.update(
            detection.score,
            distance,
            bearing=bearing,
            pose=self._poses.at(image_stamp),
            sure_score=self._sure_score,
        )
        self._checks += 1

        msg = VLATaskStatusMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.instruction, msg.task_id = self._goal
        msg.vlm_name = "owlvit"
        msg.model_id = self._detector.model_id
        msg.success = self._judge.arrived
        msg.last_check_success = near
        msg.confidence = detection.score
        msg.answer_text = self._judge.phase
        msg.consecutive_success = self._judge.consecutive
        msg.checks = self._checks
        msg.latency_ms = latency_ms
        msg.metadata_json = json.dumps(
            {
                "seen": self._judge.seen,
                "maybe": self._judge.maybe,
                "distance_m": round(distance, 2) if math.isfinite(distance) else None,
                "bearing_rad": round(bearing, 3),
                "image_stamp": image_stamp,
                "box": [round(v, 3) for v in detection.box],
                "others": self._others(detections, size),
            }
        )
        self._status_pub.publish(msg)
        if msg.success:
            self._status = msg

    def _others(self, detections: dict[str, Detection], size: tuple[int, int]) -> dict[str, float]:
        """The later goals that are in view too, with their scores."""

        config = self._judge.config
        return {
            goal: round(detection.score, 3)
            for goal, detection in detections.items()
            if detection.score >= config.min_score
            and config.min_m <= self._camera.distance(detection.box, *size) < math.inf
        }

    def destroy_node(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    spin_node(ArrivalNode, args)


if __name__ == "__main__":
    main()
