"""Example bridge: ``eef_delta`` actions on /vla/action to MoveIt Servo twist commands.

Servo drops commands older than its ``incoming_command_timeout`` (0.1 s by default), which is
shorter than the interval between most policies' actions. The bridge therefore repeats the
current velocity at ``publish_hz``, and is itself responsible for stopping when actions stop.
If the bridge dies, the repeats end and Servo's own timeout stops the arm.
"""

from __future__ import annotations

import math
from contextlib import suppress
from time import monotonic

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from vla_ros2_msgs.msg import VLAAction

from vla_ros2_ros.action_parse import parse_action_fields
from vla_ros2_ros.qos import action_qos
from vla_ros2_ros.servo_command import RejectedAction, ServoCommand, servo_command

_STOP_MESSAGES = 10


class VLAServoBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_servo_bridge_node")
        self._action_topic = str(self.declare_parameter("action_topic", "/vla/action").value)
        servo_topic = str(
            self.declare_parameter("servo_topic", "/servo_node/delta_twist_cmds").value
        )
        preview_topic = str(
            self.declare_parameter("preview_topic", "/vla/bridge/servo_preview").value
        )
        # Must be a real boolean: a string such as "false" is refused by rclpy.
        self._enabled = bool(self.declare_parameter("enable_actuation", False).value)
        self._command_frame = str(self.declare_parameter("command_frame", "").value)
        self._max_linear = self._positive("max_linear_velocity", 0.05)
        self._max_angular = self._positive("max_angular_velocity", 0.25)
        self._timeout = self._positive("action_timeout_sec", 0.3)
        publish_hz = self._positive("publish_hz", 50.0)

        self._topic = servo_topic if self._enabled else preview_topic
        self._publisher = self.create_publisher(TwistStamped, self._topic, 10)
        self._command: ServoCommand | None = None
        self._command_at = 0.0
        self._stops_left = 0
        self._frame_id = ""
        self.create_subscription(VLAAction, self._action_topic, self._action_cb, action_qos(1))
        self.create_timer(1.0 / publish_hz, self._tick)
        self.get_logger().info(
            f"{self._action_topic} -> {self._topic}; "
            f"actuation {'ENABLED' if self._enabled else 'disabled (preview only)'}; "
            f"limits {self._max_linear:g} m/s, {self._max_angular:g} rad/s"
        )

    def _positive(self, name: str, default: float) -> float:
        value = float(self.declare_parameter(name, default).value)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number, got {value}")
        return value

    def _action_cb(self, msg: VLAAction) -> None:
        parsed = parse_action_fields(
            model_name=msg.model_name,
            adapter_name=msg.adapter_name,
            action_space=msg.action_space,
            control_mode=msg.control_mode,
            frame_id=msg.frame_id,
            dt=msg.dt,
            data=list(msg.data),
            names=list(msg.names),
            metadata_json=msg.metadata_json,
        )
        if not self._enabled:
            parsed.metadata.pop("dry_run", None)  # A preview is for exactly this case.
        try:
            command = servo_command(
                parsed,
                max_linear=self._max_linear,
                max_angular=self._max_angular,
                command_frame=self._command_frame,
            )
        except RejectedAction as exc:
            self.get_logger().warning(f"action rejected: {exc}", throttle_duration_sec=2.0)
            self._stop()
            return
        if command.clipped:
            self.get_logger().warning("velocity limit reached", throttle_duration_sec=2.0)
        self._command, self._command_at = command, monotonic()
        self._frame_id = command.frame_id
        self._publish(command)

    def _tick(self) -> None:
        if self._command is not None and monotonic() - self._command_at > self._timeout:
            self.get_logger().warning(f"no action for {self._timeout:g} s; stopping")
            self._stop()
        if self._command is not None:
            self._publish(self._command)
        elif self._stops_left > 0:
            self._stops_left -= 1
            self._publish(None)

    def _stop(self) -> None:
        """Send zero velocity for a few periods, then nothing."""

        if self._command is not None:
            self._command = None
            self._stops_left = _STOP_MESSAGES

    def _publish(self, command: ServoCommand | None) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        if command is not None:
            msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = command.linear
            msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = command.angular
        self._publisher.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VLAServoBridgeNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            with suppress(Exception):
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
