from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from time import perf_counter
from typing import Any

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction as VLAActionMsg
from vla_ros2_msgs.msg import VLAActionChunk as VLAActionChunkMsg
from vla_ros2_msgs.msg import VLAInstruction as VLAInstructionMsg
from vla_ros2_msgs.msg import VLAStatus as VLAStatusMsg

from vla_ros2 import load_model
from vla_ros2.core.types import (
    ChunkContinuation,
    VLAAction,
    VLAActionChunk,
    VLAObservation,
)
from vla_ros2.runtime.chunking import ActionChunkBuffer, refill_threshold
from vla_ros2.runtime.diagnostics import RuntimeDiagnostics
from vla_ros2.runtime.guard import (
    ActionClipGuard,
    WatchdogConfig,
    WatchdogStatus,
    evaluate_watchdog,
)
from vla_ros2_ros.converters import action_to_msg, chunk_to_msg, ros_image_to_numpy, status_to_msg
from vla_ros2_ros.params import RuntimeNodeParams
from vla_ros2_ros.qos import action_qos, image_qos, instruction_qos, status_qos


class VLARuntimeNode(Node):
    def __init__(self) -> None:
        super().__init__("vla_runtime_node")
        self._declare_parameters()
        self.params = self._read_params()
        self._latest_image: Image | None = None
        self._latest_instruction: str | None = None
        self._latest_instruction_task_id = ""
        self._latest_instruction_metadata: dict[str, Any] = {}
        self._latest_instruction_source = "none"
        self._latest_joint_state: JointState | None = None
        self._latest_image_received_at: float | None = None
        # Further cameras by image name: (message, receive time).
        self._extra_images: dict[str, tuple[Image, float]] = {}
        self._latest_instruction_received_at: float | None = None
        self._pending: Future[VLAAction | VLAActionChunk] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._chunk_buffer = ActionChunkBuffer()
        self._pending_observed_tick = 0
        self._discard_pending = False
        self._latencies_ms: list[float] = []
        self._inferences = 0
        self._dropped_frames = 0
        self._status_text = "starting"
        self._clip_guard = ActionClipGuard(
            action_low=self.params.action_low or None,
            action_high=self.params.action_high or None,
        )

        model_kwargs: dict[str, Any] = {
            "device": self.params.device,
            "pretrained": self.params.pretrained,
            "unnorm_key": self.params.unnorm_key,
        }
        if self.params.model_name == "dummy" and self.params.runtime == "local":
            model_kwargs = {}
        if self.params.async_chunks and self.params.model_name in {"smolvla", "pi0"}:
            model_kwargs["return_action_chunk"] = True
        if self.params.model_kwargs_json:
            extra = json.loads(self.params.model_kwargs_json)
            if not isinstance(extra, dict):
                msg = "model_kwargs_json must be a JSON object"
                raise ValueError(msg)
            model_kwargs.update(extra)
        self.model = load_model(self.params.model_name, runtime=self.params.runtime, **model_kwargs)
        if self.params.rtc_overlap_steps > 0 and not (
            self.params.async_chunks and self.model.supports_rtc
        ):
            msg = "rtc_overlap_steps needs async_chunks and a model that supports it"
            raise ValueError(msg)

        self.create_subscription(Image, self.params.image_topic, self._image_cb, image_qos())
        for name, topic in self.params.extra_image_topics.items():
            self.create_subscription(Image, topic, partial(self._extra_image_cb, name), image_qos())
        self._create_instruction_subscription()
        self.create_subscription(
            JointState,
            self.params.joint_state_topic,
            self._joint_state_cb,
            action_qos(self.params.max_queue_size),
        )
        self.action_pub = self.create_publisher(
            VLAActionMsg,
            self.params.action_topic,
            action_qos(self.params.max_queue_size),
        )
        self.chunk_pub = self.create_publisher(
            VLAActionChunkMsg,
            self.params.action_chunk_topic,
            action_qos(self.params.max_queue_size),
        )
        self.status_pub = self.create_publisher(
            VLAStatusMsg,
            self.params.status_topic,
            status_qos(self.params.max_queue_size),
        )
        self.diagnostics_pub = self.create_publisher(
            DiagnosticArray,
            self.params.diagnostics_topic,
            status_qos(self.params.max_queue_size),
        )
        self.timer = self.create_timer(1.0 / self.params.control_hz, self._tick)
        self._status_text = "ready"
        self.get_logger().info(
            f"vla_runtime_node ready: model={self.params.model_name} "
            f"runtime={self.params.runtime} dry_run={self.params.dry_run}"
        )

    def _create_instruction_subscription(self) -> None:
        qos = instruction_qos(self.params.max_queue_size)
        msg_type = self.params.instruction_msg_type
        if msg_type == "string":
            self.create_subscription(
                String,
                self.params.instruction_topic,
                self._instruction_cb,
                qos,
            )
            return
        if msg_type in {"vla_instruction", "vla_ros2_msgs/VLAInstruction"}:
            self.create_subscription(
                VLAInstructionMsg,
                self.params.instruction_topic,
                self._vla_instruction_cb,
                qos,
            )
            return
        msg = (
            "instruction_msg_type must be 'string', 'vla_instruction', or "
            "'vla_ros2_msgs/VLAInstruction'"
        )
        raise ValueError(msg)

    def _declare_parameters(self) -> None:
        defaults: dict[str, Any] = {
            "model_name": "dummy",
            "runtime": "local",
            "dry_run": True,
            "instruction_msg_type": "string",
            "image_topic": "/camera/image_raw",
            "instruction_topic": "/vla/instruction",
            "joint_state_topic": "/joint_states",
            "action_topic": "/vla/action",
            "action_chunk_topic": "/vla/action_chunk",
            "status_topic": "/vla/status",
            "diagnostics_topic": "/diagnostics",
            "publish_action_chunk": True,
            "publish_diagnostics": True,
            "publish_actions_in_dry_run": False,
            "control_hz": 5.0,
            "max_queue_size": 1,
            "require_image": False,
            "stale_image_timeout_sec": 1.0,
            "stale_instruction_timeout_sec": 5.0,
            "clip_actions": True,
            "action_low": "",
            "action_high": "",
            "device": "cuda:0",
            "pretrained": "openvla/openvla-7b",
            "unnorm_key": "bridge_orig",
            # Execute one buffered chunk action per tick and infer the next chunk in
            # the background (see vla_ros2.runtime.chunking). Off keeps the original
            # one-inference-per-published-action loop.
            "async_chunks": False,
            # Request the next chunk when this many actions remain; -1 = derive from
            # measured inference latency.
            "chunk_refill_steps": -1,
            # Real-Time Chunking: request the next chunk this many steps earlier and let
            # it continue the current plan, so the action does not jump. 0 = off.
            "rtc_overlap_steps": 0,
            # Extra adapter kwargs as a JSON object, e.g. '{"chunk_size": 10}'.
            "model_kwargs_json": "",
            # Cameras besides image_topic (which the model sees as "primary"), as a JSON
            # object from image name to topic, e.g. '{"wrist": "/wrist/image_raw"}'.
            # All of them are required, and the oldest one counts for the stale check.
            "extra_image_topics_json": "",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    @staticmethod
    def _parse_extra_image_topics(value: str) -> dict[str, str]:
        topics = json.loads(value) if value else {}
        if not isinstance(topics, dict) or not all(
            isinstance(topic, str) and topic for topic in topics.values()
        ):
            raise ValueError("extra_image_topics_json must map image names to topics")
        if "primary" in topics:
            raise ValueError("the 'primary' image comes from image_topic")
        return topics

    def _read_params(self) -> RuntimeNodeParams:
        def value(name: str) -> Any:
            return self.get_parameter(name).value

        def as_bool(name: str) -> bool:
            raw = value(name)
            if isinstance(raw, str):
                return raw.lower() in {"1", "true", "yes", "on"}
            return bool(raw)

        def as_float_tuple(name: str) -> tuple[float, ...]:
            raw = value(name)
            if raw is None:
                return ()
            if isinstance(raw, str):
                return tuple(float(item.strip()) for item in raw.split(",") if item.strip())
            if isinstance(raw, (list, tuple)):
                return tuple(float(item) for item in raw)
            return (float(raw),)

        return RuntimeNodeParams(
            model_name=str(value("model_name")),
            runtime=str(value("runtime")),
            dry_run=as_bool("dry_run"),
            instruction_msg_type=str(value("instruction_msg_type")),
            image_topic=str(value("image_topic")),
            instruction_topic=str(value("instruction_topic")),
            joint_state_topic=str(value("joint_state_topic")),
            action_topic=str(value("action_topic")),
            action_chunk_topic=str(value("action_chunk_topic")),
            status_topic=str(value("status_topic")),
            diagnostics_topic=str(value("diagnostics_topic")),
            publish_action_chunk=as_bool("publish_action_chunk"),
            publish_diagnostics=as_bool("publish_diagnostics"),
            publish_actions_in_dry_run=as_bool("publish_actions_in_dry_run"),
            control_hz=float(value("control_hz")),
            max_queue_size=int(value("max_queue_size")),
            require_image=as_bool("require_image"),
            stale_image_timeout_sec=float(value("stale_image_timeout_sec")),
            stale_instruction_timeout_sec=float(value("stale_instruction_timeout_sec")),
            clip_actions=as_bool("clip_actions"),
            action_low=as_float_tuple("action_low"),
            action_high=as_float_tuple("action_high"),
            device=str(value("device")),
            pretrained=str(value("pretrained")),
            unnorm_key=str(value("unnorm_key")),
            async_chunks=as_bool("async_chunks"),
            chunk_refill_steps=int(value("chunk_refill_steps")),
            rtc_overlap_steps=int(value("rtc_overlap_steps")),
            model_kwargs_json=str(value("model_kwargs_json") or ""),
            extra_image_topics=self._parse_extra_image_topics(
                str(value("extra_image_topics_json") or "")
            ),
        )

    def _image_cb(self, msg: Image) -> None:
        if self._pending is not None and not self._pending.done():
            self._dropped_frames += 1
        self._latest_image = msg
        self._latest_image_received_at = perf_counter()

    def _extra_image_cb(self, name: str, msg: Image) -> None:
        self._extra_images[name] = (msg, perf_counter())

    def _image_age_sec(self) -> float | None:
        """Age of the oldest camera image; ``None`` if a required one never came."""

        received = [at for _, at in self._extra_images.values()]
        if self._latest_image_received_at is not None:
            received.append(self._latest_image_received_at)
        elif self.params.require_image:
            return None
        return self._age_sec(min(received, default=None))

    def _instruction_cb(self, msg: String) -> None:
        self._set_instruction(
            text=msg.data,
            task_id="",
            metadata={},
            source="std_msgs/String",
        )

    def _vla_instruction_cb(self, msg: VLAInstructionMsg) -> None:
        self._set_instruction(
            text=msg.text,
            task_id=msg.task_id,
            metadata=self._parse_metadata_json(msg.metadata_json),
            source="vla_ros2_msgs/VLAInstruction",
        )

    def _set_instruction(
        self,
        *,
        text: str,
        task_id: str,
        metadata: dict[str, Any],
        source: str,
    ) -> None:
        if text != self._latest_instruction:
            # Drop actions planned for the old instruction, in the buffer and in flight.
            self._chunk_buffer.clear()
            self._discard_pending = self.params.async_chunks and self._pending is not None
        self._latest_instruction = text
        self._latest_instruction_task_id = task_id
        self._latest_instruction_metadata = metadata
        self._latest_instruction_source = source
        self._latest_instruction_received_at = perf_counter()

    def _parse_metadata_json(self, value: str) -> dict[str, Any]:
        if not value:
            return {}
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            self.get_logger().warning(f"invalid instruction metadata_json: {exc}")
            return {"metadata_parse_error": str(exc), "metadata_json": value}
        if isinstance(parsed, dict):
            return parsed
        return {
            "metadata_parse_error": "metadata_json must decode to an object",
            "metadata_json": value,
        }

    def _joint_state_cb(self, msg: JointState) -> None:
        self._latest_joint_state = msg

    def _age_sec(self, received_at: float | None) -> float | None:
        if received_at is None:
            return None
        return max(0.0, perf_counter() - received_at)

    def _watchdog_status(self) -> WatchdogStatus:
        # Delegate to the pure, unit-tested staleness watchdog so the published status
        # text stays consistent with the core guard.
        return evaluate_watchdog(
            image_age_sec=self._image_age_sec(),
            instruction_age_sec=self._age_sec(self._latest_instruction_received_at),
            config=WatchdogConfig(
                require_image=self.params.require_image,
                stale_image_timeout_sec=self.params.stale_image_timeout_sec,
                stale_instruction_timeout_sec=self.params.stale_instruction_timeout_sec,
            ),
        )

    def _stale_reason(self) -> str | None:
        return self._watchdog_status().reason

    def _tick(self) -> None:
        if self.params.async_chunks:
            self._tick_async()
            return
        if self._pending is not None:
            if self._pending.done():
                future = self._pending
                self._pending = None
                self._handle_prediction(future)
            self._publish_status()
            self._publish_diagnostics()
            return
        if self._latest_instruction is None:
            self._status_text = "waiting for instruction"
            self._publish_status()
            self._publish_diagnostics()
            return
        stale_reason = self._stale_reason()
        if stale_reason is not None:
            self._status_text = stale_reason
            self._publish_status()
            self._publish_diagnostics()
            return
        try:
            observation = self._make_observation()
        except Exception as exc:
            self._status_text = f"waiting for valid observation: {exc}"
            self._publish_status()
            self._publish_diagnostics()
            return
        self._pending = self._executor.submit(self._predict_timed, observation)
        self._status_text = "inference pending"
        self._publish_status()
        self._publish_diagnostics()

    def _avg_latency_ms(self) -> float | None:
        return sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else None

    def _chunk_refill_threshold(self) -> int:
        if self.params.chunk_refill_steps >= 0:
            return self.params.chunk_refill_steps
        return refill_threshold(
            avg_latency_ms=self._avg_latency_ms(),
            control_hz=self.params.control_hz,
            margin_steps=max(1, self.params.rtc_overlap_steps),
        )

    def _tick_async(self) -> None:
        """One action per tick from the chunk buffer; infer the next chunk ahead of time."""

        if self._pending is not None and self._pending.done():
            future = self._pending
            self._pending = None
            discard, self._discard_pending = self._discard_pending, False
            prediction = None
            try:
                prediction = self._prepare_prediction(future.result())
            except Exception as exc:
                self._status_text = f"inference error: {exc}"
                self.get_logger().error(self._status_text)
            if prediction is not None and not discard:
                self._chunk_buffer.push(
                    prediction,
                    observed_tick=self._pending_observed_tick,
                    current_tick=self._chunk_buffer.executed,
                )
                threshold = self._chunk_refill_threshold()
                if self._chunk_buffer.remaining < threshold:
                    self.get_logger().warning(
                        f"chunk leaves {self._chunk_buffer.remaining} fresh steps but the next "
                        f"inference takes ~{threshold} ticks; output will starve. Use chunks "
                        "of at least 2x the inference latency in ticks or lower control_hz.",
                        throttle_duration_sec=10.0,
                    )
                if isinstance(prediction, VLAActionChunk) and self.params.publish_action_chunk:
                    self.chunk_pub.publish(
                        chunk_to_msg(
                            prediction,
                            stamp=self.get_clock().now().to_msg(),
                            model_name=self.model.name,
                            adapter_name=type(self.model).__name__,
                        )
                    )

        blocked_reason = None
        if self._latest_instruction is None:
            blocked_reason = "waiting for instruction"
        else:
            blocked_reason = self._stale_reason()
        if blocked_reason is not None:
            # Never keep executing a plan whose inputs went stale.
            self._chunk_buffer.clear()
            self._status_text = blocked_reason
            self._publish_status()
            self._publish_diagnostics()
            return

        observation_error = None
        if self._pending is None and self._chunk_buffer.needs_refill(
            self._chunk_refill_threshold()
        ):
            try:
                observation = self._make_observation()
            except Exception as exc:
                observation_error = f"waiting for valid observation: {exc}"
            else:
                previous = None
                if self.params.rtc_overlap_steps > 0:
                    previous = self._chunk_buffer.continuation(
                        avg_latency_ms=self._avg_latency_ms(),
                        control_hz=self.params.control_hz,
                        overlap_steps=self.params.rtc_overlap_steps,
                    )
                self._pending_observed_tick = self._chunk_buffer.executed
                self._pending = self._executor.submit(self._predict_timed, observation, previous)

        action = self._chunk_buffer.pop()
        if action is None:
            self._status_text = observation_error or "inference pending"
        elif self.params.dry_run and not self.params.publish_actions_in_dry_run:
            self._status_text = "dry_run: action suppressed"
        else:
            self.action_pub.publish(
                action_to_msg(
                    action,
                    stamp=self.get_clock().now().to_msg(),
                    model_name=self.model.name,
                    adapter_name=type(self.model).__name__,
                )
            )
            self._status_text = "ready"
        self._publish_status()
        self._publish_diagnostics()

    def _make_observation(self) -> VLAObservation:
        images: dict[str, Any] = {}
        if self._latest_image is not None:
            images["primary"] = ros_image_to_numpy(self._latest_image)
        for name, topic in self.params.extra_image_topics.items():
            if name not in self._extra_images:
                raise ValueError(f"no image {name!r} on {topic} yet")
            images[name] = ros_image_to_numpy(self._extra_images[name][0])
        state: dict[str, Any] = {}
        if self._latest_joint_state is not None:
            state["joint_names"] = list(self._latest_joint_state.name)
            state["joint_position"] = list(self._latest_joint_state.position)
            state["joint_velocity"] = list(self._latest_joint_state.velocity)
            if self.params.model_name == "smolvla":
                from vla_ros2.sim.gazebo_smolvla import gazebo_joints_to_smolvla_state

                proprio = gazebo_joints_to_smolvla_state(
                    list(self._latest_joint_state.name),
                    list(self._latest_joint_state.position),
                )
                state["state"] = proprio
                state["joint_positions"] = proprio
        return VLAObservation(
            instruction=self._latest_instruction or "",
            images=images,
            state=state,
            metadata={
                "dry_run": self.params.dry_run,
                "instruction_msg_type": self.params.instruction_msg_type,
                "instruction_source": self._latest_instruction_source,
                "task_id": self._latest_instruction_task_id,
                "instruction_metadata": self._latest_instruction_metadata,
            },
        )

    def _predict_timed(
        self, observation: VLAObservation, previous: ChunkContinuation | None = None
    ) -> VLAAction | VLAActionChunk:
        start = perf_counter()
        action = (
            self.model.predict(observation=observation)
            if previous is None
            else self.model.predict_continuation(observation, previous)
        )
        latency = (perf_counter() - start) * 1000.0
        self._latencies_ms.append(latency)
        self._inferences += 1
        if len(self._latencies_ms) > 100:
            self._latencies_ms.pop(0)
        return action

    def _handle_prediction(self, future: Future[VLAAction | VLAActionChunk]) -> None:
        try:
            prediction = self._prepare_prediction(future.result())
        except Exception as exc:
            self._status_text = f"inference error: {exc}"
            self.get_logger().error(self._status_text)
            return
        if self.params.dry_run and not self.params.publish_actions_in_dry_run:
            self._status_text = "dry_run: action suppressed"
            return
        stamp = self.get_clock().now().to_msg()
        if isinstance(prediction, VLAActionChunk):
            if self.params.publish_action_chunk:
                self.chunk_pub.publish(
                    chunk_to_msg(
                        prediction,
                        stamp=stamp,
                        model_name=self.model.name,
                        adapter_name=type(self.model).__name__,
                    )
                )
            self.action_pub.publish(
                action_to_msg(
                    prediction.actions[0],
                    stamp=stamp,
                    model_name=self.model.name,
                    adapter_name=type(self.model).__name__,
                )
            )
        else:
            self.action_pub.publish(
                action_to_msg(
                    prediction,
                    stamp=stamp,
                    model_name=self.model.name,
                    adapter_name=type(self.model).__name__,
                )
            )
        self._status_text = "ready"

    def _prepare_prediction(
        self, prediction: VLAAction | VLAActionChunk
    ) -> VLAAction | VLAActionChunk:
        if not self.params.clip_actions:
            self._clip_guard.check_finite(prediction)
            return prediction
        # Delegate the safety-critical clamp to the pure, unit-tested guard so the node
        # and the core share one implementation, one clip-rate definition, and one set of
        # diagnostics counters.
        return self._clip_guard.clip(prediction)

    def _publish_status(self) -> None:
        stamp = self.get_clock().now().to_msg()
        last_latency = self._latencies_ms[-1] if self._latencies_ms else 0.0
        avg_latency = (
            sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0
        )
        ready = self._status_text in {"ready", "dry_run: action suppressed"}
        self.status_pub.publish(
            status_to_msg(
                stamp=stamp,
                model_name=getattr(self, "model", None).name if hasattr(self, "model") else "",
                adapter_name=type(getattr(self, "model", object())).__name__,
                ready=ready,
                dry_run=self.params.dry_run,
                last_latency_ms=last_latency,
                avg_latency_ms=avg_latency,
                action_rate_hz=self.params.control_hz,
                dropped_frames=self._dropped_frames,
                status_text=self._status_text,
                metadata={
                    "runtime": self.params.runtime,
                    "instruction_msg_type": self.params.instruction_msg_type,
                    "instruction_source": self._latest_instruction_source,
                    "task_id": self._latest_instruction_task_id,
                    "publish_actions_in_dry_run": self.params.publish_actions_in_dry_run,
                    "publish_diagnostics": self.params.publish_diagnostics,
                    "require_image": self.params.require_image,
                    "stale_image_timeout_sec": self.params.stale_image_timeout_sec,
                    "stale_instruction_timeout_sec": self.params.stale_instruction_timeout_sec,
                    "clip_actions": self.params.clip_actions,
                    "clipped_actions": self._clip_guard.clipped_actions,
                    "rejected_predictions": self._clip_guard.rejected_predictions,
                    "image_age_sec": self._image_age_sec(),
                    "instruction_age_sec": self._age_sec(self._latest_instruction_received_at),
                    "pending_inference": self._pending is not None,
                    "inferences": self._inferences,
                    "async_chunks": self.params.async_chunks,
                    "rtc_overlap_steps": self.params.rtc_overlap_steps,
                    "chunk_buffer_remaining": self._chunk_buffer.remaining,
                    "chunk_starved_ticks": self._chunk_buffer.starved_ticks,
                    "chunk_stale_steps_dropped": self._chunk_buffer.stale_steps_dropped,
                    "chunks_received": self._chunk_buffer.chunks_received,
                },
            )
        )

    def _diagnostic_level(self) -> str:
        if self._status_text.startswith("inference error"):
            return "error"
        if self._status_text.startswith(("waiting", "stale")):
            return "warn"
        return "ok"

    def _build_diagnostics(self) -> RuntimeDiagnostics:
        # Merge the clip-rate counters, the staleness watchdog, and latency into one
        # pure, versioned record (the single source of truth for the /diagnostics payload).
        last_latency = self._latencies_ms[-1] if self._latencies_ms else None
        avg_latency = (
            sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else None
        )
        return RuntimeDiagnostics.from_parts(
            model=self.params.model_name,
            status_text=self._status_text,
            level=self._diagnostic_level(),
            clip_guard=self._clip_guard,
            watchdog=self._watchdog_status(),
            last_latency_ms=last_latency,
            avg_latency_ms=avg_latency,
            action_rate_hz=self.params.control_hz,
            dropped_frames=self._dropped_frames,
            pending_inference=self._pending is not None,
        )

    _LEVELS = {
        "ok": DiagnosticStatus.OK,
        "warn": DiagnosticStatus.WARN,
        "error": DiagnosticStatus.ERROR,
    }

    def _publish_diagnostics(self) -> None:
        if not self.params.publish_diagnostics:
            return
        stamp = self.get_clock().now().to_msg()
        record = self._build_diagnostics()
        status = DiagnosticStatus()
        status.name = "vla_ros2/vla_runtime_node"
        status.hardware_id = self.params.model_name
        status.level = self._LEVELS.get(record.level, DiagnosticStatus.OK)
        status.message = record.status_text
        values = [
            KeyValue(key="runtime", value=self.params.runtime),
            KeyValue(key="instruction_msg_type", value=self.params.instruction_msg_type),
            KeyValue(key="instruction_source", value=self._latest_instruction_source),
            KeyValue(key="task_id", value=self._latest_instruction_task_id),
            KeyValue(key="dry_run", value=str(self.params.dry_run)),
            KeyValue(
                key="publish_actions_in_dry_run",
                value=str(self.params.publish_actions_in_dry_run),
            ),
        ]
        values.extend(KeyValue(key=key, value=value) for key, value in record.to_key_values())
        status.values = values
        msg = DiagnosticArray()
        msg.header.stamp = stamp
        msg.status = [status]
        self.diagnostics_pub.publish(msg)

    def destroy_node(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VLARuntimeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
