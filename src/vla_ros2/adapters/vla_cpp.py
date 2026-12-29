"""SmolVLA through a vla.cpp server (https://github.com/VinRobotics/vla.cpp) on this machine.

``vla-server`` runs the policy from a GGUF file, so the robot needs neither PyTorch nor
LeRobot. This adapter does what LeRobot's preprocessor does for SmolVLA (resize with
padding, newline-terminated prompt) and talks to the server over ZeroMQ. State
normalization and action un-normalization happen in the server, with the statistics
stored in the GGUF.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from numpy.typing import NDArray

from vla_ros2.core.errors import AdapterError, ConfigurationError, MissingDependencyError
from vla_ros2.core.model import VLAAdapter
from vla_ros2.core.types import (
    ActionSpace,
    ActionSpec,
    ChunkContinuation,
    VLAAction,
    VLAActionChunk,
    VLAObservation,
)

DEFAULT_ADDRESS = "tcp://127.0.0.1:5555"
DEFAULT_TOKENIZER = "HuggingFaceTB/SmolVLM2-500M-Instruct"
IMAGE_SIZE = 512
MAX_STATE_DIM = 32
MAX_PROMPT_TOKENS = 48
_ENCODING_F32_RGB_01 = 2
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _import_dependencies() -> tuple[Any, Any]:
    try:
        import google.protobuf  # noqa: F401
        import tokenizers
        import zmq
    except ImportError as exc:
        msg = (
            "The vla.cpp adapter requires pyzmq, protobuf and tokenizers. "
            'Install them with: pip install "vla_ros2[vla-cpp]"'
        )
        raise MissingDependencyError(msg) from exc
    return zmq, tokenizers


@lru_cache(maxsize=1)
def _messages() -> tuple[Any, Any]:
    """Build the PredictRequest / PredictResponse classes.

    The fields used here from ``src/serving/vla.proto`` of vla.cpp v1.0.0. They are declared
    in code because generated ``_pb2`` files only load on matching protobuf versions.
    """

    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    field_type = descriptor_pb2.FieldDescriptorProto
    layout: dict[str, tuple[tuple[str, int, int, bool], ...]] = {
        "Image": (
            # An enum in vla.proto; int32 has the same wire format.
            ("encoding", 1, field_type.TYPE_INT32, False),
            ("height", 2, field_type.TYPE_UINT32, False),
            ("width", 3, field_type.TYPE_UINT32, False),
            ("data", 4, field_type.TYPE_BYTES, False),
        ),
        "RtcGuidance": (
            ("prev_chunk", 1, field_type.TYPE_FLOAT, True),
            ("inference_delay", 2, field_type.TYPE_UINT32, False),
            ("execution_horizon", 3, field_type.TYPE_UINT32, False),
        ),
        "PredictRequest": (
            ("images", 1, field_type.TYPE_MESSAGE, True),
            ("lang_tokens", 2, field_type.TYPE_INT32, True),
            ("state", 3, field_type.TYPE_FLOAT, True),
            # Not sent by the adapter; scripts/compare_smolvla_backends.py fixes it.
            ("noise", 4, field_type.TYPE_FLOAT, True),
            ("request_id", 5, field_type.TYPE_UINT64, False),
            ("rtc", 9, field_type.TYPE_MESSAGE, False),
        ),
        "PredictResponse": (
            ("request_id", 1, field_type.TYPE_UINT64, False),
            ("action_chunk", 2, field_type.TYPE_FLOAT, True),
            ("chunk_size", 3, field_type.TYPE_UINT32, False),
            ("action_dim", 4, field_type.TYPE_UINT32, False),
            ("latency_ms_total", 5, field_type.TYPE_FLOAT, False),
            ("error", 7, field_type.TYPE_STRING, False),
        ),
    }
    package = "vla_ros2.vla_cpp"
    file_proto = descriptor_pb2.FileDescriptorProto(
        name="vla_ros2/vla_cpp.proto", package=package, syntax="proto3"
    )
    for message_name, fields in layout.items():
        message = file_proto.message_type.add(name=message_name)
        for name, number, kind, repeated in fields:
            field = message.field.add(name=name, number=number, type=kind)
            field.label = field_type.LABEL_REPEATED if repeated else field_type.LABEL_OPTIONAL
            if kind == field_type.TYPE_MESSAGE:
                field.type_name = f".{package}.{'RtcGuidance' if name == 'rtc' else 'Image'}"

    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)

    def message_class(name: str) -> Any:
        descriptor = pool.FindMessageTypeByName(f"{package}.{name}")
        if hasattr(message_factory, "GetMessageClass"):
            return message_factory.GetMessageClass(descriptor)
        return message_factory.MessageFactory(pool).GetPrototype(descriptor)  # protobuf < 4.22

    return message_class("PredictRequest"), message_class("PredictResponse")


def _check_local(address: str) -> None:
    parts = urlsplit(address)
    if parts.scheme == "ipc" or (parts.scheme == "tcp" and parts.hostname in _LOCAL_HOSTS):
        return
    msg = (
        f"vla.cpp server address {address!r} is not on this machine; vla_ros2 supports "
        "on-robot inference only (use tcp://127.0.0.1:<port> or ipc://<path>)"
    )
    raise ConfigurationError(msg)


def _to_rgb01(image: Any, *, key: str) -> NDArray[np.float32]:
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        msg = f"image {key!r} must be HWC RGB, got shape {array.shape}"
        raise ValueError(msg)
    if array.dtype == np.uint8:
        return array.astype(np.float32) / 255.0
    if not np.issubdtype(array.dtype, np.floating):
        msg = f"image {key!r} must be uint8 or float in [0, 1], got {array.dtype}"
        raise ValueError(msg)
    if not (float(array.min()) >= 0.0 and float(array.max()) <= 1.0):
        msg = f"float image {key!r} must be in [0, 1]"
        raise ValueError(msg)
    return array.astype(np.float32)


def _axis_weights(source: int, target: int) -> tuple[Any, Any, NDArray[np.float32]]:
    position = np.clip((np.arange(target) + 0.5) * source / target - 0.5, 0.0, source - 1)
    low = np.floor(position).astype(np.intp)
    return low, np.minimum(low + 1, source - 1), (position - low).astype(np.float32)


def resize_with_pad(image: NDArray[np.float32], size: int) -> NDArray[np.float32]:
    """Fit an HWC image into ``size`` x ``size``, padding the left and top with zeros.

    Matches LeRobot's SmolVLA ``resize_with_pad`` (bilinear, half-pixel centers, no
    antialiasing).
    """

    height, width = image.shape[:2]
    ratio = max(height, width) / size
    new_height, new_width = max(int(height / ratio), 1), max(int(width / ratio), 1)
    if (new_height, new_width) != (height, width):
        low, high, weight = _axis_weights(height, new_height)
        weight = weight[:, None, None]
        image = image[low] * (1 - weight) + image[high] * weight
        low, high, weight = _axis_weights(width, new_width)
        weight = weight[None, :, None]
        image = image[:, low] * (1 - weight) + image[:, high] * weight
    padded = np.zeros((size, size, 3), dtype=np.float32)
    padded[size - new_height :, size - new_width :] = image
    return padded


class VlaCppAdapter(VLAAdapter):
    """Client for a local ``vla-server`` that serves a SmolVLA GGUF."""

    name = "vla-cpp"

    def __init__(
        self,
        *,
        action_dim: int | None = None,
        state_dim: int | None = None,
        address: str = DEFAULT_ADDRESS,
        image_keys: Sequence[str] = ("primary",),
        state_key: str = "state",
        tokenizer: str = DEFAULT_TOKENIZER,
        timeout_sec: float = 10.0,
        action_space: ActionSpace = "custom",
        control_hz: float | None = None,
        # The node always passes these; device and checkpoint are chosen by vla-server.
        device: str | None = None,
        pretrained: str | None = None,
        unnorm_key: str | None = None,
    ) -> None:
        if action_dim is None or state_dim is None:
            # The server pads both to 32 and cannot report the real sizes.
            msg = "the vla.cpp adapter needs action_dim and state_dim of the served checkpoint"
            raise ConfigurationError(msg)
        if not 1 <= state_dim <= MAX_STATE_DIM:
            msg = f"state_dim must be in [1, {MAX_STATE_DIM}], got {state_dim}"
            raise ConfigurationError(msg)
        if isinstance(image_keys, str) or not image_keys:
            msg = "image_keys must be a non-empty list of observation image names"
            raise ConfigurationError(msg)
        if timeout_sec <= 0:
            msg = "timeout_sec must be positive"
            raise ConfigurationError(msg)
        _check_local(address)

        self._zmq, tokenizers = _import_dependencies()
        if Path(tokenizer).is_file():
            loaded = tokenizers.Tokenizer.from_file(tokenizer)
        else:
            loaded = tokenizers.Tokenizer.from_pretrained(tokenizer)
        # tokenizers 1.0 moved encode() to the object returned by compile().
        self._tokenizer = loaded.compile() if hasattr(loaded, "compile") else loaded

        self.address = address
        self.image_keys = tuple(image_keys)
        self.state_key = state_key
        self.state_dim = int(state_dim)
        self.timeout_sec = float(timeout_sec)
        self._request_id = 0
        self._reply_width = 0

        zmq = self._zmq
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, int(self.timeout_sec * 1000))
        self._socket.setsockopt(zmq.SNDTIMEO, int(self.timeout_sec * 1000))
        # After a timeout, allow a new request and drop the late reply to the old one.
        self._socket.setsockopt(zmq.REQ_RELAXED, 1)
        self._socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self._socket.connect(address)

        super().__init__(
            name=self.name,
            model_id=f"vla.cpp@{address}",
            action_spec=ActionSpec(
                action_space=action_space,
                shape=(int(action_dim),),
                control_hz=control_hz,
                description="SmolVLA action from vla.cpp; semantics are checkpoint specific.",
            ),
            metadata={"address": address, "image_keys": self.image_keys, "state_key": state_key},
        )

    def close(self) -> None:
        self._socket.close()

    def _state(self, observation: VLAObservation) -> NDArray[np.float32]:
        if self.state_key not in observation.state:
            msg = f"observation has no state {self.state_key!r}; got {sorted(observation.state)}"
            raise ValueError(msg)
        state = np.asarray(observation.state[self.state_key], dtype=np.float32).reshape(-1)
        if state.size != self.state_dim:
            msg = f"state {self.state_key!r} has {state.size} values, expected {self.state_dim}"
            raise ValueError(msg)
        padded = np.zeros(MAX_STATE_DIM, dtype=np.float32)
        padded[: state.size] = state
        return padded

    def _build_request(self, observation: VLAObservation) -> Any:
        request = _messages()[0]()
        for key in self.image_keys:
            image = observation.images.get(key)
            if image is None:
                msg = f"observation has no image {key!r}; got {sorted(observation.images)}"
                raise ValueError(msg)
            pixels = resize_with_pad(_to_rgb01(image, key=key), IMAGE_SIZE)
            request.images.add(
                encoding=_ENCODING_F32_RGB_01,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                data=pixels.tobytes(),
            )
        prompt = observation.instruction
        if not prompt.endswith("\n"):
            prompt += "\n"
        encoding = self._tokenizer.encode(prompt)
        # tokenizer.json may enable padding; the server wants the real tokens only.
        tokens = [t for t, used in zip(encoding.ids, encoding.attention_mask, strict=True) if used]
        request.lang_tokens.extend(tokens[:MAX_PROMPT_TOKENS])
        request.state.extend(self._state(observation).tolist())
        self._request_id += 1
        request.request_id = self._request_id
        return request

    def _call(self, request: Any) -> Any:
        try:
            self._socket.send(request.SerializeToString())
            body = self._socket.recv()
        except self._zmq.Again as exc:
            msg = (
                f"no reply from vla-server at {self.address} within {self.timeout_sec:g} s; "
                "is it running?"
            )
            raise AdapterError(msg) from exc
        response = _messages()[1]()
        response.ParseFromString(body)
        if response.error:
            msg = f"vla-server error: {response.error}"
            raise AdapterError(msg)
        if response.request_id != request.request_id:
            msg = f"vla-server answered request {response.request_id}, not {request.request_id}"
            raise AdapterError(msg)
        return response

    @property
    def supports_rtc(self) -> bool:
        return True

    def predict_continuation(
        self, observation: VLAObservation, previous: ChunkContinuation
    ) -> VLAActionChunk:
        return self._predict(observation, previous)

    def predict_observation(self, observation: VLAObservation) -> VLAActionChunk:
        return self._predict(observation, None)

    def _predict(
        self, observation: VLAObservation, previous: ChunkContinuation | None
    ) -> VLAActionChunk:
        request = self._build_request(observation)
        if previous is not None:
            # Rows go back in the width the server replied with, padded with zeros.
            steps, dims = previous.actions.shape
            rows = np.zeros((steps, max(self._reply_width, dims)), dtype=np.float32)
            rows[:, :dims] = previous.actions
            request.rtc.prev_chunk.extend(rows.reshape(-1).tolist())
            request.rtc.inference_delay = previous.inference_delay
            request.rtc.execution_horizon = previous.execution_horizon
        response = self._call(request)
        data = np.asarray(response.action_chunk, dtype=np.float32)
        rows, width = response.chunk_size, response.action_dim
        action_dim = self.action_spec.shape[0]
        if rows < 1 or data.size != rows * width or width < action_dim:
            msg = (
                f"vla-server returned {data.size} values as {rows} x {width}, "
                f"expected at least {action_dim} per action"
            )
            raise AdapterError(msg)
        self._reply_width = width
        data = data.reshape(rows, width)[:, :action_dim]
        if not np.isfinite(data).all():
            msg = "vla-server returned a non-finite action"
            raise AdapterError(msg)
        control_hz = self.action_spec.control_hz
        return VLAActionChunk(
            actions=[
                VLAAction(
                    data=row,
                    spec=self.action_spec,
                    dt=1.0 / control_hz if control_hz else None,
                    chunk_index=index,
                )
                for index, row in enumerate(data)
            ],
            metadata={
                "model": self.model_id,
                "adapter": type(self).__name__,
                "chunk_size": rows,
                "server_latency_ms": response.latency_ms_total,
            },
        )
