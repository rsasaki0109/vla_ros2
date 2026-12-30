"""SmolVLA or Evo-1 through a local vla.cpp server (https://github.com/VinRobotics/vla.cpp).

``vla-server`` runs the policy from a GGUF file, so the robot needs neither PyTorch nor
LeRobot. This adapter prepares the images and the prompt as the model expects and talks to
the server over ZeroMQ. State normalization and action un-normalization happen in the
server, with the statistics stored in the GGUF.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from numpy.typing import NDArray

from vla_ros2.adapters.evo1_vision import Evo1Vision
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
MAX_PROMPT_TOKENS = 48  # SmolVLA
# Evo-1: every image is IMAGE_TOKENS placeholders in a prompt of at most PROMPT_LENGTH tokens.
EVO1_VIEWS = 3
EVO1_IMAGE_TOKEN = "<IMG_CONTEXT>"
EVO1_IMAGE_TOKENS = 256
EVO1_PROMPT_LENGTH = 1024
_ENCODING_F32_RGB_01 = 2
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass(frozen=True)
class _Model:
    title: str
    tokenizer: str
    image_size: int
    state_width: int  # the server wants the state padded to this
    max_images: int | None = None


MODELS = {
    "smolvla": _Model("SmolVLA", "HuggingFaceTB/SmolVLM2-500M-Instruct", 512, 32),
    "evo1": _Model("Evo-1", "OpenGVLab/InternVL3-1B", 448, 24, max_images=EVO1_VIEWS),
}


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
            ("precomputed_img_emb", 6, field_type.TYPE_FLOAT, True),
            ("precomputed_img_emb_n_views", 7, field_type.TYPE_UINT32, False),
            ("attention_mask", 8, field_type.TYPE_UINT32, True),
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


def _resize(image: NDArray[np.float32], height: int, width: int) -> NDArray[np.float32]:
    """Bilinear, half-pixel centers, no antialiasing (torch ``interpolate``, OpenCV)."""

    if image.shape[:2] == (height, width):
        return image
    low, high, weight = _axis_weights(image.shape[0], height)
    weight = weight[:, None, None]
    image = image[low] * (1 - weight) + image[high] * weight
    low, high, weight = _axis_weights(image.shape[1], width)
    weight = weight[None, :, None]
    resized: NDArray[np.float32] = image[:, low] * (1 - weight) + image[:, high] * weight
    return resized


def resize_with_pad(image: NDArray[np.float32], size: int) -> NDArray[np.float32]:
    """Fit an HWC image into ``size`` x ``size``, padding the left and top with zeros.

    Matches LeRobot's SmolVLA ``resize_with_pad``.
    """

    height, width = image.shape[:2]
    ratio = max(height, width) / size
    new_height, new_width = max(int(height / ratio), 1), max(int(width / ratio), 1)
    padded = np.zeros((size, size, 3), dtype=np.float32)
    padded[size - new_height :, size - new_width :] = _resize(image, new_height, new_width)
    return padded


class VlaCppAdapter(VLAAdapter):
    """Client for a local ``vla-server`` that serves a SmolVLA or Evo-1 GGUF."""

    name = "vla-cpp"

    def __init__(
        self,
        *,
        model: str = "smolvla",
        action_dim: int | None = None,
        state_dim: int | None = None,
        address: str = DEFAULT_ADDRESS,
        image_keys: Sequence[str] = ("primary",),
        state_key: str = "state",
        tokenizer: str | None = None,
        timeout_sec: float = 10.0,
        # Evo-1 only: encode the images here on OpenVINO, from the GGUF that vla-server serves.
        vision_gguf: str | None = None,
        vision_threads: int | None = None,
        action_space: ActionSpace = "custom",
        control_hz: float | None = None,
        # The node always passes these; device and checkpoint are chosen by vla-server.
        device: str | None = None,
        pretrained: str | None = None,
        unnorm_key: str | None = None,
    ) -> None:
        if model not in MODELS:
            # The server does not report which model it serves.
            msg = f"model must be one of {sorted(MODELS)}, got {model!r}"
            raise ConfigurationError(msg)
        profile = MODELS[model]
        if action_dim is None or state_dim is None:
            # The server pads both and cannot report the real sizes.
            msg = "the vla.cpp adapter needs action_dim and state_dim of the served checkpoint"
            raise ConfigurationError(msg)
        if not 1 <= state_dim <= profile.state_width:
            msg = f"state_dim must be in [1, {profile.state_width}], got {state_dim}"
            raise ConfigurationError(msg)
        if isinstance(image_keys, str) or not image_keys:
            msg = "image_keys must be a non-empty list of observation image names"
            raise ConfigurationError(msg)
        if profile.max_images is not None and len(image_keys) > profile.max_images:
            msg = f"{profile.title} takes at most {profile.max_images} images"
            raise ConfigurationError(msg)
        if timeout_sec <= 0:
            msg = "timeout_sec must be positive"
            raise ConfigurationError(msg)
        if vision_gguf is not None and model != "evo1":
            msg = "vision_gguf is only supported with model='evo1'"
            raise ConfigurationError(msg)
        if vision_threads is not None and (vision_gguf is None or vision_threads < 1):
            msg = "vision_threads needs vision_gguf and must be at least 1"
            raise ConfigurationError(msg)
        _check_local(address)

        self._zmq, tokenizers = _import_dependencies()
        tokenizer = tokenizer or profile.tokenizer
        if Path(tokenizer).is_file():
            loaded = tokenizers.Tokenizer.from_file(tokenizer)
        else:
            loaded = tokenizers.Tokenizer.from_pretrained(tokenizer)
        # tokenizers 1.0 moved encode() to the object returned by compile().
        self._tokenizer = loaded.compile() if hasattr(loaded, "compile") else loaded

        self._vision = Evo1Vision(vision_gguf, threads=vision_threads) if vision_gguf else None

        self._model = model
        self._profile = profile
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
                description=(
                    f"{profile.title} action from vla.cpp; semantics are checkpoint specific."
                ),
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
        padded = np.zeros(self._profile.state_width, dtype=np.float32)
        padded[: state.size] = state
        return padded

    def _image(self, observation: VLAObservation, key: str) -> NDArray[np.float32]:
        image = observation.images.get(key)
        if image is None:
            msg = f"observation has no image {key!r}; got {sorted(observation.images)}"
            raise ValueError(msg)
        pixels = _to_rgb01(image, key=key)
        size = self._profile.image_size
        if self._model == "evo1":
            # Stretched, and with red and blue swapped, as in Evo-1's own evaluation.
            return np.ascontiguousarray(_resize(pixels, size, size)[..., ::-1])
        return resize_with_pad(pixels, size)

    def _tokens(self, prompt: str) -> list[int]:
        encoding = self._tokenizer.encode(prompt)
        # tokenizer.json may enable padding; the server wants the real tokens only.
        return [t for t, used in zip(encoding.ids, encoding.attention_mask, strict=True) if used]

    def _add_evo1_prompt(self, request: Any, instruction: str, views: int) -> None:
        image = f"<img>{EVO1_IMAGE_TOKEN * EVO1_IMAGE_TOKENS}</img>"
        prompt = "".join(f"Image-{i + 1}: {image}\n" for i in range(EVO1_VIEWS))
        tokens = self._tokens(prompt + instruction.strip())[:EVO1_PROMPT_LENGTH]
        image_token = self._tokenizer.token_to_id(EVO1_IMAGE_TOKEN)
        positions = [i for i, token in enumerate(tokens) if token == image_token]
        if len(positions) != EVO1_VIEWS * EVO1_IMAGE_TOKENS:
            msg = "the tokenizer does not produce Evo-1 image tokens; use OpenGVLab/InternVL3-1B"
            raise AdapterError(msg)
        mask = [1] * len(tokens) + [0] * (EVO1_PROMPT_LENGTH - len(tokens))
        for position in positions[views * EVO1_IMAGE_TOKENS :]:
            mask[position] = 0
        request.lang_tokens.extend(tokens)
        request.attention_mask.extend(mask)

    def _build_request(self, observation: VLAObservation) -> Any:
        request = _messages()[0]()
        size = self._profile.image_size
        images = [self._image(observation, key) for key in self.image_keys]
        views = len(images)
        if self._model == "evo1":
            # Always three views; the unused ones are black and masked.
            if self._vision is not None:
                features = [self._vision.encode(pixels) for pixels in images]
                features += [self._vision.blank] * (EVO1_VIEWS - views)
                request.precomputed_img_emb.extend(np.concatenate(features).reshape(-1).tolist())
                request.precomputed_img_emb_n_views = EVO1_VIEWS
                images = []
            else:
                blank = np.zeros((size, size, 3), dtype=np.float32)
                images += [blank] * (EVO1_VIEWS - views)
            self._add_evo1_prompt(request, observation.instruction, views)
        else:
            prompt = observation.instruction
            if not prompt.endswith("\n"):
                prompt += "\n"
            request.lang_tokens.extend(self._tokens(prompt)[:MAX_PROMPT_TOKENS])
        for pixels in images:
            request.images.add(
                encoding=_ENCODING_F32_RGB_01, height=size, width=size, data=pixels.tobytes()
            )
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
