from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import Any

import numpy as np

from vla_ros2.core.errors import MissingDependencyError
from vla_ros2.core.model import VLAAdapter
from vla_ros2.core.types import (
    ActionSpace,
    ActionSpec,
    ChunkContinuation,
    VLAAction,
    VLAActionChunk,
    VLAObservation,
)

DEFAULT_PRETRAINED = "lerobot/smolvla_base"

SMOLVLA_ACTION_SPEC = ActionSpec(
    action_space="custom",
    shape=(6,),
    control_hz=None,
    description=(
        "LeRobot SmolVLA continuous action. Shape and semantics are checkpoint-specific; "
        "lerobot/smolvla_base exposes a 6D action and predicts 50-step chunks internally."
    ),
)


def _import_smolvla_dependencies() -> tuple[Any, Any, Any]:
    try:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as exc:
        msg = (
            "SmolVLA adapter requires LeRobot SmolVLA dependencies. "
            'Install them with: pip install "vla_ros2[smolvla]"'
        )
        raise MissingDependencyError(msg) from exc
    return torch, SmolVLAPolicy, make_pre_post_processors


def _feature_kind(feature: Any) -> str:
    value = getattr(feature, "type", "")
    return str(getattr(value, "value", value)).upper()


def _feature_shape(feature: Any) -> tuple[int, ...]:
    shape = getattr(feature, "shape", ())
    return tuple(int(dim) for dim in shape)


def _prod(shape: tuple[int, ...]) -> int:
    return int(prod(shape)) if shape else 0


def match_images(
    image_keys: tuple[str, ...],
    images: Mapping[str, Any],
    rename_map: Mapping[str, str],
) -> dict[str, str]:
    """Map checkpoint camera keys to observation image names.

    Names match exactly, through the checkpoint's own ``rename_map``, or without the
    ``observation.images.`` prefix. A lone image whose name matches nothing goes to the
    first camera. Cameras with no image are left out, never given another camera's image.
    """

    available = [name for name, value in images.items() if value is not None]
    matched: dict[str, str] = {}
    for index, key in enumerate(image_keys):
        sources = [key, *(old for old, new in rename_map.items() if new == key)]
        aliases = [*sources, *(name.rsplit(".", maxsplit=1)[-1] for name in sources)]
        aliases.append(key.rsplit(".", maxsplit=1)[-1].replace("camera", "image"))
        if index == 0:
            aliases.append("primary")
        name = next((alias for alias in aliases if alias in available), None)
        if name is not None:
            matched[key] = name
    if not matched and image_keys and len(available) == 1:
        matched[image_keys[0]] = available[0]
    return matched


class SmolVLAAdapter(VLAAdapter):
    """Lazy local adapter for LeRobot SmolVLA policies."""

    name = "smolvla"
    model_id = DEFAULT_PRETRAINED
    action_spec = SMOLVLA_ACTION_SPEC
    default_pretrained = DEFAULT_PRETRAINED
    adapter_label = "LeRobot SmolVLA"

    def __init__(
        self,
        *,
        pretrained: str | None = None,
        device: str = "auto",
        action_space: ActionSpace = "custom",
        control_hz: float | None = None,
        return_action_chunk: bool = False,
        allow_missing_images: bool = True,
        zero_state_if_missing: bool = True,
        local_files_only: bool = False,
        revision: str | None = None,
        cache_dir: str | None = None,
        force_download: bool = False,
        strict: bool = False,
        dtype: str | None = None,
        preprocessor_overrides: Mapping[str, Any] | None = None,
        action_spec: ActionSpec | None = None,
        **kwargs: Any,
    ) -> None:
        pretrained = pretrained or self.default_pretrained
        torch, policy_cls, processor_factory = self._import_policy_dependencies()
        self._torch = torch
        self.pretrained = pretrained
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        self.return_action_chunk = bool(return_action_chunk)
        self.allow_missing_images = bool(allow_missing_images)
        self.zero_state_if_missing = bool(zero_state_if_missing)

        # Optionally pin the checkpoint compute dtype. Heavy checkpoints (e.g.
        # lerobot/pi0_base, a ~3B PaliGemma + action expert) default to float32 in
        # their config.json, which does not fit a 16 GB consumer GPU; building the
        # config with dtype="bfloat16" halves the footprint so the full model loads
        # locally. Only applied when the caller did not pass an explicit config.
        if dtype is not None and "config" not in kwargs:
            from lerobot.configs.policies import PreTrainedConfig

            config = PreTrainedConfig.from_pretrained(
                pretrained,
                force_download=force_download,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
            )
            config.dtype = dtype
            config.device = str(self.device)
            kwargs["config"] = config

        self.policy = policy_cls.from_pretrained(
            pretrained,
            force_download=force_download,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )
        if hasattr(self.policy, "to"):
            self.policy = self.policy.to(self.device)
        if hasattr(self.policy, "eval"):
            self.policy.eval()

        overrides = dict(preprocessor_overrides or {})
        device_override = dict(overrides.get("device_processor", {}))
        device_override["device"] = str(self.device)
        overrides["device_processor"] = device_override
        self.preprocess, self.postprocess = processor_factory(
            self.policy.config,
            pretrained,
            preprocessor_overrides=overrides,
        )

        self.image_keys = self._config_feature_keys("VISUAL")
        self.state_keys = self._config_feature_keys("STATE")
        self.state_key = self.state_keys[0] if self.state_keys else "observation.state"
        self.state_shape = self._config_feature_shape(self.state_key, default=(0,))
        self.action_shape = self._config_action_shape()

        spec = action_spec or ActionSpec(
            action_space=action_space,
            shape=self.action_shape,
            control_hz=control_hz,
            description=(
                f"{self.adapter_label} action from {pretrained}; action semantics are "
                "checkpoint and robot specific."
            ),
        )
        super().__init__(
            name=self.name,
            model_id=pretrained,
            action_spec=spec,
            metadata={
                "pretrained": pretrained,
                "device": self.device,
                "image_keys": self.image_keys,
                "state_key": self.state_key,
                "chunk_size": getattr(self.policy.config, "chunk_size", None),
                "n_action_steps": getattr(self.policy.config, "n_action_steps", None),
            },
        )

    @classmethod
    def from_config(cls, **kwargs: Any) -> SmolVLAAdapter:
        return cls(**kwargs)

    def _import_policy_dependencies(self) -> tuple[Any, Any, Any]:
        return _import_smolvla_dependencies()

    def _config_feature_keys(self, feature_type: str) -> tuple[str, ...]:
        features = getattr(self.policy.config, "input_features", {})
        return tuple(
            key for key, feature in features.items() if _feature_kind(feature) == feature_type
        )

    def _config_feature_shape(self, key: str, *, default: tuple[int, ...]) -> tuple[int, ...]:
        features = getattr(self.policy.config, "input_features", {})
        feature = features.get(key)
        return _feature_shape(feature) if feature is not None else default

    def _config_action_shape(self) -> tuple[int, ...]:
        action_feature = getattr(self.policy.config, "action_feature", None)
        if action_feature is not None:
            shape = _feature_shape(action_feature)
            if shape:
                return shape
        output_features = getattr(self.policy.config, "output_features", {})
        action = output_features.get("action")
        shape = _feature_shape(action)
        return shape or self.action_spec.shape

    def _image_to_tensor(self, image: Any, *, key: str) -> Any:
        torch = self._torch
        if hasattr(image, "detach"):
            tensor = image.detach()
            if tensor.ndim == 4 and tensor.shape[0] == 1:
                tensor = tensor[0]
            if tensor.ndim != 3:
                msg = (
                    f"{self.adapter_label} image {key!r} must be CHW or HWC, "
                    f"got shape {tuple(tensor.shape)}"
                )
                raise ValueError(msg)
            if tensor.shape[0] not in {1, 3}:
                tensor = tensor.permute(2, 0, 1)
            tensor = tensor.to(dtype=torch.float32)
            if tensor.numel() and float(tensor.detach().max().cpu()) > 1.5:
                tensor = tensor / 255.0
        else:
            if hasattr(image, "convert"):
                image = image.convert("RGB")
            array = np.array(image, copy=True)
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=-1)
            if array.ndim != 3:
                msg = (
                    f"{self.adapter_label} image {key!r} must be HWC or CHW, "
                    f"got shape {array.shape}"
                )
                raise ValueError(msg)
            tensor = torch.as_tensor(array)
            if tensor.shape[0] not in {1, 3}:
                tensor = tensor.permute(2, 0, 1)
            tensor = tensor.to(dtype=torch.float32)
            if np.issubdtype(array.dtype, np.integer) or float(tensor.max().cpu()) > 1.5:
                tensor = tensor / 255.0
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        if tensor.shape[0] != 3:
            msg = (
                f"{self.adapter_label} image {key!r} must have 1 or 3 channels, "
                f"got {tensor.shape[0]}"
            )
            raise ValueError(msg)
        return tensor.contiguous()

    def _rename_map(self) -> dict[str, str]:
        """Camera renames stored in the checkpoint (LeRobot ``--rename_map``)."""

        renames: dict[str, str] = {}
        for step in getattr(self.preprocess, "steps", ()):
            renames.update(getattr(step, "rename_map", None) or {})
        return renames

    def _frame_images(self, observation: VLAObservation) -> tuple[dict[str, Any], list[str]]:
        if not self.image_keys:
            msg = f"{self.adapter_label} checkpoint does not declare visual input features"
            raise ValueError(msg)
        matched = match_images(self.image_keys, observation.images, self._rename_map())
        # LeRobot adds empty_camera_* features itself; they never have an image.
        missing = [
            key for key in self.image_keys if key not in matched and ".empty_camera_" not in key
        ]
        if not matched or (missing and not self.allow_missing_images):
            msg = (
                f"{self.adapter_label} has no image for {missing or list(self.image_keys)}; "
                f"got {sorted(observation.images)}"
            )
            raise ValueError(msg)
        # The policy masks or skips cameras that are absent from the frame, as in training.
        frame = {
            key: self._image_to_tensor(observation.images[name], key=key)
            for key, name in matched.items()
        }
        return frame, missing

    def _state_tensor(self, observation: VLAObservation) -> tuple[Any, bool]:
        state_value = None
        state_sources: list[Mapping[str, Any]] = [observation.state]
        metadata_state = observation.metadata.get("state")
        if isinstance(metadata_state, Mapping):
            state_sources.append(metadata_state)
        elif metadata_state is not None:
            state_sources.append({"state": metadata_state})

        for source in state_sources:
            for key in (self.state_key, "state", "agent_pos", "proprio", "joint_positions"):
                if key in source:
                    state_value = source[key]
                    break
            if state_value is not None:
                break

        state_size = max(_prod(self.state_shape), 1)
        if state_value is None:
            if not self.zero_state_if_missing:
                msg = f"{self.adapter_label} requires state key {self.state_key!r}"
                raise ValueError(msg)
            return self._torch.zeros(state_size, dtype=self._torch.float32), True

        tensor = self._torch.as_tensor(state_value, dtype=self._torch.float32).reshape(-1)
        if tensor.numel() < state_size:
            padded = self._torch.zeros(state_size, dtype=self._torch.float32)
            padded[: tensor.numel()] = tensor
            return padded, True
        if tensor.numel() > state_size:
            return tensor[:state_size], True
        return tensor, False

    def _build_frame(self, observation: VLAObservation) -> tuple[dict[str, Any], dict[str, Any]]:
        frame, missing_images = self._frame_images(observation)
        state, state_filled = self._state_tensor(observation)
        frame[self.state_key] = state
        frame["task"] = observation.instruction
        return frame, {"missing_images": missing_images, "state_filled_or_resized": state_filled}

    def _postprocess_tensor(self, action: Any) -> Any:
        try:
            return self.postprocess(action)
        except Exception:
            return action

    @property
    def supports_rtc(self) -> bool:
        return self.return_action_chunk

    def predict_continuation(
        self, observation: VLAObservation, previous: ChunkContinuation
    ) -> VLAActionChunk:
        if not self.supports_rtc:
            msg = "Real-Time Chunking needs return_action_chunk=True"
            raise ValueError(msg)
        chunk = self._predict(observation, previous)
        assert isinstance(chunk, VLAActionChunk)
        return chunk

    def predict_observation(self, observation: VLAObservation) -> VLAAction | VLAActionChunk:
        return self._predict(observation, None)

    def _enable_rtc(self) -> None:
        config = self.policy.config
        if getattr(config.rtc_config, "enabled", False):
            return
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        # Guidance runs with autograd on; the weights need no gradients.
        self.policy.requires_grad_(False)
        config.rtc_config = RTCConfig(enabled=True)
        self.policy.init_rtc_processor()

    def _predict(
        self, observation: VLAObservation, previous: ChunkContinuation | None
    ) -> VLAAction | VLAActionChunk:
        frame, conversion_metadata = self._build_frame(observation)
        rtc: dict[str, Any] = {}
        if previous is not None:
            self._enable_rtc()
            # The policy continues normalized actions; the preprocessor normalizes them.
            frame["action"] = self._torch.as_tensor(previous.actions)[None]
        batch = self.preprocess(frame)
        if previous is not None:
            rtc = {
                "prev_chunk_left_over": batch.pop("action"),
                "inference_delay": previous.inference_delay,
                "execution_horizon": previous.execution_horizon,
            }

        # LeRobot's RTC guidance uses autograd, which inference_mode forbids.
        grad_mode = self._torch.no_grad if rtc else self._torch.inference_mode
        with grad_mode():
            if self.return_action_chunk:
                action_tensor = self.policy.predict_action_chunk(batch, **rtc)
            else:
                action_tensor = self.policy.select_action(batch)
        action_tensor = self._postprocess_tensor(action_tensor)

        data = action_tensor.detach().to(dtype=self._torch.float32).cpu().numpy()
        if self.return_action_chunk:
            if data.ndim == 3 and data.shape[0] == 1:
                data = data[0]
            if data.ndim != 2:
                msg = (
                    f"{self.adapter_label} action chunk must be 2D after batch squeeze, "
                    f"got shape {data.shape}"
                )
                raise ValueError(msg)
            actions = [
                VLAAction(
                    data=np.asarray(row, dtype=np.float32).reshape(self.action_spec.shape),
                    spec=self.action_spec,
                    dt=1.0 / self.action_spec.control_hz if self.action_spec.control_hz else None,
                    chunk_index=index,
                    metadata={
                        "model": self.pretrained,
                        "adapter": type(self).__name__,
                        **conversion_metadata,
                    },
                )
                for index, row in enumerate(data)
            ]
            return VLAActionChunk(
                actions=actions,
                metadata={
                    "model": self.pretrained,
                    "adapter": type(self).__name__,
                    "chunk_size": len(actions),
                    **conversion_metadata,
                },
            )

        if data.ndim == 2 and data.shape[0] == 1:
            data = data[0]
        return VLAAction(
            data=np.asarray(data, dtype=np.float32).reshape(self.action_spec.shape),
            spec=self.action_spec,
            dt=1.0 / self.action_spec.control_hz if self.action_spec.control_hz else None,
            metadata={
                "model": self.pretrained,
                "adapter": type(self).__name__,
                "image_keys": self.image_keys,
                "state_key": self.state_key,
                **conversion_metadata,
            },
        )
