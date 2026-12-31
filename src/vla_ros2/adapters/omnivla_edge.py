"""OmniVLA-edge: a small model that drives a wheeled robot to what the instruction names.

https://github.com/NHirose/OmniVLA (ICRA 2026). It takes the images of one forward camera and
a short description of the goal such as "refrigerator", and predicts eight waypoints, 1/3 s apart.
Like the reference controller, the adapter turns the fifth one into a velocity (``base_twist``).

The model does not say when it has arrived. Whatever uses it must stop the robot, for example by no
longer sending the instruction, and must avoid obstacles.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from vla_ros2.core.errors import AdapterError, MissingDependencyError
from vla_ros2.core.model import VLAAdapter
from vla_ros2.core.types import ActionSpec, VLAAction, VLAObservation

REPO_ID = "NHirose/omnivla-edge"
FILENAME = "omnivla-edge.pth"
REVISION = "b1361b7e24f101edea795a98b00a826b61a97394"
CLIP_ID = "openai/clip-vit-base-patch32"

CONTEXT = 6  # images: the current one and five before it
CONTEXT_IMAGE_SIZE = 96
CURRENT_IMAGE_SIZE = 224
FRAME_SEC = 1 / 3  # time between two images, and between two waypoints
CONTEXT_GAP_SEC = 2.0  # older images say nothing about the current motion
WAYPOINT = 4
WAYPOINT_SPACING_M = 0.1

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _import_dependencies() -> tuple[Any, Any, Any]:
    try:
        import efficientnet_pytorch  # noqa: F401
        import torch
        import transformers
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        msg = (
            "The OmniVLA-edge adapter requires torch, transformers and efficientnet-pytorch. "
            'Install them with: pip install "vla_ros2[omnivla]"'
        )
        raise MissingDependencyError(msg) from exc
    return torch, transformers, hf_hub_download


def prepare_image(image: Any, size: int) -> NDArray[np.float32]:
    """Resize to a square, as in training, and normalize; returns ``(3, size, size)``."""

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    pixels = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    normalized = (pixels - IMAGE_MEAN) / IMAGE_STD
    result: NDArray[np.float32] = normalized.transpose(2, 0, 1).astype(np.float32)
    return result


def waypoint_to_twist(
    forward: float, left: float, max_linear: float, max_angular: float
) -> tuple[float, float]:
    """Velocities ``(m/s, rad/s)`` towards a waypoint in metres, slowed down to keep the curve."""

    if forward <= 1e-6:  # beside or behind the robot: turn on the spot
        return 0.0, math.copysign(max_angular, left) if abs(left) > 1e-6 else 0.0
    linear = min(forward / FRAME_SEC, 0.5)
    angular = max(-1.0, min(1.0, math.atan(left / forward) / FRAME_SEC))
    scale = min(1.0, max_linear / linear, max_angular / max(abs(angular), 1e-9))
    return linear * scale, angular * scale


class OmniVLAEdgeAdapter(VLAAdapter):
    """Language-conditioned navigation on a CPU."""

    name = "omnivla-edge"
    model_id = REPO_ID

    def __init__(
        self,
        *,
        checkpoint: str | None = None,
        device: str = "cpu",
        image_key: str = "primary",
        max_linear: float = 0.3,
        max_angular: float = 0.3,
        num_threads: int | None = None,
        **kwargs: Any,
    ) -> None:
        if max_linear <= 0 or max_angular <= 0:
            raise ValueError("max_linear and max_angular must be positive")
        torch, transformers, hf_hub_download = _import_dependencies()
        from vla_ros2.adapters.omnivla_edge_model import OmniVLAEdge

        super().__init__(
            name=self.name,
            model_id=checkpoint or REPO_ID,
            action_spec=ActionSpec(
                action_space="base_twist",
                shape=(2,),
                names=("linear_x", "angular_z"),
                frame_id="base_link",
                control_hz=1 / FRAME_SEC,
                low=(0.0, -max_angular),
                high=(max_linear, max_angular),
                description="Forward velocity in m/s and yaw rate in rad/s.",
            ),
            metadata=kwargs,
        )
        self._torch = torch
        self.device = device
        self.image_key = image_key
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        if num_threads is not None:
            torch.set_num_threads(int(num_threads))

        path = checkpoint or hf_hub_download(REPO_ID, FILENAME, revision=REVISION)
        # weights_only: a .pth file is a pickle and could otherwise run code.
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self._model = OmniVLAEdge()
        self._model.load_checkpoint(state)
        self._model.eval().to(device)
        self._tokenizer = transformers.CLIPTokenizer.from_pretrained(CLIP_ID)
        text_model = transformers.CLIPTextModelWithProjection.from_pretrained(CLIP_ID)
        self._text_model = text_model.eval().to(device)
        self._text: tuple[str, Any] | None = None
        self._context: deque[NDArray[np.float32]] = deque(maxlen=CONTEXT)
        self._last_image_at = -math.inf

    def _encode_text(self, instruction: str) -> Any:
        if self._text is None or self._text[0] != instruction:
            tokens = self._tokenizer([instruction], return_tensors="pt", truncation=True)
            features = self._text_model(**tokens.to(self.device)).text_embeds
            self._text = (instruction, features)
        return self._text[1]

    def _add_to_context(self, image: Any) -> NDArray[np.float32]:
        now = monotonic()
        if now - self._last_image_at > CONTEXT_GAP_SEC:
            self._context.clear()
        self._last_image_at = now
        self._context.append(prepare_image(image, CONTEXT_IMAGE_SIZE))
        # At the start, the first image stands in for the ones before it.
        missing = CONTEXT - len(self._context)
        return np.stack([self._context[0]] * missing + list(self._context))

    def predict_observation(self, observation: VLAObservation) -> VLAAction:
        image = observation.images.get(self.image_key)
        if image is None:
            raise AdapterError(f"OmniVLA-edge needs the image {self.image_key!r}")
        instruction = observation.instruction.strip()
        if not instruction:
            raise AdapterError("OmniVLA-edge needs an instruction")
        torch = self._torch
        context = torch.from_numpy(self._add_to_context(image)).to(self.device)
        current = torch.from_numpy(prepare_image(image, CURRENT_IMAGE_SIZE)).to(self.device)
        with torch.inference_mode():
            waypoints = self._model(context, current, self._encode_text(instruction))
        path = waypoints[:, :2].cpu().numpy() * WAYPOINT_SPACING_M
        linear, angular = waypoint_to_twist(
            float(path[WAYPOINT, 0]), float(path[WAYPOINT, 1]), self.max_linear, self.max_angular
        )
        return VLAAction(
            data=np.array([linear, angular], dtype=np.float32),
            spec=self.action_spec,
            dt=FRAME_SEC,
            metadata={
                "model": self.name,
                "adapter": type(self).__name__,
                "waypoints_m": [[round(float(v), 3) for v in point] for point in path],
            },
        )
