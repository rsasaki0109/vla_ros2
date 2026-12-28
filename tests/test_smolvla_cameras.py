"""Camera matching of the SmolVLA adapter (no torch or LeRobot needed)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vla_ros2.adapters.smolvla import SmolVLAAdapter, match_images
from vla_ros2.core.types import VLAObservation

P = "observation.images."
KEYS = (P + "camera1", P + "camera2", P + "camera3", P + "empty_camera_0")
RENAMES = {P + "top": P + "camera1", P + "wrist": P + "camera2"}


@pytest.mark.parametrize(
    ("names", "renames", "expected"),
    [
        ([P + "camera1", P + "camera2"], {}, {"camera1": P + "camera1", "camera2": P + "camera2"}),
        (["camera1", "camera2"], RENAMES, {"camera1": "camera1", "camera2": "camera2"}),
        ([P + "top", P + "wrist"], RENAMES, {"camera1": P + "top", "camera2": P + "wrist"}),
        (["wrist", "top"], RENAMES, {"camera1": "top", "camera2": "wrist"}),
        (["image1", "image2"], RENAMES, {"camera1": "image1", "camera2": "image2"}),
        (["wrist"], RENAMES, {"camera2": "wrist"}),
        (["primary"], RENAMES, {"camera1": "primary"}),
        (["front"], {}, {"camera1": "front"}),
        (["front", "side"], {}, {}),
    ],
)
def test_match_images(names: list[str], renames: dict[str, str], expected: dict[str, str]) -> None:
    matched = match_images(KEYS, {name: object() for name in names}, renames)
    assert matched == {P + key: name for key, name in expected.items()}


def test_none_images_do_not_match() -> None:
    assert match_images(KEYS, {"camera1": None, "camera2": 1}, {}) == {P + "camera2": "camera2"}


def _adapter(*, allow_missing: bool) -> Any:
    adapter: Any = SmolVLAAdapter.__new__(SmolVLAAdapter)
    adapter.image_keys = KEYS
    adapter.allow_missing_images = allow_missing
    adapter.preprocess = SimpleNamespace(steps=[object(), SimpleNamespace(rename_map=RENAMES)])
    adapter._image_to_tensor = lambda image, key: image
    return adapter


def _observation(*names: str) -> VLAObservation:
    images = {name: np.full((4, 4, 3), i, np.uint8) for i, name in enumerate(names)}
    return VLAObservation(instruction="x", images=images)


def test_missing_camera_is_left_out_not_copied() -> None:
    frame, missing = _adapter(allow_missing=True)._frame_images(_observation("top", "wrist"))
    assert {key: int(image[0, 0, 0]) for key, image in frame.items()} == {KEYS[0]: 0, KEYS[1]: 1}
    assert missing == [KEYS[2]]


def test_missing_camera_can_be_an_error() -> None:
    adapter = _adapter(allow_missing=False)
    with pytest.raises(ValueError, match="camera3"):
        adapter._frame_images(_observation("top", "wrist"))
    frame, _ = adapter._frame_images(_observation("camera1", "camera2", "camera3"))
    assert len(frame) == 3  # empty_camera_0 is not required


def test_unknown_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="front"):
        _adapter(allow_missing=True)._frame_images(_observation("front", "side"))
