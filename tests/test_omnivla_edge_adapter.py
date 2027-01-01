from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vla_ros2 import get_adapter_info
from vla_ros2.adapters import omnivla_edge
from vla_ros2.adapters.omnivla_edge import OmniVLAEdgeAdapter, prepare_image, waypoint_to_twist
from vla_ros2.core.errors import AdapterError, MissingDependencyError
from vla_ros2.core.types import VLAObservation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_house_world import fix_models, house, robot  # noqa: E402


def test_registered_and_names_its_extra_when_dependencies_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert get_adapter_info("omnivla-edge").metadata["action_space"] == "base_twist"
    monkeypatch.setitem(sys.modules, "efficientnet_pytorch", None)
    with pytest.raises(MissingDependencyError, match=r"vla_ros2\[omnivla\]"):
        OmniVLAEdgeAdapter()


def test_waypoint_to_twist_like_the_reference_controller() -> None:
    # Straight ahead: at the speed limit, without turning.
    assert waypoint_to_twist(0.5, 0.0, 0.3, 0.3) == pytest.approx((0.3, 0.0))
    # Slower than the limit: 0.05 m in 1/3 s.
    assert waypoint_to_twist(0.05, 0.0, 0.3, 0.3) == pytest.approx((0.15, 0.0))
    # A curve keeps its radius when the turn is too fast: v / w does not change.
    linear, angular = waypoint_to_twist(0.5, 0.2, 0.3, 0.3)
    assert angular == pytest.approx(0.3)
    assert linear / angular == pytest.approx(0.5 / 1.0)
    # Left is positive.
    assert waypoint_to_twist(0.5, -0.2, 0.3, 0.3)[1] == pytest.approx(-0.3)


def test_waypoint_beside_or_behind_turns_on_the_spot() -> None:
    assert waypoint_to_twist(-0.1, 0.2, 0.3, 0.3) == (0.0, 0.3)
    assert waypoint_to_twist(0.0, -0.2, 0.3, 0.3) == (0.0, -0.3)
    assert waypoint_to_twist(0.0, 0.0, 0.3, 0.3) == (0.0, 0.0)


def test_prepare_image_normalizes_and_puts_channels_first() -> None:
    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    prepared = prepare_image(image, 96)
    assert prepared.shape == (3, 96, 96)
    assert prepared[:, 0, 0] == pytest.approx(
        (1 - omnivla_edge.IMAGE_MEAN) / omnivla_edge.IMAGE_STD
    )


def _adapter_without_model() -> OmniVLAEdgeAdapter:
    from collections import deque

    adapter = OmniVLAEdgeAdapter.__new__(OmniVLAEdgeAdapter)
    adapter.image_key = "primary"
    adapter._context = deque(maxlen=omnivla_edge.CONTEXT)
    adapter._last_image_at = float("-inf")
    return adapter


def test_context_repeats_the_first_image_and_forgets_old_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(omnivla_edge, "monotonic", lambda: now[0])
    adapter = _adapter_without_model()

    def add(value: int) -> list[float]:
        stack = adapter._add_to_context(np.full((8, 8, 3), value, dtype=np.uint8))
        assert stack.shape == (6, 3, 96, 96)
        pixels = stack[:, 0, 0, 0] * omnivla_edge.IMAGE_STD[0] + omnivla_edge.IMAGE_MEAN[0]
        return [round(float(v) * 255) for v in pixels]

    assert add(10) == [10] * 6
    now[0] += 0.33
    assert add(20) == [10] * 5 + [20]
    for value in (30, 40, 50, 60, 70):
        now[0] += 0.33
        result = add(value)
    assert result == [20, 30, 40, 50, 60, 70]
    now[0] += 5.0
    assert add(80) == [80] * 6


@pytest.mark.parametrize(
    ("images", "instruction", "message"),
    [({}, "sofa", "image"), ({"primary": np.zeros((8, 8, 3), np.uint8)}, " ", "instruction")],
)
def test_missing_inputs(images: dict[str, Any], instruction: str, message: str) -> None:
    with pytest.raises(AdapterError, match=message):
        _adapter_without_model().predict_observation(VLAObservation(instruction, images))


def test_model_uses_only_the_language_goal() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("efficientnet_pytorch")
    from vla_ros2.adapters.omnivla_edge_model import OmniVLAEdge

    model = OmniVLAEdge().eval()
    with torch.inference_mode():
        waypoints = model(torch.zeros(6, 3, 96, 96), torch.zeros(3, 224, 224), torch.zeros(1, 512))
    assert waypoints.shape == (8, 4)
    with pytest.raises(ValueError, match="not an OmniVLA-edge checkpoint"):
        model.load_checkpoint({})


def test_house_world_conversion() -> None:
    world = """<world name='default'><gui>x</gui><physics name='p'>x</physics>
      <light><cast_shadows>1</cast_shadows></light>
      <model name='PortraitA_01'><pose frame=''>0 0 0 0 0 0</pose></model>
      <model name='Sofa_01'><pose frame=''>1 2 0 0 0 0</pose></model></world>"""
    result = house(world)
    assert "gz-sim-physics-system" in result
    assert "Portrait" not in result and "<gui>" not in result
    assert "<pose>1 2 0 0 0 0</pose>" in result
    assert "<cast_shadows>0</cast_shadows>" in result
    assert "<pose>3.0 -2.0 0.01 0 0 0.5</pose>" in robot(3.0, -2.0, 0.5)


def test_hospital_world_conversion(tmp_path: Path) -> None:
    world = """<world name="world"><include> <uri>model://sun</uri> </include>
      <include><uri>model://ground_plane</uri><pose>0 0 -0.1 0 0 0</pose></include>
      <scene><shadows>1</shadows></scene>
      <model name="residential_PortraitA_01_1"><include>x</include></model>
      <model name="Chair_1"><include><uri>model://Chair</uri></include></model></world>"""
    result = house(world)
    assert '<world name="default">' in result
    assert 'type="directional"' in result and "model://sun" not in result
    assert "ground_plane" not in result and "Portrait" not in result
    assert "<shadows>0</shadows>" in result
    assert "<uri>model://Chair</uri>" in result

    (tmp_path / "Desk").mkdir()
    model = tmp_path / "Desk" / "model.sdf"
    model.write_text('<model name="Desk"><uri>file://models/Desk/desk.dae</uri></model>')
    for _ in range(2):  # the demo converts the world for every run
        fix_models(tmp_path)
    text = model.read_text()
    assert text.count("<static>") == 1 and "<uri>model://Desk/desk.dae</uri>" in text
