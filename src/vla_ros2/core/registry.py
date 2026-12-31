from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from vla_ros2.core.errors import ConfigurationError, MissingDependencyError, UnknownModelError
from vla_ros2.core.model import BaseVLA

ENTRY_POINT_GROUP = "vla_ros2.adapters"


@dataclass(frozen=True)
class AdapterInfo:
    name: str
    target: str
    source: str = "built-in"
    aliases: tuple[str, ...] = ()
    experimental: bool = False
    domain: str | None = None
    description: str = ""
    install_hint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


ModelAdapterFactory = Callable[..., BaseVLA]


_BUILTINS: dict[str, AdapterInfo] = {
    "dummy": AdapterInfo(
        name="dummy",
        target="vla_ros2.adapters.dummy:DummyAdapter",
        description="Always-available zero-action adapter for tests and dry runs.",
        metadata={
            "upstream_project": "vla_ros2",
            "default_checkpoint": "none",
            "family": "dry-run baseline",
            "compare_role": "CI/runtime smoke sanity check",
            "input_requirements": (
                "image optional",
                "instruction optional",
                "state optional",
            ),
            "output": "zero 7-DoF end-effector delta",
            "action_space": "eef_delta",
            "action_shape": "(7,)",
            "control_hz": "5",
            "action_chunks": "optional via chunk_size",
            "proprioception": "not required",
            "local_runtime": "supported",
            "dependency_profile": "base install",
            "license_caveat": "none",
            "verification": ("Exercised by unit tests, CLI predict, and ROS2 dry-run launch."),
        },
    ),
    "random": AdapterInfo(
        name="random",
        target="vla_ros2.adapters.baselines:RandomAdapter",
        aliases=("random-baseline",),
        description="Always-available seeded random-action baseline.",
        metadata={
            "upstream_project": "vla_ros2",
            "default_checkpoint": "none",
            "baseline": True,
            "family": "stochastic baseline",
            "compare_role": "action plumbing and visualization stress check",
            "input_requirements": (
                "instruction optional",
                "image optional",
                "state optional",
            ),
            "output": "seeded random 7-DoF end-effector delta",
            "action_space": "eef_delta",
            "action_shape": "(7,)",
            "control_hz": "5",
            "action_chunks": "no",
            "proprioception": "not required",
            "local_runtime": "supported",
            "dependency_profile": "base install",
            "license_caveat": "none",
            "verification": (
                "Deterministic seeded baseline used for tests and ROS2 dry-run sanity checks."
            ),
        },
    ),
    "scripted": AdapterInfo(
        name="scripted",
        target="vla_ros2.adapters.baselines:ScriptedAdapter",
        aliases=("heuristic", "rule-based"),
        description="Always-available phase-aware scripted baseline.",
        metadata={
            "upstream_project": "vla_ros2",
            "default_checkpoint": "none",
            "baseline": True,
            "family": "rule-based baseline",
            "compare_role": "upper-bound sanity check for the scripted smoke scene",
            "input_requirements": (
                "phase metadata",
                "instruction optional",
                "image optional",
            ),
            "output": "phase-aware 7-DoF end-effector delta",
            "action_space": "eef_delta",
            "action_shape": "(7,)",
            "control_hz": "5",
            "action_chunks": "no",
            "proprioception": "not required",
            "local_runtime": "supported",
            "dependency_profile": "base install",
            "license_caveat": "none",
            "verification": (
                "Phase-aware scripted baseline used for tests and ROS2 dry-run sanity checks."
            ),
        },
    ),
    "openvla": AdapterInfo(
        name="openvla",
        target="vla_ros2.adapters.openvla:OpenVLAAdapter",
        description="OpenVLA Hugging Face adapter.",
        install_hint='pip install "vla_ros2[openvla]"',
        metadata={
            "upstream_project": "OpenVLA",
            "default_checkpoint": "openvla/openvla-7b",
            "family": "VLA foundation model",
            "compare_role": "single-image VLA reference adapter",
            "input_requirements": (
                "single RGB image",
                "natural language instruction",
                "optional unnormalization key",
            ),
            "output": "OpenVLA-style 7-DoF action",
            "action_space": "eef_delta",
            "action_shape": "(7,)",
            "control_hz": "model/robot dependent",
            "action_chunks": "no",
            "proprioception": "not required by default adapter",
            "local_runtime": "supported with optional ML dependencies",
            "dependency_profile": "torch, transformers, HF weights",
            "license_caveat": "external project and model license apply",
            "verification": (
                "Adapter scaffold and prompt path are documented. In the latest local run, "
                "the CUDA prompt probe did not complete because free GPU memory was insufficient."
            ),
        },
    ),
    "pi0": AdapterInfo(
        name="pi0",
        target="vla_ros2.adapters.pi0:Pi0Adapter",
        aliases=("openpi", "pi0-fast", "pi05"),
        experimental=True,
        description="pi0/openpi adapter with optional local LeRobot loading.",
        install_hint='pip install "vla_ros2[openpi]"',
        metadata={
            "upstream_project": "openpi / LeRobot",
            "default_checkpoint": "lerobot/pi0_base",
            "family": "pi-family VLA",
            "compare_role": "action-chunk VLA target",
            "input_requirements": (
                "images per policy config",
                "natural language instruction",
                "robot state expected",
            ),
            "output": "policy-specific continuous manipulation action",
            "action_space": "custom",
            "action_shape": "checkpoint-specific; lerobot/pi0 is (6,), lerobot/pi0_base is (32,)",
            "control_hz": "policy/server dependent",
            "action_chunks": "expected",
            "proprioception": "expected",
            "local_runtime": "disabled by default; enable_local=True in a dedicated GPU env",
            "dependency_profile": "LeRobot/openpi stack in serving environment",
            "license_caveat": "external project and checkpoint license apply",
            "verification": (
                "Local LeRobot loading path is implemented behind enable_local=True. The "
                "real-model action probe has not completed in this repository; use a dedicated "
                "GPU environment."
            ),
        },
    ),
    "smolvla": AdapterInfo(
        name="smolvla",
        target="vla_ros2.adapters.smolvla:SmolVLAAdapter",
        aliases=("lerobot-smolvla",),
        experimental=True,
        description="LeRobot SmolVLA adapter for compact local VLA inference.",
        install_hint='pip install "vla_ros2[smolvla]"',
        metadata={
            "upstream_project": "LeRobot SmolVLA",
            "default_checkpoint": "lerobot/smolvla_base",
            "family": "LeRobot policy",
            "compare_role": "multi-camera/state/action-chunk compact VLA target",
            "input_requirements": (
                "multi-camera images",
                "natural language instruction",
                "robot state",
            ),
            "output": "policy-specific continuous action",
            "action_space": "custom",
            "action_shape": "checkpoint-specific; lerobot/smolvla_base is (6,)",
            "control_hz": "policy/robot dependent",
            "action_chunks": "internal queue; chunk output optional",
            "proprioception": "required by typical deployments",
            "local_runtime": "supported with optional LeRobot dependencies",
            "dependency_profile": "lerobot[smolvla], torch, HF weights",
            "license_caveat": "external project, dataset, and checkpoint licenses apply",
            "verification": (
                "Local CUDA inference-path probe completed with lerobot/smolvla_base. "
                "This is not a robot task-success claim."
            ),
        },
    ),
    "vla-cpp": AdapterInfo(
        name="vla-cpp",
        target="vla_ros2.adapters.vla_cpp:VlaCppAdapter",
        experimental=True,
        description="SmolVLA or Evo-1 GGUF served by a vla.cpp vla-server on this machine.",
        install_hint='pip install "vla_ros2[vla-cpp]"',
        metadata={
            "upstream_project": "vla.cpp (VinRobotics)",
            "default_checkpoint": "chosen when starting vla-server",
            "family": "LeRobot policy",
            "compare_role": "SmolVLA or Evo-1 without PyTorch on the robot",
            "input_requirements": (
                "one image per image_keys entry",
                "natural language instruction",
                "robot state",
            ),
            "output": "action chunk in checkpoint units",
            "action_space": "custom",
            "action_shape": "set by action_dim",
            "control_hz": "policy/robot dependent",
            "action_chunks": "always",
            "proprioception": "required",
            "local_runtime": "supported; needs a running vla-server on localhost",
            "dependency_profile": "pyzmq, protobuf, tokenizers, vla-server binary",
            "license_caveat": "external project and checkpoint licenses apply",
            "verification": (
                "Checked on CPU against vla-server with vrfai/smolvla-libero-gguf. "
                "This is not a robot task-success claim."
            ),
        },
    ),
    "omnivla-edge": AdapterInfo(
        name="omnivla-edge",
        target="vla_ros2.adapters.omnivla_edge:OmniVLAEdgeAdapter",
        experimental=True,
        description="OmniVLA-edge: drives a wheeled robot to what the instruction names.",
        install_hint='pip install "vla_ros2[omnivla]"',
        metadata={
            "upstream_project": "OmniVLA",
            "default_checkpoint": "NHirose/omnivla-edge",
            "family": "navigation policy",
            "compare_role": "language-conditioned navigation on a CPU",
            "input_requirements": (
                "one forward camera image",
                "short description of the goal",
            ),
            "output": "forward velocity and yaw rate",
            "action_space": "base_twist",
            "action_shape": "(2,)",
            "control_hz": "3",
            "action_chunks": "no",
            "proprioception": "not used",
            "local_runtime": "supported, CPU or GPU",
            "dependency_profile": "torch, transformers, efficientnet-pytorch",
            "license_caveat": "external project and checkpoint licenses apply",
            "verification": (
                "Same waypoints as the original code. Drives a simulated robot in Gazebo; "
                "does not stop at the goal or guarantee obstacle avoidance."
            ),
        },
    ),
    "groot": AdapterInfo(
        name="groot",
        target="vla_ros2.adapters.groot:GR00TAdapter",
        aliases=("gr00t", "isaac-groot"),
        experimental=True,
        domain="humanoid/generalist",
        description="Experimental placeholder for Isaac GR00T-style adapters.",
        install_hint="Install Isaac GR00T dependencies in the serving environment.",
        metadata={
            "upstream_project": "Isaac GR00T",
            "default_checkpoint": "adapter-specific",
            "family": "humanoid/generalist foundation model",
            "compare_role": "experimental humanoid/generalist adapter target",
            "input_requirements": (
                "multimodal observations",
                "instruction/task context",
                "robot state expected",
            ),
            "output": "humanoid/generalist action interface",
            "action_space": "custom",
            "action_shape": "adapter-specific",
            "control_hz": "stack dependent",
            "action_chunks": "adapter-specific",
            "proprioception": "expected",
            "local_runtime": "experimental placeholder",
            "dependency_profile": "Isaac GR00T stack in serving environment",
            "license_caveat": "external NVIDIA project and model license apply",
            "blocked_reason": (
                "Blocked until the NVIDIA Isaac GR00T stack is wired in; no inference ships and "
                "no task-success claim is made."
            ),
            "verification": (
                "Experimental placeholder only; blocked until the NVIDIA Isaac GR00T stack is "
                "wired in. No GR00T inference is implemented or verified in this repository."
            ),
        },
    ),
}

_ENTRY_POINT_CACHE: dict[str, AdapterInfo] | None = None


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _load_target(target: str) -> type[BaseVLA]:
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        msg = f"Invalid adapter target {target!r}"
        raise ConfigurationError(msg)
    try:
        module = __import__(module_name, fromlist=[attr])
    except MissingDependencyError:
        raise
    except ImportError as exc:
        raise MissingDependencyError(str(exc)) from exc
    adapter_cls = getattr(module, attr)
    if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, BaseVLA):
        msg = f"Entry point {target!r} did not resolve to a BaseVLA subclass"
        raise ConfigurationError(msg)
    return adapter_cls


def _entry_point_infos() -> dict[str, AdapterInfo]:
    global _ENTRY_POINT_CACHE
    if _ENTRY_POINT_CACHE is not None:
        return _ENTRY_POINT_CACHE

    infos: dict[str, AdapterInfo] = {}
    try:
        entry_points = metadata.entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:
        entry_points = metadata.entry_points().select(group=ENTRY_POINT_GROUP)
    for entry_point in entry_points:
        normalized = _normalize_name(entry_point.name)
        if normalized in _BUILTINS:
            continue
        infos[normalized] = AdapterInfo(
            name=normalized,
            target=f"{entry_point.module}:{entry_point.attr}",
            source="entry-point",
            description=f"External adapter registered by {entry_point.value}.",
        )
    _ENTRY_POINT_CACHE = infos
    return infos


def _adapter_index() -> dict[str, AdapterInfo]:
    index: dict[str, AdapterInfo] = {}
    for info in (*_BUILTINS.values(), *_entry_point_infos().values()):
        for alias in info.all_names:
            index[_normalize_name(alias)] = info
    return index


def get_adapter_info(name: str) -> AdapterInfo:
    """Return metadata for a registered adapter or alias."""

    normalized = _normalize_name(name)
    try:
        return _adapter_index()[normalized]
    except KeyError as exc:
        choices = ", ".join(sorted(info.name for info in list_models()))
        msg = f"Unknown VLA model {name!r}. Available models: {choices}"
        raise UnknownModelError(msg) from exc


def list_models() -> list[AdapterInfo]:
    """List canonical adapters known to the built-in and entry-point registries."""

    infos = [*_BUILTINS.values(), *_entry_point_infos().values()]
    return sorted(infos, key=lambda item: item.name)


def load_model(
    name: str,
    *,
    runtime: str = "local",
    config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> BaseVLA:
    """Load a VLA model adapter by name."""

    merged_config = dict(config or {})
    merged_config.update(kwargs)

    if runtime != "local":
        msg = f"Unsupported runtime {runtime!r}; vla_ros2 supports on-robot 'local' inference only"
        raise ConfigurationError(msg)

    info = get_adapter_info(name)
    try:
        adapter_cls = _load_target(info.target)
        return adapter_cls.from_config(**merged_config)
    except MissingDependencyError as exc:
        hint = info.install_hint
        if hint and hint not in str(exc):
            msg = f"{exc}. Install optional dependencies with: {hint}"
            raise MissingDependencyError(msg) from exc
        raise
