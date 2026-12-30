# Changelog

All notable changes to `vla_ros2` are documented here.

## [Unreleased] - Pivot to vla_ros2

Refocused the project from the broad `vla_zoo` runtime/benchmark/adapter hub
into a ROS2-native on-robot VLA runtime, and renamed the package and repository
to `vla_ros2`.

### Added

- `extra_image_topics_json`: further cameras for `vla_runtime_node`, by image name.
- `scripts/libero_ros2_bridge.py`: the LIBERO simulator as a robot on ROS 2 topics.
- README montage of SmolVLA in the LIBERO simulator (`scripts/record_libero_montage.py`), and
  `scripts/eval_libero.py`: LIBERO success rate for chunk execution modes and backends.
- `vla_cpp` adapter: SmolVLA through a local vla.cpp `vla-server`, without PyTorch
  (`pip install "vla_ros2[vla-cpp]"`).
- `vla_servo_bridge_node`: example bridge from `eef_delta` actions to MoveIt Servo, with velocity
  limits and a stop when actions stop. Preview only until `enable_actuation:=true` (#5).
- `bag_benchmark.launch.py`: play a rosbag2 recording into the runtime node and write latency,
  stalls and action jumps as JSONL (#4).
- Real-Time Chunking for `async_chunks` (`rtc_overlap_steps`, off by default) with `vla_cpp`
  and `smolvla`: a new chunk continues the plan being executed instead of jumping.
- `scripts/compare_smolvla_backends.py`: compare `vla_cpp` with the PyTorch adapter.

### Changed

- `async_chunks` no longer skips the start of a plan for time in which no action was executed
  (the first inference, or after the buffer ran dry). The robot used to begin in mid-plan.
- `vla_controller_bridge_node` sends a zero `Twist` when no action arrives for
  `cmd_vel_timeout_sec` (default 1.0); the last velocity used to stay in force.
- Renamed package `vla_zoo` -> `vla_ros2` (ROS2 module `vla_ros2_ros`,
  messages `vla_ros2_msgs`).
- CLI reduced to a minimal off-robot sanity tool: `vla-ros2 list` / `predict`.

### Fixed

- `async_chunks`: a chunk still being inferred when the instruction changes is dropped. It
  used to be executed for the new instruction.
- `smolvla` / `pi0`: a camera with no matching image is now left out, as in training.
  It used to receive a copy of the first image, and a checkpoint's own camera renames
  (`top` -> `camera1`) were ignored, so the wrist image could be dropped. The option
  `fill_missing_images` is now `allow_missing_images`.
- Predictions with a NaN or infinite value are rejected instead of published, and
  counted as `rejected_predictions` in `/vla/status` and `/diagnostics` (#22).

### Removed

- `benchmark/`, `compare/`, `demo/`, `docs/` packages and all generated report
  artifacts (GIF/HTML/leaderboard, `examples/`, `results/`, `log/`, `build/`,
  `install/`).
- Remote-GPU HTTP path (server/client/schemas) and its node/config/launch
  plumbing; inference is now on-robot local only.

## [0.1.0] - Unreleased

Initial runtime seed for a ROS2-native VLA adapter hub.

### Added

- Stable Python API: `load_model()` and `list_models()`.
- Core typed runtime boundary: `VLAObservation`, `VLAAction`, `VLAActionChunk`, `ActionSpec`.
- Built-in adapter registry with Python entry-point support.
- Always-available `dummy` adapter.
- Lazy OpenVLA adapter scaffold.
- Remote inference server/client with FastAPI schemas.
- Typer CLI: list, info, predict, serve, bench, demo, compare.
- PyBullet pick-and-place smoke demo and GIF generation.
- PyBullet runtime comparison commands, remote endpoint maps, and JSON manifests.
- Static HTML report and interactive dashboard generation for comparison results.
- GitHub Pages demo site under `docs/`.
- Dashboard preview and social preview image generation for README and Pages.
- ROS2 packages, messages, node, launch files, and dry-run configs.
- Benchmark scaffolds and smoke benchmark runner.
- Architecture, adapter, ROS2, benchmark, comparison, and safety docs.
- GitHub issue templates, PR template, labels, and contribution guidance.

### Safety

- No direct robot actuation in the core runtime.
- Dry-run ROS2 launch path.
- Heavy model dependencies remain optional.
- Tests run without GPU or model downloads.
