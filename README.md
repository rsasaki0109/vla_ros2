# vla_ros2

ROS2-native on-robot runtime for Vision-Language-Action (VLA) models.

![A simulated robot arm opens drawers, uses a stove, shelves a book and packs groceries from text instructions](docs/assets/libero_montage.webp)

<sub>`vla_runtime_node` driving the [LIBERO](https://libero-project.github.io/) simulator over ROS 2
topics, with one SmolVLA checkpoint for every task. Selected successful runs, sped up; the simulator
runs slower than real time to match CPU inference.</sub>

[![CI](https://github.com/rsasaki0109/vla_ros2/actions/workflows/ci.yml/badge.svg)](https://github.com/rsasaki0109/vla_ros2/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![ROS2](https://img.shields.io/badge/ROS2-Jazzy-22314E)](ros2)

> VLA models move fast; robots need a stable runtime interface.
> `vla_ros2` wires **camera + instruction + robot state** to **typed actions**
> and publishes them on ROS2 topics, running inference locally on the robot.

```text
camera + instruction + robot state + timestamp
  -> stable VLA adapter boundary (local inference)
  -> typed VLAAction / VLAActionChunk
  -> ROS2 topic (/vla/action, /vla/action_chunk) + /diagnostics
```

**What you get**

- One node that loads a VLA model, runs it on the robot and publishes typed actions.
  [Swap the model](docs/libero.md#swap-the-model) without touching the rest of the robot.
- Motion that continues during inference: [async action chunks](docs/async_chunks.md).
- Safe bring-up: `dry_run` by default, action limits, stale-input watchdog.
- [Multi-step tasks](docs/multi_step_tasks.md): success detection from the joints and a sequencer.
- [Tools to measure it](docs/evaluation.md): recorded demos, rosbags, LIBERO success rate.

## Models and speed

| Model | Runs with | One inference | Runs LIBERO at |
|---|---|---:|---|
| SmolVLA | `vla_cpp`, images on OpenVINO | 1.6 s, CPU | 5 Hz, or [10 Hz](docs/libero.md#half-of-real-time) |
| SmolVLA | `vla_cpp` | 3.6 s, CPU | 3 Hz |
| Evo-1 | `vla_cpp`, images on OpenVINO | 7 s, CPU | 1.4 Hz |
| Evo-1 | `vla_cpp` | 17 s, CPU | 0.6 Hz |
| SmolVLA | `smolvla` (PyTorch) | about 1 s, GPU | – |
| OpenVLA, π0 | `openvla`, `pi0` (PyTorch) | not measured | – |

CPU: three cores of a server CPU with AMX, and `vla-server` built on that machine. The released
`vla-server` does not use AMX: with it, on a CPU without AMX, SmolVLA took 7–8 s with `vla_cpp` alone and
ran at 1.5 Hz. The simulator takes one step per action and 20 Hz is real time. An inference predicts 50 steps for SmolVLA, so the arm keeps moving in between. Details:
[LIBERO](docs/libero.md), [vla.cpp](docs/vla_cpp.md), [GPU comparison](docs/evaluation.md#adapter-comparison-measured-locally).
`dummy`, `random` and `scripted` need no weights and serve bring-up and tests; `groot` is a placeholder.
Inference always runs on the robot; there is no remote-server path.

## Try it without a robot

A LIBERO scene stands in for the robot; no GPU needed. You need Ubuntu 24.04 on x86-64 with
[ROS 2 Jazzy](ros2/WORKSPACE.md#1-prerequisites).

**1. Install** (several GB, because the simulator package brings PyTorch)

```bash
git clone https://github.com/rsasaki0109/vla_ros2.git && cd vla_ros2
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -e ".[vla-cpp-openvino]" "lerobot[libero]>=0.5.1,<0.6.0"
python -m colcon build --base-paths ros2 --packages-up-to vla_ros2
hf download vrfai/smolvla-libero-gguf --local-dir models   # 1.1 GB

# The model server, from a vla.cpp release
sudo apt install libzmq5
VLA_CPP=vla.cpp-v1.0.0-linux-x86_64-cpu
curl -L https://github.com/VinRobotics/vla.cpp/releases/download/v1.0.0/$VLA_CPP.tar.gz | tar -xz -C models
```

**2. Run**, each in its own terminal. In the second and third, first run
`source /opt/ros/jazzy/setup.bash && source .venv/bin/activate && source install/setup.bash`.

```bash
# Model server. Bind it to localhost: it has no authentication.
VLA_N_THREADS=3 taskset -c 0-2 models/vla.cpp-v1.0.0-linux-x86_64-cpu/vla-server \
  --bind tcp://127.0.0.1:5555 models/smolvla-libero.gguf

# VLA node
ros2 run vla_ros2 vla_runtime_node --ros-args \
  --params-file ros2/vla_ros2/config/libero.example.yaml -p control_hz:=1.5

# Simulated robot
MUJOCO_GL=egl taskset -c 3 python scripts/libero_ros2_bridge.py --suite libero_goal --task 2
```

The last command prints whether the task succeeded; it does not every time. The server's
`warmup predict failed` message is harmless. On its first start, LIBERO asks for a dataset folder;
answer N. The `taskset` values are for a 4-core machine.

`control_hz` is how many simulator steps run per second. The 3 Hz of the configuration file needs a CPU
with AMX (`grep amx /proc/cpuinfo` prints something) and a `vla-server`
[built on it](https://github.com/VinRobotics/vla.cpp). Next:
[run it faster](docs/libero.md#encode-the-images-on-openvino) or
[switch to Evo-1](docs/libero.md#swap-the-model).

## Run it on your robot

```bash
./scripts/bootstrap_ros2_workspace.sh      # venv, dependencies and colcon build
source install/setup.bash

ros2 launch vla_ros2 smoke.launch.py       # dummy model and synthetic inputs; actions on /vla/action
ros2 launch vla_ros2 openvla.launch.py     # OpenVLA; needs a GPU and the openvla extra
```

The node reads images, an instruction and the robot state, and publishes actions at `control_hz`:

| Direction | Topic (default) | Type |
|---|---|---|
| in  | `/camera/image_raw` | `sensor_msgs/Image` |
| in  | `/vla/instruction` | `std_msgs/String` or `vla_ros2_msgs/VLAInstruction` |
| in  | `/joint_states` | `sensor_msgs/JointState` |
| out | `/vla/action` | `vla_ros2_msgs/VLAAction` |
| out | `/vla/action_chunk` | `vla_ros2_msgs/VLAActionChunk` |
| out | `/vla/status` | `vla_ros2_msgs/VLAStatus` |
| out | `/vla/task_status` | `vla_ros2_msgs/VLATaskStatus` (VLM success detector, optional) |
| out | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` |

Follow [BRINGUP.md](ros2/BRINGUP.md) for topic names, action limits and a phased start, and
[SIM.md](ros2/SIM.md) for Gazebo.

### Safety

- `dry_run` defaults to `true`; actions are not published until you opt in.
- An action-clip guard bounds every action to `[action_low, action_high]`.
- A prediction with a NaN or infinite value is not published. It is logged as an
  error and counted as `rejected_predictions` in `/vla/status` and `/diagnostics`.
- A watchdog flags stale/missing images and instructions and downgrades status.

## Documentation

| | |
|---|---|
| [Workspace](ros2/WORKSPACE.md), [bring-up](ros2/BRINGUP.md), [Gazebo](ros2/SIM.md) | build, real robot, simulation |
| [vla.cpp](docs/vla_cpp.md) | SmolVLA and Evo-1 without PyTorch |
| [LIBERO](docs/libero.md) | the simulator demo, OpenVINO, speed, swapping models |
| [Async chunks](docs/async_chunks.md) | moving during inference, Real-Time Chunking, success rates |
| [Multi-step tasks](docs/multi_step_tasks.md) | success detectors, sequencer, goal planner |
| [Evaluation](docs/evaluation.md) | recorded demos, rosbag latency, adapter comparison |
| [Demos](docs/demos.md) | PyBullet, SO-100, Gazebo, browser playground |
| [notes/](notes) | measurement notes, in Japanese |

[![SmolVLA inference driving Gazebo arm actuation](docs/assets/gz_smolvla_demo.gif)](docs/demos.md)

## Install (Python package)

```bash
pip install -e .                 # core runtime + minimal CLI
pip install -e ".[openvla]"      # + OpenVLA dependencies
pip install -e ".[smolvla]"      # + SmolVLA (LeRobot) dependencies
pip install -e ".[vla-cpp]"      # + client for a local vla.cpp server (no PyTorch)
pip install -e ".[vla-cpp-openvino]" # + its image encoder on OpenVINO
pip install -e ".[playground]"   # + Gradio browser playground
pip install -e ".[vlm]"          # + SmolVLM2 success detector
pip install -e ".[dev]"          # + test/lint tooling
```

Check an adapter without ROS2:

```bash
vla-ros2 list                              # registered adapters
vla-ros2 predict --model dummy             # one local inference
vla-ros2 compare -m dummy -m random -m scripted   # same input, side by side
```

## Colab notebooks

| notebook | what | runtime |
|---|---|---|
| [01 quickstart](notebooks/01_quickstart.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/vla_ros2/blob/main/notebooks/01_quickstart.ipynb) | install, `dummy`/`scripted`, adapter compare | CPU |
| [02 SmolVLA inference](notebooks/02_smolvla_inference.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/vla_ros2/blob/main/notebooks/02_smolvla_inference.ipynb) | load + latency, SO-100 kinematic closed loop GIF | T4 |
| [03 offline eval](notebooks/03_offline_eval.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/vla_ros2/blob/main/notebooks/03_offline_eval.ipynb) | base vs your fine-tune vs hold-state on held-out episodes | T4 |
| [04 VLM success](notebooks/04_vlm_success.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/vla_ros2/blob/main/notebooks/04_vlm_success.ipynb) | calibrate the success threshold on real frames | T4 |

ROS2 and Gazebo are not run in Colab; they stay in CI (`ros2-smoke`, `Gazebo nightly`).

## Layout

```text
src/vla_ros2/         Python package (adapter runtime)
  core/               typed contracts: VLAObservation/Action/ActionChunk, registry
  adapters/           dummy, random, scripted, openvla, smolvla, pi0, groot
  runtime/            local runtime, action-clip guard + watchdog, diagnostics
  cli/                minimal off-robot sanity CLI (vla-ros2 list / predict)
ros2/vla_ros2/        ROS2 ament_python package: runtime node, launch, config
ros2/vla_ros2_msgs/   ROS2 messages: VLAAction, VLAActionChunk, VLAStatus, VLAInstruction
```

This project was previously `vla_zoo`, a broad runtime/benchmark/adapter hub.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests ros2
mypy src/vla_ros2
pytest
```

`tests/test_ros2_package_metadata.py` validates the `ros2/` package shape
(package.xml, setup.py entry points, messages, launch files) without requiring
a ROS2/colcon install, so CI guards the ROS2 integration on every push.

## License

Apache-2.0. See [LICENSE](LICENSE).
