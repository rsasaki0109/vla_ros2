# Demos

## Scripted PyBullet (baseline runtime loop)

![vla_ros2 PyBullet pick-and-place driven by the runtime](assets/sim_demo.gif)

A **Franka Panda in a PyBullet physics sim** performing pick-and-place, driven
through the real `vla_ros2` runtime: every control tick builds a
`VLAObservation`, calls `load_model("scripted")`, and the returned
`VLAAction` end-effector delta + gripper channel command the arm. It is the
`scripted` baseline adapter (not a learned VLA), but the loop, the physics, and
the action stream are real.

Reproduce: [`scripts/record_sim_demo.py`](../scripts/record_sim_demo.py)

## SmolVLA closed-loop (learned policy)

![SmolVLA inference on a LeRobot-aligned SO-100 kinematic stand-in](assets/smolvla_so100_demo.gif)

**Real SmolVLA inference** (`lerobot/smolvla_base`) in a closed loop on a
LeRobot-aligned SO-100 kinematic stand-in initialized from
`lerobot/svla_so100_stacking`. When available, the demo uses a fine-tuned checkpoint
under `checkpoints/smolvla_so100_stacking_20k/` instead of the base model.

Reproduce: [`scripts/record_smolvla_so100_demo.py`](../scripts/record_smolvla_so100_demo.py)

Fine-tune on the same dataset (optional; improves task fit vs `smolvla_base` alone):

```bash
STEPS=20000 BATCH_SIZE=16 OUTPUT_DIR=checkpoints/smolvla_so100_stacking_20k ./scripts/finetune_smolvla_so100.sh
./scripts/record_finetuned_gz_demo.sh   # after training; rewrites gz_smolvla_demo.gif
```

Quick wiring check: `./scripts/finetune_smolvla_so100.sh` (200 steps).

## SmolVLA × Gazebo actuation (ROS2 closed loop)

![SmolVLA inference driving Gazebo arm actuation](assets/gz_smolvla_demo.gif)

**Real SmolVLA inference** through the ROS2 runtime, SO-100-style camera rendered from
live `joint_states`, and 6D joint commands into `joint_trajectory_controller`.
Camera views are synthetic (not Gazebo RGB); joint motion is from the real sim graph.
Demo GIF uses a fine-tuned checkpoint (`checkpoints/smolvla_so100_stacking_20k/`).

Reproduce: [`scripts/record_gz_smolvla_demo.sh`](../scripts/record_gz_smolvla_demo.sh)

### base vs fine-tuned (same episode, 2026-06-09)

Instruction: *Put the red cube on top of the blue cube.* (`svla_so100_stacking`
episode 0). Metrics: [`docs/assets/gz_smolvla_compare_metrics.json`](assets/gz_smolvla_compare_metrics.json).

**Offline kinematic loop** (60 steps, blend 0.35) — policy difference is visible:

| checkpoint | max joint Δ | GIF |
|---|---:|---|
| `lerobot/smolvla_base` | 175.5 | ![SmolVLA base offline](assets/gz_smolvla_offline_base.gif) |
| fine-tuned 20k | 7.6 | ![SmolVLA fine-tuned offline](assets/gz_smolvla_offline_finetuned.gif) |

**Gazebo closed loop** (60 s capture after runtime warmup, actuation on) —
inference publishes `/vla/action` (42–44 msgs/run). Joint displacement in sim
remains negligible (`max_joint_delta_rad` ≪ 1e-6); actuation scaling is still
under investigation:

| checkpoint | actions | max joint Δ (rad) | GIF |
|---|---:|---:|---|
| `lerobot/smolvla_base` | 42 | ~0 | ![SmolVLA base Gazebo](assets/gz_smolvla_demo_base.gif) |
| fine-tuned 20k | 44 | ~0 | ![SmolVLA fine-tuned Gazebo](assets/gz_smolvla_demo_finetuned.gif) |

Reproduce both: [`scripts/record_gz_smolvla_compare.sh`](../scripts/record_gz_smolvla_compare.sh)

Launch manually: [ros2/SIM.md](../ros2/SIM.md) (`gz_smolvla.launch.py`; GPU required).

## VLA Playground (browser)

Try adapters locally or drive a **Gazebo sim graph** (no real robot):

```bash
pip install -e ".[playground,smolvla]"

# Local inference or side-by-side adapter comparison (first tab)
python scripts/vla_playground.py

# Gazebo closed loop + browser (two terminals)
./scripts/launch_playground_gz.sh
python scripts/vla_playground.py --ros
# open http://127.0.0.1:7860 → "ROS2 live" tab → Send instruction
```
