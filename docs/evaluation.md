# Evaluation

## Offline evaluation (recorded demos)

`scripts/eval_offline_lerobot.py` replays recorded LeRobot episodes: at every
N-th frame the policy predicts a 50-step chunk from the recorded cameras and
joints, scored against what the demonstrator did next, beside a **hold-state
baseline** (keep the current joints). It measures imitation error, not task
success; use episodes the checkpoint did not train on.

```bash
python scripts/eval_offline_lerobot.py --device cuda --episodes 50 51 52 \
  --pretrained <your-finetuned-checkpoint>
```

On CPU, episode 0, every 150th frame
([`docs/assets/offline_eval_smolvla_base_ep0_cpu.json`](assets/offline_eval_smolvla_base_ep0_cpu.json)):
`lerobot/smolvla_base` MAE **39.8°** vs hold-state **4.6°**. `smolvla_base`
emits ±1-scale normalized actions and expects `camera1..3` rather than the
dataset's `top`/`wrist`, so it must be fine-tuned before it means anything on
SO-100. This also explains why `smolvla_base` barely moves the Gazebo arm.

## Bag benchmark (latency on recorded topics)

`bag_benchmark.launch.py` plays a rosbag2 recording (`sensor_msgs/Image`, optionally
`JointState` and the instruction) into `vla_runtime_node` and writes one JSONL file: every
inference, action and status change, then a summary with latency p50/p95/max, action rate,
longest gap, stalls, and how far the action moves inside a chunk and at a chunk switch.

```bash
ros2 bag record /camera/image_raw /joint_states /vla/instruction -o my_bag
ros2 launch vla_ros2 bag_benchmark.launch.py bag:=my_bag output:=run.jsonl \
  async_chunks:=true model_name:=vla_cpp \
  model_kwargs_json:='{"action_dim": 6, "state_dim": 6, "state_key": "joint_position"}'
```

- Inputs and actions use private `/vla/bag_benchmark/...` topics, so nothing reaches
  `/vla/action` or a connected controller.
- Set `image_topic`, `joint_state_topic` and `instruction_topic` to the names in the bag, or
  `instruction:="..."` if it was not recorded. Compressed images are not supported.
- It is open loop: the recorded camera does not react to the actions, so it measures timing
  and smoothness, not task success.
- `max_playback_lag_sec` in the summary shows how late playback ran; if it is not small, the
  machine was overloaded and the other numbers are unreliable.
- To report a problem on a real robot, attach the JSONL. It has no images, but it does contain
  the actions, and chunk records may contain the instruction text.

## Adapter comparison (measured locally)

Same synthetic input through each adapter: instruction
`stack the red block on the blue block`, state `[0, 45, 90, 0, 0, 0.5]`,
256×256 RGB frame (seed 0). Measured on **GPU** with
`.venv-smolvla` on **2026-06-08**.

This compares **runtime wiring and latency**, not robot task success. Action
dimensions differ by adapter (7-DoF eef delta vs 6-DoF joint-style SmolVLA).

| model | checkpoint | ok | load | infer | shape | action (preview) |
|---|---|---:|---:|---:|---|---|
| `dummy` | — | yes | 0.6 ms | 0.0 ms | 7 | all zeros |
| `random` | — | yes | 0.5 ms | 0.1 ms | 7 | seeded random eef delta |
| `scripted` | — | yes | 0.0 ms | 0.1 ms | 7 | `[0.2, -0.1, 0.2, 0, 0, 0, 1]` |
| `smolvla` | `lerobot/smolvla_base` | yes | 40.6 s | 1014 ms | 6 | `[-0.29, 0.15, 0.22, 0.27, 1.67, -0.08]` |
| `smolvla` | fine-tuned 20k | yes | 33.1 s | 1224 ms | 6 | `[2.63, 95.39, 111.53, 43.74, 57.35, 5.95]` |
| `pi0` | `lerobot/pi0_base` | no | — | — | — | gated HF repo (token required) |
| `openvla` | `openvla/openvla-7b` | no | — | — | — | `[openvla]` extra not installed |

Fine-tuned SmolVLA outputs larger-magnitude 6D actions on this synthetic frame
than `smolvla_base`; that reflects checkpoint fit, not a sim/robot success rate.

Reproduce:

```bash
.venv-smolvla/bin/python scripts/compare_vla_models.py \
  --models dummy random scripted smolvla \
  --instruction "stack the red block on the blue block" \
  --state-json '{"state": [0, 45, 90, 0, 0, 0.5]}' \
  --device cuda \
  --out docs/assets/vla_compare_local.json

.venv-smolvla/bin/python scripts/compare_vla_models.py \
  --models smolvla \
  --pretrained smolvla=checkpoints/smolvla_so100_stacking_20k/checkpoints/020000/pretrained_model \
  --instruction "stack the red block on the blue block" \
  --state-json '{"state": [0, 45, 90, 0, 0, 0.5]}' \
  --device cuda \
  --out docs/assets/vla_compare_smolvla_finetuned.json
```

Full summary: [`docs/assets/vla_compare_summary.json`](assets/vla_compare_summary.json)
