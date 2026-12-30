# Success detection and multi-step tasks

## Task sequencer

`vla_task_sequencer_node` runs a list of instructions in order: it publishes the
current step as `VLAInstruction` (re-sent at `republish_hz` so the runtime's
stale-instruction watchdog stays happy) and moves on when `/vla/task_status`
reports success **for that step's `task_id`** (`<prefix>-<step>-<attempt>`), so a
late "done" from the previous step cannot skip the next one and repeated texts
still reset the detector. With `step_timeout_sec`, a step is retried
`max_retries` times and the sequence then stops as `failed` instead of moving on.
Progress is JSON on `/vla/sequence_status`.

`task_pipeline.launch.py` starts the runtime, `vla_state_success_node` and the
sequencer already wired together (`instruction_msg_type: vla_instruction`
everywhere, `dry_run` defaults to true):

```bash
ros2 launch vla_ros2 task_pipeline.launch.py \
  steps_json:='["Put the red cube on the blue cube.", "Put the green cube on the red cube."]' \
  model_name:=smolvla async_chunks:=true   # default model_name:=dummy
```

`ros2-smoke` checks this end to end (`tests/test_task_pipeline_launch.py`): with
two synthetic pick-and-places, the runtime's actions carry step 0's instruction
until the first release, then step 1's, then the sequence reports `done`.

## Proprioceptive success detector (grasp → release → settle)

Because the VLM could not tell done from not-done frames, `vla_state_success_node`
judges success from `joint_states` alone: the gripper closes onto something and
holds a steady partly-closed value (the object stops it), later opens past that
value (release), then closes or the arm goes still. One frame cannot separate
start from end (the arm rests in both); the sequence can. It publishes the same
`VLATaskStatus` on `/vla/task_status` (`answer_text` = phase:
`searching` → `holding` → `released` → `done`) and resets on each new instruction.

```bash
ros2 run vla_ros2 vla_state_success_node --ros-args \
  -p state_joint_names:="[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]"
python scripts/state_success_eval_lerobot.py --train-episodes 0-9   # needs [smolvla]
```

On every `svla_so100_stacking` episode (thresholds in SO-100 units, tuned on
episodes 0–9; [`docs/assets/state_success_svla_so100_stacking.json`](assets/state_success_svla_so100_stacking.json)):

| split | fired | false alarm by 30% / 50% | fires at (median, earliest) |
|---|---:|---:|---|
| tuning, ep 0–9 | 10 / 10 | 0 / 0 | 81 %, 70 % of the episode |
| held out, ep 10–55 | 41 / 46 | 0 / 0 | 85 %, 71 % |

The 5 held-out episodes it skips are broken recordings (1–28 frames, or a gripper
that never moves), so no grasp happened. One threshold, `approach_delta` (5 → 2.5),
was lowered after seeing held-out episode 40, whose gripper only opened to 16
before holding at 13; with 5 it fires on 40/46. Limits: it checks that a
pick-and-place happened, not *where* the object ended up, and thresholds are in
the robot's units (pass `config_json` for e.g. a gripper in metres).

## VLM success detector (optional)

A VLM can watch the same camera at a low rate and report whether the current
instruction is done. It **never publishes actions**; the VLA stays the only
policy. `vla_success_detector_node` asks SmolVLM2 (the VLM family SmolVLA is
built on) a yes/no question per frame, uses P(yes) from the logits, and latches
`success` after `required_consecutive` positive checks. A new instruction resets
the latch.

```bash
pip install -e ".[vlm]"   # separate env from [openvla] (transformers pin differs)

# off-robot check: synthetic stacked vs not-stacked scenes, or --image frame.png
python scripts/vlm_success_check.py --device cuda

# ROS2: publishes vla_ros2_msgs/VLATaskStatus on /vla/task_status
ros2 launch vla_ros2 success_detector.launch.py
ros2 launch vla_ros2 success_detector.launch.py vlm_name:=dummy   # no weights
```

Measured on **CPU** (4 cores, 2026-10-10) with `SmolVLM2-500M-Video-Instruct`,
instruction *put the red cube on top of the blue cube*, synthetic 384×384 scenes
([`docs/assets/vlm_success_synthetic_cpu.json`](assets/vlm_success_synthetic_cpu.json)):

| scene | P(yes) | judged | latency |
|---|---:|---|---:|
| red cube stacked on blue | 0.537 | success | 15.7 s |
| red cube beside blue | 0.409 | not done | 16.7 s |

The margin is small and these are cartoon scenes, not camera frames: calibrate
`threshold` on real frames from your setup before trusting it.
`SmolVLM2-256M` did not separate the two scenes (0.137 vs 0.123).
`image_splitting:=false` cuts CPU latency to ~1 s but also collapses the margin
(0.436 vs 0.413), so it stays on by default; on a GPU the default is fast enough.

**On real frames it does not work yet.** Calibrating on `svla_so100_stacking`
(first frame of an episode = not done, last = done; episodes 0–2, CPU,
[`docs/assets/vlm_success_real_frames_cpu.json`](assets/vlm_success_real_frames_cpu.json)):

| VLM | camera | prompt | AUROC |
|---|---|---|---:|
| SmolVLM2-500M | top | default | 0.11 |
| SmolVLM2-500M | wrist | default | 0.22 |
| SmolVLM2-500M | top | cube relation | 0.67 |
| SmolVLM2-2.2B | top | default | 0.56 |

A two-frame variant (`compare_with_start`: the start-of-task frame plus the
current one) did not fix it either: on episodes 0–5 with harder negatives
(start and 30%, when the red cube is in the gripper), SmolVLM2-500M scored
AUROC 0.24 single-frame vs 0.39 two-frame
([`docs/assets/vlm_success_two_frame_cpu.json`](assets/vlm_success_two_frame_cpu.json)).

AUROC 0.5 is chance, and with 3 + 3 frames these are noisy. Treat
`/vla/task_status` as experimental until a VLM/prompt clears this on your camera:
`python scripts/vlm_calibrate_lerobot.py` (or notebook 04 on a GPU) picks the
threshold and reports AUROC.

## Goal planner (experimental)

`vla_task_sequencer_node` can also start from one goal instead of a step list:
`planner:=static` (default) uses the goal as the single instruction;
`planner:=hf_tower` asks a local instruction-tuned LLM
(`vla_ros2.planner.HFTowerPlanner`), per tower, only to copy the cube colors in
the order the goal names them and say whether that order is `top_down` or
`bottom_up` (`[{"order": ..., "colors": [...]}, ...]`); `parse_towers` puts them
bottom to top and `towers_steps` writes the "Put the X cube on the Y cube."
steps, so the model never reorders anything. `planner:=hf` (`HFPlanner`) asks
the LLM for the steps themselves.

With `planner_cross_check:=true` (default) `hf_tower` asks a second time for
plain bottom-to-top lists and refuses to plan (`PlanError`, the sequencer does
not start) unless both answers give the same towers.

```bash
ros2 launch vla_ros2 task_pipeline.launch.py planner:=hf_tower \
  goal:="Make a stack with red on top, green under it, blue under it."
python scripts/planner_eval.py --planner hf_tower --every 3            # one tower
python scripts/planner_eval.py --planner hf_tower --goals multi        # two towers
```

`vla_ros2.planner_eval` has two goal sets, both with colors not used in the
prompt examples. `tower_tasks` are single towers (2–4 cubes) in seven phrasings:
three (bottom-up, top-down, chain: "Stack the red cube on the green cube on the
blue cube.") match a few-shot example, four are in no example
(`HELD_OUT_PHRASINGS`: "From top to bottom, the tower is red, green, blue.", the
bottom-to-top list, "Put red on top of green, green on top of blue.", "Red goes
on top. Below it is green. Blue is at the base."). `multi_tower_tasks` are 80
"Build two separate towers. First: … Second: …" goals over six colors.
`simulate` replays a plan from all cubes on the table and rejects a step that
moves a covered cube or stacks onto one, so any valid order scores.

On CPU ([`docs/assets/planner_cross_check_eval_cpu.json`](assets/planner_cross_check_eval_cpu.json));
*wrong* = a plan was returned but is not correct (what the robot would run),
*refused* = cross-check disagreed or the reply was unusable:

| model | one tower (140): correct / wrong / refused | unchecked | two towers (80): correct / wrong / refused | unchecked | `hf`, two towers |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 62 / **0** / 78 | 114 | 8 / 8 / 64 | 13 | 0 / 79 / 1 |
| Qwen2.5-1.5B-Instruct | **110** / **0** / 30 | 128 | 22 / 5 / 53 | 56 | 15 / 65 / 0 |
| Qwen2.5-3B-Instruct | 90 / **0** / 50 | 111 | 27 / 0 / 53 | 51 | 2 / 78 / 0 |

*unchecked* is the first answer alone (`--no-cross-check`). With the check no
single-tower plan was wrong on any model; with 1.5B it refuses 30 goals, 18 of
which the first answer had right. Two towers are much harder: the check
format (bottom-to-top lists) fails on top-down phrasings, so most are refused,
and both formats misread two-tower chains the same way, so 1.5B still returns
5 wrong plans. Supporting several towers cost some single-tower accuracy
(unchecked 1.5B 131 → 128, 3B 128 → 111; the earlier one-tower prompt is in
[`docs/assets/planner_tower_eval_cpu.json`](assets/planner_tower_eval_cpu.json)
together with the `hf` and prototype comparisons). Small follow-up questions
("is blue above or below red?") were no better than chance as a check on 1.5B.
Check the printed plan before running it, or pass `steps_json` yourself.
