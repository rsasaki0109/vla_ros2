# Changelog

All notable changes to `vla_ros2` are documented here.

## [Unreleased]

- Navigation: the `omnivla-edge` adapter (`[omnivla]`) drives a wheeled robot to what the instruction
  names, on a CPU, and `vla_controller_bridge_node` publishes its `base_twist` actions as `Twist`.
  `scripts/run_navigation_demo.sh` runs it in a simulated house (`docs/navigation.md`).
- `vla_arrival_node` tells from the camera when a mobile robot has arrived at the object that its
  instruction names. The navigation demo stops with it and no longer needs the object's position.
- `vla_goal_search_node` turns the robot until its goal comes into view and only then lets the policy
  drive. With `vla_task_sequencer_node`, the navigation demo visits several goals in one drive.
  If a full turn shows nothing, a less certain sight of the goal is enough.
- `vla_obstacle_stop_node` limits a `Twist` with a laser scan, so that a mobile robot stops before it hits
  something. The navigation demo uses it.
- `vla_obstacle_stop_node` stops earlier for what moves, such as people, when it has `odom_topic`. Its status
  has `moving_points`.
- `vla_arrival_node` can report that the robot was at its goal from the start, after a look all around. This
  needs `odom_topic`.
- `vla_detour_node` lets Nav2 drive around an obstacle in front of which the policy is stuck, to where the
  goal was last seen. `vla_arrival_node` also reports the direction of the object and the time of the image.
  The navigation demo now needs Nav2 (`apt` packages; the script names them).
- `vla_goal_search_node` with `explore: true` looks for a goal in other rooms. After a full turn in vain,
  `vla_detour_node` lets Nav2 drive to a place from which the camera can see more, without a map made
  beforehand. The navigation demo uses it.
- The robot remembers from where it saw a later goal on its way, and looks there first when the goal comes.
  `vla_task_sequencer_node` names the later goals in `metadata_json` (`next`), `vla_arrival_node` reports
  those in view (`others`), and `vla_goal_search_node` with `explore: true` uses them.
- `vla_arrival_node` with `search_status_topic` asks for two clear sights while the robot explores, so that it
  does not stop at something similar that it only passes.
- `vla_goal_search_node` with `explore` goes to where it lost a goal on the way before it looks elsewhere.
- `vla_goal_search_node` no longer stops exploring for good when `vla_detour_node` is still driving around something.
- Exploring notices walls that the laser scanner does not see, such as glass, instead of driving against them.
- `vla_goal_search_node` tries once more to get to where it saw a goal when Nav2 could not get there.
- `vla_arrival_node` accepts a lower score from close by for an object that the robot has followed from afar.
- The navigation demo also runs in a bookstore and a hospital: `WORLD=hospital ./scripts/run_navigation_demo.sh`.
- `vla_goal_search_node` with `explore` has a closer look where several doubtful sights agree on one place, before
  it explores further.
- `vla_arrival_node` also asks for two clear sights after a look all around while the robot explores. It could
  take a sofa for a bed there.
- `vla_obstacle_stop_node` with `floor_scan_topic` stops before a hole or a step down, which it sees with a second
  laser scanner that is tilted towards the floor. The navigation demo has one. In the hospital, the ground below
  the floor is there again.
- Nav2 drives around holes and steps down in the navigation demo: `vla_obstacle_stop_node` publishes them on
  `floor_points_topic`, and `house_nav2.example.yaml` has a costmap layer for them.
- `vla_arrival_node` no longer forgets a clear sight of the goal when the robot stops in front of it after
  exploring; the second one may come then.
- `vla_cpp`: Evo-1 GGUFs (`model: evo1`), checked in the LIBERO simulator through ROS 2
  (`libero_evo1.example.yaml`, `libero_ros2_bridge.py --binary-gripper`).
- `vla_cpp`: `vision_gguf` encodes the images on OpenVINO (`[vla-cpp-openvino]`,
  `libero_openvino.example.yaml`, `libero_evo1_openvino.example.yaml`). On a CPU with AMX an inference
  took 1.6 s instead of 3.6 s with SmolVLA, and 7 s instead of 17 s with Evo-1.
- `scripts/run_libero_demo.sh` installs, downloads and runs the LIBERO demo with one command,
  with SmolVLA or Evo-1 (`MODEL=evo1`). A weekly workflow runs it from scratch.
  It installs into its own environment, apart from the system Python packages and other LIBERO installations.
- `libero_ros2_bridge.py --render-every STEPS` renders less often, so that the LIBERO demo can run at
  10 Hz. For high rates only, since the node rejects images older than 1 s. The bridge no longer
  inserts still steps after a slow rendering.
- `eval_libero.py` skips the renderings it does not need; a reset had undone that. Results do not change.
- The README is a short overview now; the details moved to `docs/`.
- `bootstrap_ros2_workspace.sh` builds again: its virtual environment could not see the ROS build tools.
- The LIBERO instructions pin LeRobot 0.5, because 0.7 no longer includes the environment they use.
- Stopping a node with Ctrl+C or SIGTERM exits with code 0 instead of a traceback, also under
  `ros2 launch`, where a Ctrl+C arrives twice. A SIGTERM right after the start is no longer missed.
- `eval_libero.py` records the SmolVLA checkpoint and refuses to continue an output file of another one.
  It used to skip those episodes as already done (#41).

## [0.1.0] - 2026-12-30

First release. The project was `vla_zoo`, a broad runtime / benchmark / adapter hub, and now does
one job: run a VLA policy on a robot through ROS 2, with inference on the robot itself.

### Runtime

- `vla_runtime_node`: camera images, an instruction and the robot state in; `VLAAction` /
  `VLAActionChunk`, status and diagnostics out. `extra_image_topics_json` adds further cameras.
- `async_chunks`: keep executing the current action chunk while the next one is inferred.
- `rtc_overlap_steps`: Real-Time Chunking, so that a new chunk continues the plan being executed
  (off by default; `smolvla` and `vla_cpp`).
- Python API (`load_model()`, `list_models()`, typed observations and actions) and a small CLI for
  checks without ROS: `vla-ros2 list` / `predict` / `compare`.

### Adapters

- `smolvla`: SmolVLA through LeRobot.
- `vla_cpp`: SmolVLA through a local vla.cpp `vla-server`, without PyTorch (experimental).
- `openvla` and `pi0`: included, not measured by this project. `groot`: placeholder only.
- `dummy`, `random` and `scripted` need no weights and serve for bring-up and tests.
- Third-party packages can register adapters through the `vla_ros2.adapters` entry point.

### Robots and simulators

- `scripts/libero_ros2_bridge.py`: the LIBERO simulator as a robot on ROS 2 topics.
- `vla_ros2_gz`: Gazebo demo with an arm, including SmolVLA in the loop.
- Example bridges: `vla_controller_bridge_node` (`Twist`), which stops when actions stop, and
  `vla_servo_bridge_node` (MoveIt Servo), a preview until `enable_actuation:=true` (#5).

### Task level

- Success detection from the gripper and joints (`vla_state_success_node`) or from a vision-language
  model (`vla_success_detector_node`, experimental).
- `vla_task_sequencer_node` for multi-step instructions, and an experimental goal planner.

### Evaluation

- `bag_benchmark.launch.py`: latency, stalls and action jumps on a rosbag2 recording (#4).
- `scripts/eval_libero.py`: LIBERO success rate for execution modes and backends.
- `scripts/eval_offline_lerobot.py` and `scripts/compare_smolvla_backends.py`: action error against
  recorded demonstrations, and between backends.

### Safety

- `dry_run` is on by default: no action is published until you opt in.
- Actions are clipped to configured limits, and a prediction with a NaN or infinite value is
  rejected as a whole (#22).
- Stale images or instructions stop the actions.
- A new instruction drops the current plan, including one still being inferred.

### Coming from `vla_zoo`

- Renamed: package `vla_zoo` -> `vla_ros2`, ROS 2 module `vla_ros2_ros`, messages `vla_ros2_msgs`.
- Removed: the remote-GPU HTTP path, the benchmark and comparison report generators, the dashboard
  and the demo site.
