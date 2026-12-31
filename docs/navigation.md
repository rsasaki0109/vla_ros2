# Navigation in a simulated house

The `omnivla-edge` adapter drives a wheeled robot to what the instruction names, from one forward camera
and without a map. The model is [OmniVLA-edge](https://github.com/NHirose/OmniVLA) (108M parameters, code
and weights under the MIT license); it takes about 0.1 s per inference on three CPU cores.

```bash
./scripts/run_navigation_demo.sh                  # "refrigerator"
./scripts/run_navigation_demo.sh "blue chair"     # same start, another goal
./scripts/run_navigation_demo.sh "wooden door"
```

You need Ubuntu 24.04 with [ROS 2 Jazzy](../ros2/WORKSPACE.md#1-prerequisites) and
`sudo apt install ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge`; no GPU. The first run installs into
`.venv-navigation` and downloads the models and the house, about 3.5 GB in total. The house is
[AWS RoboMaker's small house](https://github.com/aws-robotics/aws-robomaker-small-house-world).

```text
Gazebo camera -> vla_runtime_node (OmniVLA-edge, 3 actions/s) -> /house/action
  -> vla_controller_bridge_node -> /house/cmd_vel -> wheels
Gazebo camera -> vla_arrival_node (OWL-ViT, 2 checks/s) -> /house/task_status -> stop
```

## What to expect

From the start of the demo, a spot chosen because all three goals work from it, the robot stopped at its
goal in all 12 runs, 4 for each instruction. From four other starts, not used to tune anything, it did in
all 12 runs. It came to rest 0.5 to 1.7 m from the middle of the object, after 9 to 21 s of driving. Told
to go to a "bed" or an "elephant", which the house does not show there, it did not report an arrival.

Not every start works: from one spot the robot drove past the wooden door.

- **The goal must be in view at the start.** The robot does not look around for it.
- **It is no collision avoidance.** Nothing keeps the robot from driving into furniture or people.
- **Short descriptions work best**, such as "blue chair". `START="3.6 -1.6 -0.3"` starts elsewhere
  (x, y, heading).

## Stopping at the goal

OmniVLA-edge does not say when it has arrived, so `vla_arrival_node` watches the same camera. An
open-vocabulary detector, [OWL-ViT](https://huggingface.co/google/owlvit-base-patch32) (Apache-2.0, about
0.6 s on two CPU cores), finds the object that the instruction names. Where the bottom of its box meets
the floor gives the distance. Two checks in a row within `near_m` (1.5 m) report `success` on the
`VLATaskStatus` topic; the sender then stops repeating the instruction, and the runtime stops the robot.

It works with other navigation models too:

```bash
ros2 run vla_ros2 vla_arrival_node --ros-args \
  -p camera_height_m:=0.4 -p camera_horizontal_fov_rad:=1.9
```

- The camera must look straight ahead, and the object must stand on a flat floor.
- The robot must be slow enough for two checks inside `near_m`. Too close, the object fills the image and
  is no longer found.
- Something that is already near when the instruction comes does not count, because that is often the
  previous goal.
- **The detector mixes up similar objects.** In this house a refrigerator close by also passes for a
  "wooden door".

Two simpler ways did not work in this house: the distance that OmniVLA-edge itself predicts stayed at 3–7 m
in front of the goal, and SmolVLM2-500M gave nearly the same answer near and far (AUROC 0.61 on 30 images).

## Use the adapter

```bash
pip install -e ".[omnivla]"
```

```python
from vla_ros2 import load_model

model = load_model("omnivla-edge", device="cpu", max_linear=0.3, max_angular=0.3)
action = model.predict(image, "refrigerator")   # call it every 1/3 s: it remembers the last 6 images
action.data                                     # forward m/s, yaw rad/s
action.metadata["waypoints_m"]                  # the predicted path: 8 points, (forward, left)
```

In ROS 2, set `model_name: omnivla-edge`; the action space is `base_twist`.
[`house_navigation.example.yaml`](../ros2/vla_ros2/config/house_navigation.example.yaml) has the whole
configuration, but **for the simulator only**: it turns `dry_run` off and enables actuation. Both are off
by default. An inference starts on one tick and its action goes out on the next, so `control_hz: 6` gives
3 actions per second.

The adapter contains only the part of the network that a language goal uses. Its waypoints are those of the
original code. Goals given as an image or a pose are not supported.

## Record a video

`--save run.json` keeps the path and the predicted waypoints, and
[`record_navigation.py`](../scripts/record_navigation.py) renders them afterwards.
