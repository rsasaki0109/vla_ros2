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
`.venv-navigation` and downloads the model and the house, about 3 GB in total. The house is
[AWS RoboMaker's small house](https://github.com/aws-robotics/aws-robomaker-small-house-world).

```text
Gazebo camera -> vla_runtime_node (OmniVLA-edge, 3 actions/s) -> /house/action
  -> vla_controller_bridge_node -> /house/cmd_vel -> wheels
```

## What to expect

From the start of the demo, a spot chosen because all three goals work from it, the robot arrived in all
12 runs, 4 for each instruction, after 13 to 16 s. From four other starts nearby it reached the
refrigerator and the blue chair every time, but from two of them it drove past the wooden door.

- **It does not stop by itself.** The demo knows where the three objects are and stops sending the
  instruction within 1.2 m; the node then stops on the stale instruction. The model does not get the
  position. On a robot, you need your own check for the arrival.
- **It is no collision avoidance.** Nothing keeps the robot from driving into furniture or people.
- **Short descriptions work**, such as "blue chair". Another object needs its position, to tell when to
  stop: `./scripts/run_navigation_demo.sh "sofa" --goal 0.3 -1.9`. `START="3.6 -1.6 -0.3"` starts
  elsewhere (x, y, heading).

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
