# Navigation in a simulated house

The `omnivla-edge` adapter drives a wheeled robot to what the instruction names, from one forward camera
and without a map. The model is [OmniVLA-edge](https://github.com/NHirose/OmniVLA) (108M parameters, code
and weights under the MIT license); it takes about 0.1 s per inference on three CPU cores.

```bash
./scripts/run_navigation_demo.sh                 # "refrigerator", then "blue chair", then "wooden door"
./scripts/run_navigation_demo.sh "blue chair"    # one goal
WORLD=hospital ./scripts/run_navigation_demo.sh  # elsewhere, see below
```

You need Ubuntu 24.04 with [ROS 2 Jazzy](../ros2/WORKSPACE.md#1-prerequisites), Gazebo and Nav2; no GPU. The
script names the packages that are missing. The first run installs into `.venv-navigation` and downloads the
models and the house, about 3.5 GB in total. The house is
[AWS RoboMaker's small house](https://github.com/aws-robotics/aws-robomaker-small-house-world).

```text
vla_task_sequencer_node   the next goal                                     -> /house/goal
vla_arrival_node          goal + camera: in view? how far? arrived?         -> /house/task_status
vla_goal_search_node      turns until the goal is in view, or looks elsewhere -> /house/instruction
vla_runtime_node          instruction + camera: OmniVLA-edge, 3 actions/s   -> /house/action
vla_controller_bridge_node                                                  -> /house/cmd_vel_policy
vla_detour_node           the policy's velocity; Nav2's if stuck or exploring -> /house/cmd_vel_raw
vla_obstacle_stop_node    stops in front of what the laser scanner sees     -> /house/cmd_vel
```

## What to expect

The robot reached all three goals in 14 of 15 drives, in 50 to 90 s each:

| Drives | Reached all three |
|---|---|
| In the order of the demo | 2 of 2 |
| The same order from two other places | 3 of 3 |
| The five other orders, twice each | 9 of 10 |

The one failure was "blue chair", then "refrigerator": the robot stopped at a chair 1.6 m from the refrigerator.
What was already near when the instruction came did not count then (see below), so it kept turning until the
time was up. It never reported an arrival at the wrong place: it was 0.7 to 1.6 m from the middle of the object
each time. Asked for an "elephant", it turned until the time was up.

These drives were without `vla_obstacle_stop_node`. With it, the robot reached all three goals in 16 of 17
drives; once it drove past a chair and lost it.

With `odom_topic` for `vla_arrival_node` (see below), it reached every goal in 11 of 11 drives, 30 goals in all.
Four of them began right in front of a goal, or of something that passes for one.
Later it once took a white cabinet beside the wooden door for the refrigerator; the check is stricter since.

- `BOX="5.0 -2.35"` puts a box in the way: the robot stops 8 cm in front of it, and Nav2 drives around it
  ([video](#driving-around-obstacles)).
- `"bed"` and `"blue ball"` are not in view from the start: the robot looks for them in the other rooms.
- For each goal it has 15 minutes; `--timeout 120` after the goals makes that two.
- If the simulator stops at once and its log says nothing, software rendering may be using instructions that your
  (virtual) CPU lacks. `export GALLIUM_OVERRIDE_CPU_CAPS=avx` helped on one machine.
- **Short descriptions work best**, such as "blue chair". `START="3.6 -1.6 -0.3"` starts elsewhere
  (x, y, heading).

## In a bookstore and a hospital

`WORLD=bookstore` and `WORLD=hospital` take the robot to AWS RoboMaker's
[bookstore](https://github.com/aws-robotics/aws-robomaker-bookstore-world/tree/ros2) and
[hospital](https://github.com/aws-robotics/aws-robomaker-hospital-world/tree/ros2). Every threshold on this page
was chosen in the house, and none was changed for them. What the robot does about doubtful sights and lost goals
was improved after failures in the hospital ([below](#finding-the-goal)).

![The robot drives to a blue chair in the hospital and then finds a wheelchair](assets/hospital_navigation.webp)

| Goal | Start | Reached |
|---|---|---|
| "stool", bookstore | the default, or `START="0.4 -3 0"` | 16 of 16 in 0.5 to 4 min |
| "glass door", bookstore | `START="0 3 1.57"` | 0 of 5 |
| "wheelchair", hospital | the default | 11 of 13 in 1 to 2 min |
| "wheelchair", hospital | `START="0 10 0"`, the lobby | 5 of 6 in 1 to 2 min |
| "wheelchair", hospital | `START="-5 -14 -1.57"`, a far corridor | 0 of 2 in 7 min |
| "blue chair", hospital | `START="0 10 0"` | 3 of 3 in 0.5 to 3 min |
| "blue chair", then "wheelchair" | `START="0 10 0"` | 16 of 17 in 2 to 9 min |

The three failures with the wheelchair from the first two starts were before the robot went back to where it had
lost its goal. In the chain, it once stood 0.9 m from the wheelchair and did not take that for an arrival,
because it forgot the first clear sight when Nav2 stopped there. It now remembers it. It never reported an
arrival at the wrong place there. The detector limits what it can find: the glass door never scored
more than 0.19. In still images from all over the two buildings, a vending machine and a toilet never reached
the 0.15 that counts as seen, and a reception desk did only once.

Two closets off a corridor of the hospital (`x = ±6`, `y = 18`) have no floor; the ground is 10 cm lower. The
robot [stops before them](#where-the-floor-ends).

The hospital also contains 43 models by [Open Robotics](https://app.gazebosim.org/OpenRobotics) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Name them when you publish pictures of it.

## Finding the goal

OmniVLA-edge heads for what it sees and does not look for a goal behind it: sent from the refrigerator to
the door out of view, it wandered off. `vla_goal_search_node` therefore stands between whoever names the
goal and the runtime. As long as the arrival checks do not see the goal, it turns the robot on the spot;
after two checks that see it, it passes the instruction on. If the goal stays out of sight for 5 s on the
way, it searches again.

How sure the detector is depends on the object: in this house a door scores about 0.5, but a refrigerator 5 m
away only 0.1 to 0.2. A lower limit for everything would take many other things for a door. So the first full
turn asks for a score of 0.15 (`min_score`), and only if that finds nothing, 0.10 (`maybe_score`) is enough.

With `explore: true`, as in the demo, a full turn in vain is not the end. The node remembers what the laser
scanner has seen and where the robot has looked around, picks the place that shows the most new floor for the
time it takes, and `vla_detour_node` lets Nav2 drive there. Then the robot turns again, and so on. It needs no
map made beforehand, and OmniVLA-edge still drives to the goal once it is in view.

The more the robot sees, the more there is that resembles its goal. Away from where it began it therefore only
follows a sight with a score of 0.45 (`sure_score`). When nowhere else is left, it goes back to where the best
of the lower scores was and follows that. While Nav2 drives, `vla_arrival_node` asks for two such clear sights
(`search_status_topic`), so that the robot does not stop at whatever it passes.

OmniVLA-edge sometimes turns away from a goal that it was driving to, for example towards a row of chairs on
the way to a wheelchair. If a full turn does not bring it back into view, the robot first goes to where the
goal was, before it looks elsewhere, and there too only a clear sight counts.

It also has a closer look, from 1.7 m, where at least three sights that were too doubtful to follow agree on one
place. In the hospital it had seen the wheelchair five times from 7 m, with scores of 0.15 to 0.30, and then
searched elsewhere for 7 minutes. Often such a place is something else: counted over 148 recorded searches, 39 of
94, nearly all of them the sofa while it looked for the bed. That costs a detour of a few metres.

Drives in the house:

| Goal, not in view from the start | Reached | Time |
|---|---|---|
| "bed" | 43 of 48 | 1 to 4 min |
| "blue ball" | 22 of 22 | 1 to 3 min |
| "refrigerator", from the bedroom side | 3 of 3 | 9 to 12 min |

The refrigerator takes long because it never scores 0.45: the robot first looks everywhere else. With a
limit of 7 minutes it got there in only 1 of 8 drives. A goal that is in view from the start takes as
long as before. Before `vla_arrival_node` asked for two clear sights while
exploring, the robot sometimes stopped at a white sofa instead of the bed. It still can, as
it did in two of the last 13 drives, 7 and 8 m from the bed: to the detector, this sofa looks much like a bed.

`vla_task_sequencer_node` also names the later goals, and `vla_arrival_node` looks for them in the same images;
for three goals instead of one that takes 2% longer. `vla_goal_search_node` remembers from where it saw each of
them best. When such a goal comes and is not in view, the robot first goes back there, where a score of 0.15 is
enough again. In 11 of 12 drives it reached "bed", "blue ball" and "refrigerator" in 4.5 to 7 minutes.
Without this it was still looking for the refrigerator after 10 minutes.

- It needs `vla_detour_node` with Nav2, a laser scanner that sees all around, and odometry. Their time stamps
  must come from the same clock.
- Nav2 gets points at most 6 m away (`explore_step_m`), which must be inside its global costmap.
- It remembers 40 x 40 m around its start, and drifting odometry blurs that.
- A laser scanner does not see glass. When Nav2 drives on, nothing is in sight and the robot does not move,
  `vla_detour_node` stops that, and the search remembers a wall there, a longer one each time. That needs
  odometry that notices when the robot stands still; odometry from slipping wheels does not.
- It sees only as well as the detector: a white sofa can pass for a bed.

The node publishes turning actions only with `dry_run: false`; like everywhere, the default is `true`.

## Stopping at the goal

OmniVLA-edge does not say when it has arrived, so `vla_arrival_node` watches the same camera. An
open-vocabulary detector, [OWL-ViT](https://huggingface.co/google/owlvit-base-patch32) (Apache-2.0, about
0.6 s on two CPU cores), finds the object that the instruction names. Where the bottom of its box meets
the floor gives the distance. Two checks in a row within `near_m` (1.5 m) report `success` on the
`VLATaskStatus` topic. The instruction then ends, the runtime stops the robot, and the sequencer sends the
next goal.

It works with other navigation models too:

```bash
ros2 run vla_ros2 vla_arrival_node --ros-args \
  -p camera_height_m:=0.4 -p camera_horizontal_fov_rad:=1.9
```

- The camera must look straight ahead, and the object must stand on a flat floor.
- The robot must be slow enough for two checks inside `near_m`. Too close, the object fills the image and
  is no longer found.
- The robot must have seen the object further away: twice clearly, or doubtfully and then coming nearer
  without a jump. What is already near when the instruction comes is often the previous goal.
- After at least 5 such sights in a row, over at least 2 m, a score of 0.10 is enough from close by: a
  refrigerator scored 0.27 from 3.4 m, but only 0.14 from 0.9 m.
- With `odom_topic`, something near from the start counts after the robot has looked all around: when the best
  sight is near, scores at least 0.28 and 3.5 times as much as any sight further away, and is not where the
  robot arrived at another goal before. At 24 places in this house that served to check these numbers,
  it found 17 of 24 near goals and never took another object for one. The robot may then face away from the goal.
  Away from where it began, the near sights must also be clear ones (0.45).
- **The detector mixes up similar objects.** In this house a refrigerator close by also passes for a
  "wooden door".

Two simpler ways did not work in this house: the distance that OmniVLA-edge itself predicts stayed at 3–7 m
in front of the goal, and SmolVLM2-500M gave nearly the same answer near and far (AUROC 0.61 on 30 images).

## Stopping for obstacles

OmniVLA-edge often keeps clear of furniture, but nothing guarantees it. `vla_obstacle_stop_node` sits between
the controller bridge and the robot. It follows the path of the velocity command, curves included, through the
latest laser scan (`sensor_msgs/LaserScan`), and limits the speed so that the robot can stop `margin_m` before
anything. Turning on the spot stays possible. Without a fresh scan the robot does not move at all.

The simulated robot was driven blindly from 8 places, 32 times, at 0.3 and 0.5 m/s: without the node it hit
something 12 times, with it never.

It works with any source of `Twist` commands:

```bash
ros2 run vla_ros2 vla_obstacle_stop_node --ros-args \
  -p input_topic:=/cmd_vel_raw -p cmd_vel_topic:=/cmd_vel -p scan_topic:=/scan \
  -p robot_radius_m:=0.18 -p deceleration:=0.5 -p reaction_sec:=0.3
```

- **It is an aid, not a certified safety function.** Keep the emergency stop of the robot.
- A planar scanner sees only what crosses its plane: no table top above it, often no glass, and no step down
  without the [second scanner](#where-the-floor-ends).
- `robot_radius_m` is a circle around the whole robot, from its turning center. `deceleration` and
  `reaction_sec` are what your robot really reaches; measure them.
- Set `scanner_pose` if the scanner is not in the middle of the robot, and `min_range_m` if it sees parts of
  the robot. It does not drive in a direction that the scanner does not cover.
- It only stops. `vla_detour_node` drives around things.

### People and other moving things

With `odom_topic`, the node also finds what moves: three scan points or more, side by side, where an earlier
scan saw through. While the robot brakes, that may come nearer in any direction at `moving_speed` (1 m/s), so
the robot slows down and stops earlier for it. Once it has stood still for 0.7 s it counts as a still obstacle.

A cylinder of 0.4 m that does not give way came at the simulated robot 36 times: from the front, at an angle and
from the side, at 0.3 to 1.5 m/s, with the robot at 0.3 and 0.5 m/s.

| | without `odom_topic` | with it |
|---|---|---|
| Robot drove into it | 29 | 0 |
| It walked into the standing robot | 6 | 25 |
| No contact | 1 | 11 |

With such a cylinder walking up and down across its way through the house, the robot reached all three goals in
5 of 5 drives, and `vla_detour_node` never mistook it for something to drive around.

- **The robot does not step aside.** It stands still, and the other has to go around it. Something faster that
  comes from behind can still run into it on the way.
- It has to see the other in time. What steps out from behind a corner right in front of it is too near already,
  and it does not find what is thinner than three beams.
- The odometry and the scans need time stamps from the same clock.

### Where the floor ends

A horizontal scanner does not see a staircase that leads down. With `floor_scan_topic`, the node also takes the
scan of a second scanner that is tilted towards the floor ahead. Where three beams or more, side by side, reach
more than `max_drop_m` (5 cm) below the floor, or do not come back, the robot stops as it does before a wall.

```bash
  -p odom_topic:=/odom -p floor_scan_topic:=/floor_scan \
  -p floor_scanner_pose:="[0.09, 0.0, 0.4, 0.0, 0.46]"   # x, y, height, yaw, tilt: metres and radians
```

The simulated robot was driven blindly at 0.1 to 0.5 m/s, straight, at an angle and in curves. So often it fell,
or hung on the edge, as it mostly did in the hospital:

| Drop | without `floor_scan_topic` | with it |
|---|---|---|
| The end of a floor | 15 of 18 | 0 of 18 |
| The end of a floor, 10 cm deep | not driven | 0 of 18 |
| A hole of 0.5 x 0.6 m | not driven | 0 of 18 |
| The same, 10 cm deep | 9 of 18 | 0 of 18 |
| The closets of the hospital | 14 of 16 | 0 of 16 |

In the other drives it passed the drop or a wall stopped it. In 21 drives to goals in the three buildings, the
robot never took whole floor for a drop.

- The scanner sees the floor only along one line, here 0.9 m ahead of the robot's middle. The node remembers the
  drops that it saw, within 3 m, until it sees floor there. That is why it needs `odom_topic`.
- **It does not see what is beside and behind the robot**, nor what was nearer than that line when it started.
- The line must be further ahead than the robot needs to stop.
- It takes the top of a ramp that leads down for a step if the floor falls by more than `max_drop_m` up to the
  line.
- Floor that does not reflect the laser, such as a black or shiny one, counts as missing. Without a fresh scan the
  robot does not move.
- It only stops. Nav2 can [drive around the drop](#holes) if it gets what the node publishes.

## Driving around obstacles

OmniVLA-edge heads for its goal and does not plan a way around something. When `vla_obstacle_stop_node` has
stopped the robot and it is still in the same place 4 s later, `vla_detour_node` lets
[Nav2](https://docs.nav2.org) take over. The goal is then a position instead of a description: where
`vla_arrival_node` last saw the object, from its distance and direction and the odometry. The median error of
that was 0.1 to 0.4 m. The robot drives back a little to have room to turn, Nav2 drives around the obstacle,
and at the goal, or when Nav2 fails three times, the policy has the robot again. After each failure the robot
backs up further.

Nav2 needs no map here: it plans with what the laser scanner has seen so far. Its six processes together took
about a fifth of a CPU core.

![The robot stops in front of a box, drives around it to a refrigerator, and goes on to a blue chair and a wooden door](assets/house_navigation_box.webp)

With a box in six different places, one at a time, the robot reached its goals each time. In three of them the
policy passed the box by itself; in the other three it was stuck without the detour.

[`house_nav2.example.yaml`](../ros2/vla_ros2/config/house_nav2.example.yaml) configures Nav2 for this robot. For
yours:

- Remap Nav2's `cmd_vel` to `nav_cmd_topic`, and send the policy's velocity to `policy_cmd_topic`.
- Set `dry_run: false`. With the default, `true`, the node only reports on `/vla/detour` that the policy is stuck.
- Nav2's `robot_radius` must include the margin of `vla_obstacle_stop_node`. Otherwise it plans paths on which
  that node stops the robot.
- The camera images and the odometry need time stamps from the same clock.
- What the scanner does not see, Nav2 does not avoid either.

### Holes

With `floor_scan_topic`, `vla_obstacle_stop_node` also publishes the floor that it sees and the drops that it
remembers, as a point cloud on `/vla/floor_points` (`floor_points_topic`). The configuration for this robot puts
them into a layer of Nav2's costmaps, so that Nav2 plans around them. The layer has to be a separate one: the
horizontal scanner looks over a hole and would clear it. The drops are 5 cm below the floor, so the layer needs
a `min_obstacle_height` below 0.

The simulated robot had a goal behind a hole: 0.5 x 0.6 m, 1.5 x 2 m, or one that left a passage of 0.85 m
beside a wall. It started from three places.

| | Reached | Fell |
|---|---|---|
| Without the layer | 0 of 9 | 0 |
| With it, while exploring | 8 of 9 | 0 |
| With it, after the policy got stuck in front of the hole | 9 of 9 | 0 |
| With it, a hole from wall to wall | no way: 0 of 6 | 0 |

- The robot learns about a hole only from 0.9 m away, and only what its line has crossed. It may have to try a
  way to find out that it is none. The one drive that failed spent its 60 s on two dead ends.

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
[`record_navigation.py`](../scripts/record_navigation.py) renders them afterwards. `--behind` follows the robot
from behind, as in the hospital; the default looks down from above.
