# LIBERO simulator as the robot

`scripts/libero_ros2_bridge.py` puts a [LIBERO](https://libero-project.github.io/) scene on ROS 2
topics: two cameras, the robot state and the instruction go to `vla_runtime_node`, and its actions
move the simulated arm. The model is SmolVLA or Evo-1 through `vla_cpp`.

Install and start it as in the [README](../README.md#try-it-without-a-robot). Keep LeRobot at 0.5:
version 0.7 no longer includes the LIBERO environment that the scripts use.

The simulator advances one 50 ms step per action, so `control_hz` sets how slowly it runs: the
example uses 3 Hz, about 1/7 of real time, to match a 3.5 s inference on three CPU cores with AMX and a
`vla-server` built on that machine. The released one does not use AMX; it needs about 1.5 Hz. On a
4-core machine keep the server and the simulator on separate cores (`taskset`, `VLA_N_THREADS=3`).

## Encode the images on OpenVINO

Most of an inference goes into encoding the images. With `vision_gguf` the `vla_cpp` adapter does that
on [OpenVINO](https://github.com/openvinotoolkit/openvino) and sends `vla-server` the features:

| Three CPU cores with AMX, `vla-server` built there, through ROS 2 | vla.cpp alone | images on OpenVINO |
|---|---|---|
| SmolVLA, one inference | 3.6 s | **1.6 s** |
| Evo-1, one inference | 17 s | **7 s** |
| SmolVLA, `libero_object` | 10/20 | 11/20 |
| Evo-1, `libero_object` | 8/10 | 7/10 |

```bash
pip install -e ".[vla-cpp-openvino]"
# Set vision_gguf in the file to the GGUF that vla-server serves, then add it to the node's command:
#   SmolVLA  --params-file ros2/vla_ros2/config/libero_openvino.example.yaml
#   Evo-1    --params-file ros2/vla_ros2/config/libero_evo1_openvino.example.yaml
```

For the same input and noise, actions change by under 1% of their standard deviation; the successes are
one run per scene, too few to tell the columns apart. SmolVLA then ran at 5 Hz, 1/4 of real time. The gain is smaller
on a CPU without AMX or similar matrix instructions: 5.6 s instead of 7.2 s in one run
each, both at 1.5 Hz
(`-p control_hz:=1.5` after the parameter files). The encoder runs inside the node, so do not pin the
node to a single core. Notes: [SmolVLA](../notes/2026-12-30_smolvla_openvino.md),
[Evo-1](../notes/2026-12-30_evo1_openvino.md).

## Half of real time

Most of a simulator step goes into rendering the cameras. `--render-every 4` renders every fourth step
only (49 ms per step instead of 149 ms on one core), so with the images on OpenVINO SmolVLA also runs at
10 Hz: add `-p control_hz:=10.0` after the parameter files. It completed 9 of the same 20 scenes, against
11 at 5 Hz, too few to tell them apart. About 20 steps pass during an inference then, and the images are
up to 3 steps old. Real time, 20 Hz, would need an inference well below 1.25 s.

Rendering less often is for high rates only. The node stops acting on images older than
`stale_image_timeout_sec`, 1 s by default, so keep `--render-every` divided by `control_hz` well below that.

## Swap the model

![SmolVLA and Evo-1 put the same groceries into a basket, side by side](assets/libero_swap.webp)

<sub>Tasks that both models completed. Both sides show the same simulated time; waiting for inference
is not shown.</sub>

To swap SmolVLA for Evo-1, change three things; topics, state and safety limits stay the same. Write
`vla-server` with its path, as in the README; `-hf` downloads the model (1.6 GB) on the first
start and needs the virtual environment, for its `hf` command:

```bash
vla-server --bind tcp://127.0.0.1:5555 -hf vrfai/evo1-libero-gguf
ros2 run vla_ros2 vla_runtime_node --ros-args \
  --params-file ros2/vla_ros2/config/libero.example.yaml \
  --params-file ros2/vla_ros2/config/libero_evo1.example.yaml
MUJOCO_GL=egl python scripts/libero_ros2_bridge.py --suite libero_object --task 0 --binary-gripper
```

Evo-1 completed 8 of 10 `libero_object` tasks this way and SmolVLA 4 of 10 (one run each, too few to
rank them; [note](../notes/2026-12-30_evo1_over_ros2.md)). One Evo-1 inference takes about 17 s on three CPU cores, so the
example runs at 0.6 Hz, about 1/33 of real time. With `--binary-gripper` the simulator side reads
Evo-1's gripper value (1 open, 0 closed).
