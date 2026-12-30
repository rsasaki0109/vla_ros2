# Async chunk execution

Chunked policies (SmolVLA predicts 50 steps per call, ~1 s on GPU) stall the arm
for the whole inference if each call waits for the previous chunk to finish.
`async_chunks:=true` publishes one buffered action per control tick and requests
the next chunk early (when the buffer is down to the measured inference latency
in ticks, or `chunk_refill_steps`); if `k` actions were executed since the
observation, the new chunk starts `k` steps in. The buffer is cleared on a new instruction
or stale inputs. Output is continuous only when a chunk spans at least **twice**
the inference latency in ticks (half goes stale in flight, half covers the next
inference): SmolVLA's 50-step chunk at ~1 s and 10 Hz (10 ticks) qualifies; the
node warns when it does not.

```bash
ros2 run vla_ros2 vla_runtime_node --ros-args -p async_chunks:=true \
  -p model_name:=dummy -p model_kwargs_json:='{"chunk_size": 10, "latency_sec": 0.5}'
```

`ros2-smoke` runs both modes side by side with a simulated 0.5 s inference
(`tests/test_async_chunks_launch.py`) and requires the async node to hold ≥ 70 %
of `control_hz` with no gap ≥ 0.35 s. First CI run, with 10-step chunks (below
the 2× rule): sync 1.43 Hz (max gap 0.70 s) vs async 6.84 Hz (max gap 0.30 s);
the test now uses 20-step chunks.

**Real-Time Chunking.** Each chunk is a fresh sample, so the action can jump where one
replaces another. With `rtc_overlap_steps:=5` (default `0` = off) the node requests the next
chunk 5 steps earlier and passes the unexecuted actions along; the new chunk is held to them
for the inference latency, and that pull fades out over the overlap. It needs
`async_chunks:=true` and works with `vla_cpp` (vla.cpp v1.0.0 or later) and `smolvla`. A chunk
must then span twice the latency **plus the overlap**.

Offline, on 7 recorded LIBERO moments with a 10-step delay, the median jump at the switch fell
from 1.4 to 0.4 action std; steps inside a chunk are 0.26. The cost is slower reaction to new
observations: error against the demonstration rose from 0.40 to 0.47. Not tried on a robot. Details:
[`notes/2026-12-28_real_time_chunking.md`](../notes/2026-12-28_real_time_chunking.md).

**Success rate in the LIBERO simulator** (one public SmolVLA checkpoint, 10-step emulated latency,
ROS 2 not in the loop):

| Successes | wait for inference | `async_chunks` | `async_chunks` + RTC |
|---|---|---|---|
| PyTorch, 80 scenes | 51 | 42 | 45 |
| PyTorch, first 40 of them | 30 | 22 | 27 |
| `vla_cpp`, the same 40 | 31 | 21 | 27 |

The two backends agree. Switching chunks without waiting tends to cost successes, and RTC makes the
motion smoother, but neither effect on success is established with this many scenes. Reproduce:
[`scripts/eval_libero.py`](../scripts/eval_libero.py). Details:
[`notes/2026-12-30_libero_success_rate.md`](../notes/2026-12-30_libero_success_rate.md).

Through the ROS 2 node, RTC did not raise success either: 10/20 without and 6/20 with it on the same
`libero_object` scenes (p = 0.29), so the LIBERO example config leaves it off. Details:
[`notes/2026-12-30_rtc_over_ros2.md`](../notes/2026-12-30_rtc_over_ros2.md).
