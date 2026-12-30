#!/usr/bin/env python3
"""Success rate in the LIBERO simulator: chunk execution modes and inference backends.

Every run of a task starts from the same initial state and uses the same noise for its n-th
inference, so modes and backends are compared on equal terms. Chunks go through the
``ActionChunkBuffer`` that ``vla_runtime_node`` uses. Inference latency is counted in control
steps, not measured, so the result does not depend on how fast this machine is.

    pip install "vla_ros2[smolvla]" "lerobot[libero]>=0.5.1,<0.6.0"
    MUJOCO_GL=egl python scripts/eval_libero.py --backend smolvla --pretrained <checkpoint> \\
        --modes sync async rtc --output libero.jsonl

Modes:
    sync   the simulator waits for each inference
    async  the old chunk keeps running for ``--delay`` steps, then the new one takes over
    rtc    the same, with Real-Time Chunking over ``--overlap`` steps
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np

from vla_ros2 import VLAObservation, load_model
from vla_ros2.runtime.chunking import ActionChunkBuffer

CONTROL_HZ = 20.0
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


class Backend:
    """A model whose starting noise is set from outside."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.noise = np.zeros((50, 32), dtype=np.float32)
        if args.backend == "smolvla":
            import torch

            if args.threads:
                torch.set_num_threads(args.threads)
            self.model: Any = load_model(
                "smolvla",
                pretrained=args.pretrained,
                device=args.device,
                return_action_chunk=True,
            )
            self.model.policy.model.sample_noise = lambda shape, device: torch.tensor(
                self.noise, device=device
            )[None]
        else:
            self.model = load_model(
                "vla_cpp",
                action_dim=7,
                state_dim=8,
                image_keys=["image", "image2"],
                address=args.address,
                timeout_sec=120.0,
            )
            build_request = self.model._build_request

            def with_noise(observation: VLAObservation) -> Any:
                request = build_request(observation)
                request.noise.extend(self.noise.reshape(-1).tolist())
                return request

            self.model._build_request = with_noise


class Task:
    def __init__(self, suite_name: str, task_id: int) -> None:
        from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv, _get_suite

        self.env = LiberoEnv(
            _get_suite(suite_name), task_id, suite_name, obs_type="pixels_agent_pos"
        )
        self.max_steps = TASK_SUITE_MAX_STEPS[suite_name]
        self.instruction = self.env.task_description

        self._render = True

    def _skip_when_unused(self, observable: Any) -> None:
        # Rendering takes most of the time and is only needed for an inference. Disabling the
        # observable instead would reset its sampling clock.
        camera = observable._sensor
        blank = np.zeros((256, 256, 3), dtype=np.uint8)

        @wraps(camera)  # robosuite stores attributes on the sensor function
        def sensor(cache: Any) -> Any:
            return camera(cache) if self._render else blank

        observable._sensor = sensor

    def reset(self, episode: int) -> None:
        self._render = True
        self.env.init_state_id = episode
        self.env.reset(seed=0)
        # The reset builds new observables.
        for name, observable in self.env._env.env._observables.items():
            if name.endswith("_image"):
                self._skip_when_unused(observable)
        self._raw = self.env._env.env._get_observations()

    def observe(self) -> VLAObservation:
        import torch
        from lerobot.processor.env_processor import LiberoProcessorStep

        raw = self._raw
        quat = torch.tensor(np.asarray(raw["robot0_eef_quat"]))[None].float()
        axis_angle = LiberoProcessorStep()._quat2axisangle(quat)[0].numpy()
        return VLAObservation(
            instruction=self.instruction,
            # Rotated by 180 degrees, as in the training data.
            images={
                "image": raw["agentview_image"][::-1, ::-1].copy(),
                "image2": raw["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
            },
            state={
                "state": np.concatenate(
                    [raw["robot0_eef_pos"], axis_angle, raw["robot0_gripper_qpos"]]
                ).astype(np.float32)
            },
        )

    def step(self, action: Any, *, render: bool) -> bool:
        """``render`` must be true for the step before ``observe``."""

        self._render = render
        self._raw, *_ = self.env._env.step(np.asarray(action, dtype=np.float64))
        return bool(self.env._env.check_success())


def run_episode(
    backend: Backend, task: Task, episode: int, mode: str, args: argparse.Namespace
) -> dict[str, Any]:
    task.reset(episode)
    noise = np.random.default_rng([args.seed, episode])
    buffer = ActionChunkBuffer()
    delay = 0 if mode == "sync" else args.delay
    pending: tuple[int, Any] | None = None
    inferences = 0
    last: Any = None
    switches: list[float] = []
    success = False
    step = 0
    for step in range(task.max_steps):
        if step % args.replan == 0:
            previous = None
            if mode == "rtc":
                previous = buffer.continuation(
                    avg_latency_ms=1000.0 * delay / CONTROL_HZ,
                    control_hz=CONTROL_HZ,
                    overlap_steps=args.overlap,
                )
            backend.noise = noise.standard_normal((50, 32)).astype(np.float32)
            observation = task.observe()
            if previous is None:
                chunk = backend.model.predict_observation(observation)
            else:
                chunk = backend.model.predict_continuation(observation, previous)
            inferences += 1
            pending = (step, chunk)
        switched = False
        # The first chunk is waited for in every mode.
        if pending is not None and step >= pending[0] + (delay if pending[0] else 0):
            buffer.push(pending[1], observed_tick=pending[0], current_tick=step)
            switched, pending = pending[0] > 0, None
        action = buffer.pop()
        assert action is not None, "the chunk ran out; lower --replan or --delay"
        data = np.asarray(action.data, dtype=np.float64)
        if switched:
            switches.append(float(np.abs(data[:6] - last[:6]).max()))
        last = data
        if task.step(data, render=(step + 1) % args.replan == 0):
            success = True
            break
    return {
        "success": success,
        "steps": step + 1,
        "inferences": inferences,
        "switch_step": round(float(np.mean(switches)), 4) if switches else None,
    }


def finished_jobs(
    path: Path, keys: tuple[str, ...], backend: str, pretrained: str | None, allow_unnamed: bool
) -> set[tuple[Any, ...]]:
    """The jobs that ``path`` already holds. Rows of another SmolVLA checkpoint are an error."""

    done = set()
    if not path.exists():
        return done
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        row = json.loads(line)
        if backend == row["backend"] == "smolvla":
            recorded = row.get("pretrained")
            if recorded is None and not allow_unnamed:
                raise ValueError(
                    f"{path}:{number} does not say which checkpoint it used. Choose another "
                    "--output, or pass --allow-unnamed-checkpoint if it was the same one."
                )
            if recorded is not None and recorded != pretrained:
                raise ValueError(
                    f"{path}:{number} used the checkpoint {recorded!r}, not {pretrained!r}. "
                    "Choose another --output."
                )
        done.add(tuple(row[key] for key in keys))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=("smolvla", "vla_cpp"), required=True)
    parser.add_argument("--pretrained", help="LIBERO SmolVLA checkpoint (smolvla only)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--address", default="tcp://127.0.0.1:5555", help="vla-server")
    parser.add_argument("--modes", nargs="+", choices=("sync", "async", "rtc"), default=["sync"])
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--episodes", nargs="+", type=int, default=[0], help="initial states")
    parser.add_argument("--replan", type=int, default=20, help="steps between inferences")
    parser.add_argument("--delay", type=int, default=10, help="inference latency in steps")
    parser.add_argument("--overlap", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="JSONL; continued if it exists")
    parser.add_argument(
        "--allow-unnamed-checkpoint",
        action="store_true",
        help="continue an --output whose smolvla rows do not name their checkpoint",
    )
    args = parser.parse_args()
    if args.backend == "smolvla" and not args.pretrained:
        parser.error("--pretrained is required for smolvla")
    if args.delay >= args.replan:
        parser.error("--delay must be smaller than --replan")

    settings = {"replan": args.replan, "delay": args.delay, "overlap": args.overlap}
    keys = ("backend", "mode", "suite", "task", "episode", "seed", *settings)
    try:
        done = finished_jobs(
            args.output, keys, args.backend, args.pretrained, args.allow_unnamed_checkpoint
        )
    except ValueError as exc:
        parser.error(str(exc))
    # vla-server does not say which model it serves, so vla_cpp rows cannot name theirs.
    checkpoint = {"pretrained": args.pretrained} if args.backend == "smolvla" else {}

    backend = Backend(args)
    results: dict[str, list[bool]] = defaultdict(list)
    for task_id in args.tasks:
        for suite in args.suites:
            jobs = [
                {
                    "backend": args.backend,
                    **checkpoint,
                    "mode": mode,
                    "suite": suite,
                    "task": task_id,
                    "episode": episode,
                    "seed": args.seed,
                    **settings,
                }
                for episode in args.episodes
                for mode in args.modes
            ]
            jobs = [job for job in jobs if tuple(job[key] for key in keys) not in done]
            if not jobs:
                continue
            task = Task(suite, task_id)
            for job in jobs:
                row = {**job, **run_episode(backend, task, job["episode"], job["mode"], args)}
                with args.output.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")
                results[job["mode"]].append(row["success"])
                print(json.dumps(row), flush=True)
            task.env.close()
    for mode, successes in results.items():
        print(f"{args.backend} {mode}: {sum(successes)}/{len(successes)}")


if __name__ == "__main__":
    main()
