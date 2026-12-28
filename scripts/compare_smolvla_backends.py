#!/usr/bin/env python3
"""Compare SmolVLA through PyTorch (``smolvla``) and vla.cpp (``vla_cpp``).

Both get the same recorded frames and the same starting noise, so their action chunks
should agree. Differences are in units of the dataset's action std, next to how much
PyTorch itself moves when only the noise changes.

Convert the checkpoint with vla.cpp's ``scripts/convert_smolvla_to_gguf.py`` and start
``vla-server --bind tcp://127.0.0.1:5555 --warmup 0 <file>.gguf``, then:

    pip install -e ".[smolvla,vla-cpp]"
    python scripts/compare_smolvla_backends.py --pretrained <checkpoint> \
        --image-keys observation.images.top observation.images.wrist
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from vla_ros2 import load_model
from vla_ros2.core.types import VLAObservation
from vla_ros2.eval_offline import iter_lerobot_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", required=True, help="the checkpoint the GGUF came from")
    parser.add_argument("--dataset", default="lerobot/svla_so100_stacking")
    parser.add_argument("--image-keys", nargs="+", required=True, help="in checkpoint order")
    parser.add_argument("--address", default="tcp://127.0.0.1:5555")
    parser.add_argument("--device", default="auto", help="for PyTorch")
    parser.add_argument("--episodes", type=int, nargs="+", default=[0])
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--max-frames", type=int, default=8, help="per episode")
    args = parser.parse_args()

    frames = list(
        iter_lerobot_frames(
            args.dataset,
            args.episodes,
            stride=args.stride,
            max_frames_per_episode=args.max_frames,
        )
    )
    states = [np.asarray(frame.state) for frame in frames]
    std = np.concatenate([frame.target for frame in frames]).std(axis=0) + 1e-6

    pytorch: Any = load_model(
        "smolvla", pretrained=args.pretrained, device=args.device, return_action_chunk=True
    )
    vla_cpp: Any = load_model(
        "vla_cpp",
        action_dim=std.size,
        state_dim=states[0].size,
        image_keys=args.image_keys,
        state_key="observation.state",
        address=args.address,
        timeout_sec=60.0,
    )

    import torch

    config = pytorch.policy.config
    shape = (2, config.chunk_size, config.max_action_dim)
    noises = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    noise = noises[0]
    pytorch.policy.model.sample_noise = lambda shape, device: torch.tensor(noise, device=device)[
        None
    ]
    build_request = vla_cpp._build_request

    def build_request_with_noise(observation: VLAObservation) -> Any:
        request = build_request(observation)
        request.noise.extend(noise.reshape(-1).tolist())
        return request

    vla_cpp._build_request = build_request_with_noise

    def predict(model: Any, observation: VLAObservation) -> tuple[Any, float]:
        start = time.perf_counter()
        chunk = model.predict_observation(observation)
        elapsed = time.perf_counter() - start
        return np.stack([action.data for action in chunk.actions]), elapsed

    rows: list[tuple[Any, Any, Any]] = []
    seconds: list[tuple[float, float]] = []
    for frame in frames:
        images = {
            # LeRobot gives CHW float tensors; vla_cpp takes HWC arrays.
            key: np.asarray(value).transpose(1, 2, 0)
            for key, value in frame.observation.images.items()
        }
        observation = VLAObservation(
            instruction=frame.observation.instruction, images=images, state=frame.observation.state
        )
        noise = noises[1]
        other_noise, _ = predict(pytorch, observation)
        noise = noises[0]
        reference, torch_seconds = predict(pytorch, observation)
        actual, cpp_seconds = predict(vla_cpp, observation)
        rows.append((reference, actual, other_noise))
        seconds.append((torch_seconds, cpp_seconds))

    reference, actual, other_noise = (np.stack(column) for column in zip(*rows, strict=True))
    print(f"frames={len(frames)} action std={std.round(3).tolist()}")
    for label, value in (
        ("vla.cpp vs PyTorch, same noise", actual),
        ("PyTorch, different noise", other_noise),
    ):
        diff = np.abs(value - reference) / std
        print(
            f"{label:32s} mean={diff.mean():.4f} p99={np.quantile(diff, 0.99):.4f} "
            f"max={diff.max():.4f}"
        )
    torch_median, cpp_median = np.median(np.asarray(seconds), axis=0)
    print(f"median seconds per chunk: PyTorch {torch_median:.2f}, vla.cpp {cpp_median:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
