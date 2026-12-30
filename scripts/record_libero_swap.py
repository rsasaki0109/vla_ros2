#!/usr/bin/env python3
"""Make the README clip of SmolVLA and Evo-1 doing the same LIBERO tasks side by side.

    MUJOCO_GL=egl python scripts/record_libero_swap.py --smolvla states_smolvla \\
        --evo1 states_evo1 --tasks 0 2 7 --output docs/assets/libero_swap.webp

The runs come from ``libero_ros2_bridge.py --suite libero_object --states <directory>``. Both sides
show the same moment of simulated time. Only tasks that both models completed are accepted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from record_libero_montage import ACCENT, FPS, MUTED, SIM_HZ, WHITE, WIDTH, Scene, Shot, Style

HEIGHT = 420
PANEL = (384, 256)
TOP = 92
BACKGROUND = (8, 11, 16)
# Measured on three CPU cores through ROS 2; see the notes on LIBERO over ROS 2.
MODELS = (("SmolVLA", "4 s per inference on a CPU"), ("Evo-1", "17 s per inference on a CPU"))


def render_task(
    task: int, directories: tuple[Path, Path], style: Style, seconds: float
) -> list[Image.Image]:
    shot = Shot("libero_object", task, "", (0.0, 0.0, 0.12), 160, -30, 0.95)
    count = round(seconds * FPS)
    lengths = []
    for directory in directories:
        scene = Scene(shot, directory, *PANEL)
        lengths.append(len(scene.states))
        instruction = scene.instruction
        scene.close()
    # The slower run ends at 85% of the clip; then the result stays in view.
    steps_per_frame = max(lengths) / (0.85 * count)

    columns = []
    for directory, length in zip(directories, lengths, strict=True):
        scene = Scene(shot, directory, *PANEL)
        # frame() reaches the last state at 0.88.
        progress = [min(1.0, i * steps_per_frame / length) * 0.88 for i in range(count)]
        columns.append([scene.frame(p, 0.0) for p in progress])
        scene.close()

    speed = steps_per_frame * FPS / SIM_HZ
    frames = []
    for images in zip(*columns, strict=True):
        canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        style.center(draw, 28, "Swap the model. Keep the robot.", 28, WHITE, "Bold")
        for x, image, (name, latency) in zip((11, 405), images, MODELS, strict=True):
            canvas.paste(image, (x, TOP))
            draw.text((x, 76), name, font=style.font(20), fill=ACCENT, anchor="ls")
            draw.text((x + PANEL[0], 76), latency, font=style.font(13, "Medium"), fill=MUTED,
                      anchor="rs")  # fmt: skip
        style.center(draw, 374, f"“{instruction}”", 18, WHITE, "Medium")
        note = f"simulated time ×{speed:.1f}, without the waiting for inference"
        style.center(draw, 402, note, 13, MUTED, "Medium")
        frames.append(canvas)
    print(shot.name, lengths, flush=True)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smolvla", type=Path, required=True)
    parser.add_argument("--evo1", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=4.0, help="per task")
    parser.add_argument("--fonts", type=Path, help="directory with the Inter .otf files")
    parser.add_argument("--quality", type=int, default=62)
    parser.add_argument("--output", type=Path, required=True, help=".webp")
    args = parser.parse_args()

    style = Style(args.fonts)
    frames: list[Image.Image] = []
    for task in args.tasks:
        frames += render_task(task, (args.smolvla, args.evo1), style, args.seconds)
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:], duration=round(1000 / FPS),
        loop=0, quality=args.quality, method=4,
    )  # fmt: skip
    print(f"{args.output}: {len(frames)} frames, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
