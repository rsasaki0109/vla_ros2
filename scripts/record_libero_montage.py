#!/usr/bin/env python3
"""Make the montage at the top of the README: SmolVLA doing LIBERO tasks in simulation.

    pip install "vla_ros2[smolvla]" "lerobot[libero]"
    MUJOCO_GL=egl python scripts/record_libero_montage.py --pretrained <LIBERO checkpoint> \\
        --states states --output docs/assets/libero_montage.webp

The policy runs closed loop as in ``eval_libero.py --modes rtc``. Simulator states are stored
under ``--states`` (existing files are reused) and rendered afterwards from other cameras than
the ones the policy sees. Only successful runs are shown.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 800, 450
FPS = 12.5
SIM_HZ = 20.0
WHITE = (255, 255, 255)
ACCENT = (94, 214, 178)
MUTED = (196, 202, 210)


@dataclass(frozen=True)
class Shot:
    suite: str
    task: int
    title: str
    lookat: tuple[float, float, float]
    azimuth: float
    elevation: float
    distance: float
    seconds: float = 2.4
    start: float = 0.0  # fraction of the episode to skip

    @property
    def name(self) -> str:
        return f"{self.suite}_{self.task}"


SHOTS = (
    Shot("libero_goal", 0, "Open drawers", (0.0, -0.08, 0.92), 155, -40, 1.05),
    Shot("libero_10", 2, "Use the stove", (-0.05, 0.05, 0.95), 165, -28, 1.0, 3.0),
    Shot("libero_10", 5, "Shelve books", (-0.05, 0.0, 1.05), 145, -22, 1.1),
    Shot("libero_goal", 2, "Handle bottles", (-0.05, -0.05, 1.1), 200, -15, 1.15),
    Shot("libero_goal", 3, "Put things away", (0.0, -0.08, 0.95), 155, -40, 1.05, 3.0),
    Shot("libero_object", 9, "Pack groceries", (0.0, 0.0, 0.15), 150, -25, 1.1),
)
GRID = (
    Shot("libero_goal", 6, "", (-0.05, 0.0, 1.05), 165, -32, 0.85),
    Shot("libero_object", 4, "", (0.0, 0.0, 0.15), 165, -32, 0.85),
    Shot("libero_spatial", 4, "", (-0.05, 0.0, 1.05), 165, -32, 0.85),
    Shot("libero_goal", 1, "", (-0.05, 0.0, 1.05), 165, -32, 0.85),
    Shot("libero_10", 1, "", (0.0, 0.0, 0.6), 165, -32, 0.85),
    Shot("libero_goal", 7, "", (-0.05, 0.0, 1.05), 165, -32, 0.85),
)


def record(shots: list[Shot], directory: Path, pretrained: str, threads: int) -> None:
    from eval_libero import Backend, Task, run_episode

    class RecordedTask(Task):
        def _state(self) -> Any:
            return self.env._env.env.sim.get_state().flatten().copy()

        def reset(self, episode: int) -> None:
            super().reset(episode)
            self.states = [self._state()]

        def step(self, action: Any, *, render: bool) -> bool:
            success = super().step(action, render=render)
            self.states.append(self._state())
            return success

    args = argparse.Namespace(
        backend="smolvla", pretrained=pretrained, device="cpu", threads=threads,
        seed=0, replan=20, delay=10, overlap=5,
    )  # fmt: skip
    backend = Backend(args)
    directory.mkdir(parents=True, exist_ok=True)
    for shot in shots:
        task = RecordedTask(shot.suite, shot.task)
        result = run_episode(backend, task, 0, "rtc", args)
        print(shot.name, result, flush=True)
        np.savez_compressed(
            directory / f"{shot.name}.npz",
            states=np.array(task.states),
            xml=task.env._env.env.sim.model.get_xml(),
            instruction=task.instruction,
            success=result["success"],
        )
        task.env.close()


class Scene:
    """Replays a recorded run in front of a free camera."""

    def __init__(self, shot: Shot, directory: Path, width: int, height: int) -> None:
        import mujoco

        self.mujoco = mujoco
        self.shot = shot
        data = np.load(directory / f"{shot.name}.npz")
        if not data["success"]:
            raise SystemExit(f"{shot.name} did not succeed; choose another task")
        self.states = data["states"]
        self.instruction = str(data["instruction"])
        self.model = mujoco.MjModel.from_xml_string(str(data["xml"]))
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = 2 * width, 2 * height
        self.model.vis.quality.shadowsize = 4096
        self.data = mujoco.MjData(self.model)
        self.size = (width, height)
        self.renderer = mujoco.Renderer(self.model, 2 * height, 2 * width)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [0, 1, 0, 0, 0, 0]
        # The only marker LIBERO shows is the glow of a stove that is on.
        self.options.sitegroup[:] = 1
        self.model.site_rgba[:, 3] = 0.0
        sites = [self.model.site(i) for i in range(self.model.nsite)]
        self.burners = [site for site in sites if site.name.endswith("burner")]

    def speed(self, seconds: float) -> float:
        return len(self.states) * (1 - self.shot.start) / SIM_HZ / seconds

    def frame(self, progress: float, turn: float = 14.0) -> Image.Image:
        shot = self.shot
        # Reach the end early, so that the result can be seen.
        done = min(1.0, shot.start + (1 - shot.start) * progress / 0.88)
        state = self.states[round(done * (len(self.states) - 1))]
        self.data.qpos[:] = state[1 : 1 + self.model.nq]
        self.mujoco.mj_forward(self.model, self.data)
        for burner in self.burners:
            knob = self.data.joint(burner.name.removesuffix("burner") + "button").qpos[0]
            burner.rgba[3] = 0.6 if knob >= 0.5 else 0.0
        camera = self.mujoco.MjvCamera()
        camera.lookat[:] = shot.lookat
        camera.azimuth = shot.azimuth + turn * (progress - 0.5)
        camera.elevation = shot.elevation
        camera.distance = shot.distance * (1.06 - 0.12 * progress)
        self.renderer.update_scene(self.data, camera, self.options)
        image = Image.fromarray(self.renderer.render())
        return image.resize(self.size, Image.Resampling.LANCZOS)

    def close(self) -> None:
        self.renderer.close()


class Style:
    def __init__(self, fonts: Path | None) -> None:
        self.fonts = fonts
        ramp = np.linspace(0, 1, HEIGHT)[:, None]
        shade = np.clip((ramp - 0.55) / 0.45, 0, 1) ** 1.2 * 225
        self.shade = Image.fromarray(np.repeat(shade, WIDTH, axis=1).astype(np.uint8))

    def font(self, size: int, weight: str = "Bold") -> Any:
        if self.fonts:
            return ImageFont.truetype(str(self.fonts / f"Inter-{weight}.otf"), size)
        return ImageFont.load_default(size)

    def lower_third(self, image: Image.Image) -> Image.Image:
        return Image.composite(Image.new("RGB", image.size, (8, 11, 16)), image, self.shade)

    def center(
        self, draw: ImageDraw.ImageDraw, y: int, text: str, size: int, color: Any, weight: str
    ) -> None:
        draw.text((WIDTH / 2, y), text, font=self.font(size, weight), fill=color, anchor="mm")


def title_card(style: Style, image: Image.Image) -> Image.Image:
    image = Image.blend(image, Image.new("RGB", image.size, (8, 11, 16)), 0.58)
    draw = ImageDraw.Draw(image)
    style.center(draw, 190, "Tell your robot what to do.", 50, WHITE, "Bold")
    style.center(draw, 250, "vla_ros2", 30, ACCENT, "SemiBold")
    style.center(draw, 288, "vision-language-action models on ROS 2", 20, MUTED, "Medium")
    return image


def shot_card(style: Style, image: Image.Image, scene: Scene, progress: float) -> Image.Image:
    image = style.lower_third(image)
    draw = ImageDraw.Draw(image)
    draw.text((36, 372), scene.shot.title, font=style.font(42), fill=WHITE, anchor="ls")
    typed = scene.instruction[: round(len(scene.instruction) * min(1.0, progress / 0.25))]
    draw.text((36, 408), f"“{typed}”", font=style.font(20, "Medium"), fill=ACCENT, anchor="ls")
    label = f"simulation · {scene.speed(scene.shot.seconds * 0.88):.1f}× speed"
    draw.text((WIDTH - 20, 24), label, font=style.font(14, "Medium"), fill=WHITE, anchor="rm",
              stroke_width=2, stroke_fill=(40, 44, 50))  # fmt: skip
    return image


def grid_card(style: Style, images: list[Image.Image], instructions: list[str]) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (8, 11, 16))
    draw = ImageDraw.Draw(canvas)
    style.center(draw, 32, "One policy. Just change the sentence.", 28, WHITE, "Bold")
    for index, (image, instruction) in enumerate(zip(images, instructions, strict=True)):
        x, y = 10 + 263 * (index % 3), 62 + 194 * (index // 3)
        canvas.paste(image, (x, y))
        words, lines = instruction.split(), [""]
        for word in words:
            if draw.textlength(f"{lines[-1]} {word}", font=style.font(11, "Medium")) > 246:
                lines.append("")
            lines[-1] = f"{lines[-1]} {word}".strip()
        for row, line in enumerate(lines):
            draw.text((x + 2, y + 153 + 13 * row), line, font=style.font(11, "Medium"), fill=ACCENT)
    return canvas


def end_card(style: Style, image: Image.Image) -> Image.Image:
    image = Image.blend(image, Image.new("RGB", image.size, (8, 11, 16)), 0.72)
    draw = ImageDraw.Draw(image)
    style.center(draw, 165, "Swap the model. Keep the robot.", 44, WHITE, "Bold")
    style.center(draw, 222, "camera + instruction + state  →  /vla/action_chunk", 20, ACCENT,
                 "Medium")  # fmt: skip
    style.center(draw, 290, "github.com/rsasaki0109/vla_ros2", 20, MUTED, "Medium")
    return image


def fade(previous: list[Image.Image], following: list[Image.Image], length: int = 2) -> None:
    for i in range(length):
        following[i] = Image.blend(previous[-1], following[i], (i + 1) / (length + 1))


def render(directory: Path, style: Style) -> list[Image.Image]:
    parts: list[list[Image.Image]] = []

    def play(shot: Shot, seconds: float, draw: Any, turn: float = 14.0) -> None:
        scene = Scene(shot, directory, WIDTH, HEIGHT)
        count = round(seconds * FPS)
        steps = [i / (count - 1) for i in range(count)]
        parts.append([draw(scene.frame(p, turn), scene, p) for p in steps])
        scene.close()
        print(shot.name, flush=True)

    play(SHOTS[3], 2.0, lambda image, scene, p: title_card(style, image), 30.0)
    for shot in SHOTS:
        play(shot, shot.seconds, lambda image, scene, p: shot_card(style, image, scene, p))

    # One scene at a time: each holds a renderer with its textures.
    count = round(3.6 * FPS)
    columns: list[list[Image.Image]] = []
    instructions: list[str] = []
    for shot in GRID:
        scene = Scene(shot, directory, 254, 150)
        columns.append([scene.frame(i / (count - 1), 0.0) for i in range(count)])
        instructions.append(scene.instruction)
        scene.close()
    parts.append(
        [grid_card(style, list(images), instructions) for images in zip(*columns, strict=True)]
    )
    play(SHOTS[1], 2.4, lambda image, scene, p: end_card(style, image), 30.0)

    for previous, following in zip(parts, parts[1:], strict=False):
        fade(previous, following)
    return [frame for part in parts for frame in part]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pretrained", help="LIBERO SmolVLA checkpoint, to record missing runs")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, help="directory with the Inter .otf files")
    parser.add_argument("--quality", type=int, default=62)
    parser.add_argument("--output", type=Path, required=True, help=".webp")
    parser.add_argument("--mp4", type=Path, help="also write a video (needs ffmpeg)")
    args = parser.parse_args()

    missing = [s for s in (*SHOTS, *GRID) if not (args.states / f"{s.name}.npz").exists()]
    if missing:
        if not args.pretrained:
            parser.error(f"--pretrained is needed to record {[s.name for s in missing]}")
        record(missing, args.states, args.pretrained, args.threads)

    frames = render(args.states, Style(args.fonts))
    frames[0].save(
        args.output, save_all=True, append_images=frames[1:], duration=round(1000 / FPS),
        loop=0, quality=args.quality, method=4,
    )  # fmt: skip
    print(f"{args.output}: {len(frames)} frames, {args.output.stat().st_size / 1e6:.1f} MB")
    if args.mp4:
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                   "-crf", "18", "-pix_fmt", "yuv420p", str(args.mp4)]  # fmt: skip
        subprocess.run(command, input=b"".join(f.tobytes() for f in frames), check=True)


if __name__ == "__main__":
    main()
