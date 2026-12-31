#!/usr/bin/env python3
"""Make the navigation video of the README from saved runs of the house demo.

    ./scripts/run_navigation_demo.sh "refrigerator" --save runs/refrigerator.json   # and so on
    source /opt/ros/jazzy/setup.bash
    /usr/bin/python3.12 scripts/record_navigation.py runs/refrigerator.json runs/blue_chair.json \\
        --house models/small_house_world --output docs/assets/house_navigation.webp

Gazebo renders the recorded poses again, from behind the robot and from its own camera. The lines
show the first seven waypoints that the model predicted. Only runs that arrived are accepted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from make_house_world import CAMERA_HEIGHT
from PIL import Image, ImageDraw, ImageFont

GZ_PYTHON = "/opt/ros/jazzy/opt/gz_{}_vendor/lib/python"
WIDTH, HEIGHT = 800, 450
FPS = 12.5
SPEED = 2.0
CHASE_FOV = 1.3
# Behind and above the robot: metres back, metres up, pitch.
CHASE = (1.8, 1.4, 0.36)
MAP_CENTER, MAP_HEIGHT, MAP_FOV, MAP_SIZE = (5.9, -1.7), 9.0, 0.88, 560
COLORS = ((94, 214, 178), (255, 184, 77), (120, 170, 255))
WHITE, DARK = (255, 255, 255), (17, 22, 29)


def _camera(name: str, width: int, height: int, fov: float) -> str:
    return (
        f"<model name='{name}'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='l'>"
        f"<sensor name='c' type='camera'><topic>{name}</topic><update_rate>20</update_rate>"
        f"<always_on>1</always_on><camera><horizontal_fov>{fov}</horizontal_fov><image>"
        f"<width>{width}</width><height>{height}</height></image><clip><near>0.05</near>"
        "<far>40</far></clip></camera></sensor></link></model>"
    )


def replay_world(world: str) -> str:
    """The same house with a robot that does not drive but is moved to the recorded poses."""

    step = "<max_step_size>0.05</max_step_size>"
    world = re.sub(r"<max_step_size>.*?</max_step_size>", step, world)
    head, robot = world.split('<model name="robot">')
    robot = re.sub(r"<plugin.*?</plugin>", "", robot, flags=re.S)
    robot = re.sub(r"<sensor.*?</sensor>", "", robot, flags=re.S)
    robot = robot.replace("</world>", "").replace("</sdf>", "")
    cameras = _camera("chase", 2 * WIDTH, 2 * HEIGHT, CHASE_FOV) + _camera("front", 256, 256, 1.9)
    cameras += _camera("map", 2 * MAP_SIZE, 2 * MAP_SIZE, MAP_FOV)
    return f'{head}<model name="robot"><static>true</static>{robot}{cameras}</world></sdf>'


def quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


class Gazebo:
    def __init__(self, world: Path, models: Path) -> None:
        for name in ("transport", "msgs"):
            sys.path.insert(0, GZ_PYTHON.format(name))
        os.environ["GZ_PARTITION"] = f"vla_record_{os.getpid()}"
        os.environ["GZ_SIM_RESOURCE_PATH"] = str(models.resolve())
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.image_pb2 import Image as GzImage
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.world_control_pb2 import WorldControl
        from gz.transport13 import Node

        self.pose_type, self.boolean, self.control_type = Pose, Boolean, WorldControl
        self.process = subprocess.Popen(
            ["gz", "sim", "-s", "--headless-rendering", str(world)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.node = Node()
        self.images: dict[str, Any] = {}
        for name in ("chase", "front", "map"):
            self.node.subscribe(GzImage, f"/{name}", self._receiver(name))

    def _receiver(self, name: str) -> Any:
        def receive(message: Any) -> None:
            stamp = message.header.stamp
            self.images[name] = (stamp.sec + stamp.nsec * 1e-9, message)

        return receive

    def place(self, name: str, xyz: tuple[float, float, float], pitch: float, yaw: float) -> None:
        pose = self.pose_type(name=name)
        pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
        w, x, y, z = quaternion(0.0, pitch, yaw)
        pose.orientation.w, pose.orientation.x = float(w), float(x)
        pose.orientation.y, pose.orientation.z = float(y), float(z)
        self._request("/world/default/set_pose", pose, self.pose_type)

    def _request(self, service: str, message: Any, kind: Any) -> None:
        for _ in range(60):
            ok, _reply = self.node.request(service, message, kind, self.boolean, 1000)
            if ok:
                return
            time.sleep(0.5)
        raise RuntimeError(f"Gazebo does not answer on {service}")

    def render(self, *names: str) -> list[Image.Image]:
        """Step until every camera has an image of the present poses."""

        before = max((self.images[n][0] for n in names if n in self.images), default=0.0)
        self._request(
            "/world/default/control",
            self.control_type(pause=True, multi_step=3),
            self.control_type,
        )
        deadline = time.monotonic() + 60
        while any(n not in self.images or self.images[n][0] < before + 0.09 for n in names):
            if time.monotonic() > deadline:
                raise RuntimeError("Gazebo renders no images")
            time.sleep(0.005)
        messages = [self.images[n][1] for n in names]
        return [Image.frombytes("RGB", (m.width, m.height), m.data) for m in messages]

    def close(self) -> None:
        self.process.terminate()
        self.process.wait()


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def project(points: np.ndarray, eye: np.ndarray, pitch: float, yaw: float) -> np.ndarray:
    """Pixels in the double-size chase image of points on the floor; NaN behind the camera."""

    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    forward = np.array([cy * cp, sy * cp, -sp])
    left = np.array([-sy, cy, 0.0])
    up = np.cross(forward, left)
    relative = points - eye
    depth = relative @ forward
    depth = np.where(depth > 0.1, depth, np.nan)
    focal = WIDTH / np.tan(CHASE_FOV / 2)
    return np.stack(
        [WIDTH - focal * (relative @ left) / depth, HEIGHT - focal * (relative @ up) / depth], 1
    )


def draw_line(
    image: Image.Image, pixels: np.ndarray, color: tuple[int, int, int], width: int
) -> None:
    pixels = pixels[np.isfinite(pixels).all(1)]
    if len(pixels) < 2:
        return
    draw = ImageDraw.Draw(image)
    line = [tuple(map(float, p)) for p in pixels]
    draw.line(line, fill=color, width=width, joint="curve")
    r = width * 0.9
    for x, y in line[1:] if len(line) < 12 else ():
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def on_map(points: np.ndarray, size: int) -> np.ndarray:
    """The map camera looks straight down with the start at the bottom."""

    scale = size / (2 * MAP_HEIGHT * np.tan(MAP_FOV / 2))
    return np.stack(
        [
            size / 2 - (points[:, 1] - MAP_CENTER[1]) * scale,
            size / 2 - (points[:, 0] - MAP_CENTER[0]) * scale,
        ],
        1,
    )


def draw_map(
    base: Image.Image, runs: list[dict[str, Any]], size: int, until: float | None = None
) -> Image.Image:
    image = base.resize((2 * size, 2 * size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    width = max(4, size // 45)
    for index, run in enumerate(runs):
        path = run["path"]
        if until is not None and index == len(runs) - 1:
            path = path[path[:, 0] <= until]
        pixels = on_map(path[:, 1:3], 2 * size)
        draw_line(image, pixels, run["color"], width)
        x, y = pixels[-1]
        r = width * 1.7
        circle = (x - r, y - r, x + r, y + r)
        draw.ellipse(circle, fill=run["color"], outline=WHITE, width=width // 2)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def paste_card(frame: Image.Image, card: Image.Image, xy: tuple[int, int], label: str) -> None:
    x, y = xy
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((x - 4, y - 4, x + card.width + 3, y + card.height + 21), 6, fill=DARK)
    frame.paste(card, xy)
    draw.text((x + 2, y + card.height + 3), label, font=font(11, False), fill=(200, 206, 214))


def draw_check(card: Image.Image, run: dict[str, Any], now: float) -> None:
    """The latest box and distance of vla_arrival_node, on the camera image."""

    checks = [c for c in run["checks"] if c["time"] <= now]
    if not checks or checks[-1]["score"] < 0.1 or checks[-1]["distance_m"] is None:
        return
    draw = ImageDraw.Draw(card)
    left, top, right, bottom = (min(max(v, 0.0), 1.0) * (card.width - 1) for v in checks[-1]["box"])
    draw.rectangle((left, top, right, bottom), outline=run["color"], width=2)
    text = "arrived" if checks[-1]["phase"] == "arrived" else f"{checks[-1]['distance_m']:.1f} m"
    draw.rectangle(
        (0, card.height - 19, 8 + draw.textlength(text, font=font(13)), card.height), DARK
    )
    draw.text((4, card.height - 18), text, font=font(13), fill=run["color"])


def load(path: Path, color: tuple[int, int, int]) -> dict[str, Any]:
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not run["stopped"]:
        raise SystemExit(f"{path} did not stop at the goal; choose another run")
    run["path"], run["color"] = np.array(run["path"]), color
    # From the first action until the robot stands still.
    moving = np.abs(np.diff(run["path"][:, 1:], axis=0)).sum(1) > 1e-4
    last = int(np.flatnonzero(moving)[-1]) + 2
    begin = run["plans"][0][0]
    keep = run["path"][:last]
    run["path"] = keep[keep[:, 0] >= begin]
    return run


def frames(gazebo: Gazebo, runs: list[dict[str, Any]]) -> Any:
    gazebo.place("map", (*MAP_CENTER, MAP_HEIGHT), np.pi / 2, 0.0)
    gazebo.place("robot", (0.0, 0.0, -5.0), 0.0, 0.0)
    (base,) = gazebo.render("map")
    gazebo.place("map", (0.0, 0.0, -8.0), 0.0, 0.0)
    for number, run in enumerate(runs):
        path = run["path"]
        yaw_follow = path[0, 3]
        times = np.arange(path[0, 0], path[-1, 0], SPEED / FPS)
        for index, now in enumerate([times[0]] * 6 + list(times) + [times[-1]] * 6):
            x, y, yaw = (np.interp(now, path[:, 0], path[:, i]) for i in (1, 2, 3))
            yaw_follow += 0.12 * (yaw - yaw_follow)
            back, height, pitch = CHASE
            eye = np.array([x - back * np.cos(yaw_follow), y - back * np.sin(yaw_follow), height])
            gazebo.place("robot", (x, y, 0.0), 0.0, yaw)
            gazebo.place("chase", tuple(eye), pitch, yaw_follow)
            front = (x + 0.09 * np.cos(yaw), y + 0.09 * np.sin(yaw), CAMERA_HEIGHT)
            gazebo.place("front", front, 0.0, yaw)
            chase, camera = gazebo.render("chase", "front")

            plan_at, plan = max((p for p in run["plans"] if p[0] <= now), key=lambda p: p[0])
            if len(times) + 6 > index and plan:
                px, py, pyaw = (np.interp(plan_at, path[:, 0], path[:, i]) for i in (1, 2, 3))
                local = np.array(plan[:7])  # the last one is noisy
                c, s = np.cos(pyaw), np.sin(pyaw)
                floor = local @ np.array([[c, s], [-s, c]]) + (px, py)
                ahead = (floor - (x, y)) @ (np.cos(yaw), np.sin(yaw)) > 0.2
                points = np.column_stack([floor[ahead], np.full(ahead.sum(), 0.01)])
                draw_line(chase, project(points, eye, pitch, yaw_follow), run["color"], 9)
            frame = chase.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(frame)
            text = f"\u201c{run['instruction']}\u201d"
            length = draw.textlength(text, font=font(26))
            draw.rounded_rectangle((16, 16, 40 + length, 62), 8, fill=DARK)
            draw.text((28, 24), text, font=font(26), fill=run["color"])
            card = camera.resize((132, 132), Image.Resampling.LANCZOS)
            draw_check(card, run, now)
            paste_card(frame, card, (WIDTH - 148, 16), "what the model sees")
            overview = draw_map(base, runs[: number + 1], 180, now)
            paste_card(frame, overview, (WIDTH - 196, HEIGHT - 218), "same start every time")
            yield frame
    final = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    final.paste(draw_map(base, runs, HEIGHT - 32), (WIDTH - HEIGHT + 16, 16))
    draw = ImageDraw.Draw(final)
    draw.text((28, 60), "One start,", font=font(28), fill=WHITE)
    draw.text((28, 98), f"{len(runs)} instructions", font=font(28), fill=WHITE)
    for index, run in enumerate(runs):
        text = f"\u201c{run['instruction']}\u201d"
        draw.text((28, 168 + 38 * index), text, font=font(22), fill=run["color"])
    small = font(14, False)
    draw.text((28, HEIGHT - 86), "OmniVLA-edge on a CPU, in real time", font=small, fill=WHITE)
    draw.text((28, HEIGHT - 62), "through ROS 2 and Gazebo", font=small, fill=WHITE)
    for _ in range(int(3 * FPS)):
        yield final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--house", type=Path, default=Path("models/small_house_world"))
    parser.add_argument("--output", type=Path, default=Path("house_navigation.webp"))
    parser.add_argument("--quality", type=int, default=72)
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        parser.error(f"at most {len(COLORS)} runs")
    runs = [load(path, color) for path, color in zip(args.runs, COLORS, strict=False)]
    with tempfile.TemporaryDirectory() as directory:
        world = Path(directory) / "replay.sdf"
        world.write_text(replay_world((args.house / "house.sdf").read_text(encoding="utf-8")))
        gazebo = Gazebo(world, args.house / "models")
        try:
            images = list(frames(gazebo, runs))
        finally:
            gazebo.close()
    images[0].save(
        args.output,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / FPS),
        loop=0,
        quality=args.quality,
        method=4,
    )
    print(args.output, f"{len(images)} frames, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
