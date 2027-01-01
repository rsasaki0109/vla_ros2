#!/usr/bin/env python3
"""Make the navigation videos of the README and the docs from a saved run of the house demo.

    ./scripts/run_navigation_demo.sh "bed" "blue ball" --save run.json
    source /opt/ros/jazzy/setup.bash
    /usr/bin/python3.12 scripts/record_navigation.py run.json \\
        --house models/small_house_world --output docs/assets/house_navigation.webp

Gazebo renders the recorded poses again, from above and from the robot's own camera. The dots are
the first seven waypoints that the policy predicted. Looking for a goal passes faster than driving
to it. If the run had a box (``BOX``), the house must still have it; the demo script writes it into
the house. Only a run that reached every goal is accepted. The video of the hospital was made with
``--house models/hospital_world --behind``.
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
FPS = 10.0
SPEED, FAST = 2.0, 10.0  # FAST: while it looks for a goal
CHASE_FOV = 1.05
CHASE_NEAR = 2.2  # leaves out the lamps between the camera and the robot
# Above and behind the robot, always looking in the same direction: metres back, metres up, pitch.
CHASE = (2.8, 2.8, 0.7)
# With --behind: lower, and looking in the direction of the last TRAVEL_M that the robot drove. To
# look ahead instead would turn the camera too early, behind the object that the robot has reached.
BEHIND = (3.2, 1.7, 0.33)
BEHIND_NEAR = 2.6  # just short of the floor at the bottom of the image
TRAVEL_M, SMOOTH_SEC = 1.5, 0.6  # seconds of the video
MAP_FOV, MAP_SIZE, MAP_MARGIN = 0.88, 560, 2.3  # metres around the path
CAPTIONS = {
    "looking": "looking",
    "turning": "looking around",
    "driving": "driving",
    "exploring": "not here: looking elsewhere",
}
MapArea = tuple[float, float, float]  # its center, and the height of the camera
COLORS = ((94, 214, 178), (255, 184, 77), (120, 170, 255))
NAV2 = (255, 105, 135)
WHITE, DARK = (255, 255, 255), (17, 22, 29)


def _camera(name: str, width: int, height: int, fov: float, near: float = 0.05) -> str:
    return (
        f"<model name='{name}'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='l'>"
        f"<sensor name='c' type='camera'><topic>{name}</topic><update_rate>20</update_rate>"
        f"<always_on>1</always_on><camera><horizontal_fov>{fov}</horizontal_fov><image>"
        f"<width>{width}</width><height>{height}</height></image><clip><near>{near}</near>"
        "<far>40</far></clip></camera></sensor></link></model>"
    )


def replay_world(world: str, chase_near: float) -> str:
    """The same house with a robot that does not drive but is moved to the recorded poses."""

    step = "<max_step_size>0.05</max_step_size>"
    world = re.sub(r"<max_step_size>.*?</max_step_size>", step, world)
    head, robot = world.split('<model name="robot">')
    robot = re.sub(r"<plugin.*?</plugin>", "", robot, flags=re.S)
    robot = re.sub(r"<sensor.*?</sensor>", "", robot, flags=re.S)
    robot = robot.replace("</world>", "").replace("</sdf>", "")
    cameras = _camera("chase", 2 * WIDTH, 2 * HEIGHT, CHASE_FOV, chase_near) + _camera(
        "front", 256, 256, 1.9
    )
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


def map_area(path: np.ndarray) -> MapArea:
    low, high = path[:, 1:3].min(0), path[:, 1:3].max(0)
    x, y = (low + high) / 2
    half = (high - low).max() / 2 + MAP_MARGIN
    return float(x), float(y), float(half / np.tan(MAP_FOV / 2))


def on_map(points: np.ndarray, size: int, area: MapArea) -> np.ndarray:
    """The map camera looks straight down with the start at the bottom."""

    scale = size / (2 * area[2] * np.tan(MAP_FOV / 2))
    return np.stack(
        [
            size / 2 - (points[:, 1] - area[1]) * scale,
            size / 2 - (points[:, 0] - area[0]) * scale,
        ],
        1,
    )


def nav2_drives(leg: dict[str, Any], now: float) -> bool:
    state = latest(leg["detours"], now)
    return state is not None and state["state"] in ("detour", "exploring")


def next_place(leg: dict[str, Any], now: float) -> list[float] | None:
    """Where the robot wants to look around next."""

    state = latest(leg["states"], now)
    return state.get("explore") if state is not None else None


def searches(leg: dict[str, Any], now: float) -> bool:
    """Whether it does not see the goal yet, here or elsewhere."""

    state = latest(leg["states"], now)
    return state is None or state["state"] in ("exploring", "looking", "turning")


def draw_driver(frame: Image.Image, leg: dict[str, Any], now: float) -> None:
    """Who drives, and whether an obstacle stops the robot."""

    nav2 = nav2_drives(leg, now)
    obstacle = latest(leg["obstacles"], now)
    text, color = "OmniVLA-edge drives", leg["color"]
    if nav2:
        text, color = "Nav2 drives", NAV2
        if next_place(leg, now):
            text = "Nav2 goes to look"
    elif obstacle is not None and obstacle["state"] == "blocked":
        text, color = "stopped: obstacle", WHITE
    elif searches(leg, now):
        text = "turns to find it"  # vla_goal_search_node
    draw = ImageDraw.Draw(frame)
    top = HEIGHT - 58
    draw.rounded_rectangle((16, top, 318, top + 42), 8, fill=DARK)
    draw.ellipse((28, top + 14, 42, top + 28), fill=color)
    draw.text((54, top + 8), text, font=font(20), fill=color)


def draw_map(
    base: Image.Image, legs: list[dict[str, Any]], size: int, now: float, area: MapArea
) -> Image.Image:
    image = base.resize((2 * size, 2 * size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    width = max(4, size // 45)
    for leg in legs:
        path = leg["path"][leg["path"][:, 0] <= now]
        if len(path) == 0:
            break
        pixels = on_map(path[:, 1:3], 2 * size, area)
        draw_line(image, pixels, leg["color"], width)
        by_nav2 = np.array([nav2_drives(leg, time) for time in path[:, 0]])
        # One piece for each detour.
        for piece in np.split(np.arange(len(path)), np.flatnonzero(np.diff(by_nav2)) + 1):
            if by_nav2[piece[0]] and len(piece) > 1:
                draw_line(image, pixels[piece], NAV2, width)
        r = width * 1.7
        place = next_place(leg, now) if now < leg["end"] else None
        if place:  # a cross
            x, y = on_map(np.array([place]), 2 * size, area)[0]
            draw.line((x - r, y - r, x + r, y + r), fill=NAV2, width=width)
            draw.line((x - r, y + r, x + r, y - r), fill=NAV2, width=width)
        x, y = pixels[-1]
        circle = (x - r, y - r, x + r, y + r)
        draw.ellipse(circle, fill=leg["color"], outline=WHITE, width=width // 2)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def paste_card(frame: Image.Image, card: Image.Image, xy: tuple[int, int], label: str) -> None:
    x, y = xy
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((x - 4, y - 4, x + card.width + 3, y + card.height + 21), 6, fill=DARK)
    frame.paste(card, xy)
    draw.text((x + 2, y + card.height + 3), label, font=font(11, False), fill=(200, 206, 214))


def latest(items: list[dict[str, Any]], now: float) -> dict[str, Any] | None:
    return max((i for i in items if i["time"] <= now), key=lambda i: i["time"], default=None)


def draw_check(card: Image.Image, leg: dict[str, Any], now: float) -> None:
    """The latest box and distance of vla_arrival_node, on the camera image."""

    check = latest(leg["checks"], now)
    if check is None or not check["seen"]:
        return
    draw = ImageDraw.Draw(card)
    left, top, right, bottom = (min(max(v, 0.0), 1.0) * (card.width - 1) for v in check["box"])
    draw.rectangle((left, top, right, bottom), outline=leg["color"], width=2)
    text = f"{check['distance_m']:.1f} m"
    width = 8 + draw.textlength(text, font=font(13))
    draw.rectangle((0, card.height - 19, width, card.height), DARK)
    draw.text((4, card.height - 18), text, font=font(13), fill=leg["color"])


def load(path: Path) -> list[dict[str, Any]]:
    """One leg for each goal."""

    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if run["arrived"] < len(run["goals"]):
        raise SystemExit(f"{path} did not reach every goal; choose another run")
    if len(run["goals"]) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} goals")
    poses = np.array(run["path"])
    # Until the robot stands still.
    moving = np.abs(np.diff(poses[:, 1:], axis=0)).sum(1) > 1e-4
    poses = poses[: int(np.flatnonzero(moving)[-1]) + 2]
    tasks = list(dict.fromkeys(state["task_id"] for state in run["states"]))
    starts = [next(s["time"] for s in run["states"] if s["task_id"] == task) for task in tasks]
    # Loading the models takes a while; start with the first check.
    starts[0] = run["checks"][0]["time"]
    ends = [*starts[1:], poses[-1, 0] + 1e-6]
    legs = []
    for goal, color, start, end in zip(run["goals"], COLORS, starts, ends, strict=False):

        def within(time: float, start: float = start, end: float = end) -> bool:
            return start <= time < end

        legs.append(
            {
                "goal": goal,
                "color": color,
                "end": end,
                "path": poses[(poses[:, 0] >= start) & (poses[:, 0] <= end)],
                "plans": [{"time": t, "waypoints": w} for t, w in run["plans"] if within(t)],
                "checks": [c for c in run["checks"] if within(c["time"]) and c["goal"] == goal],
                "detours": [d for d in run["detour_states"] if within(d["time"])],
                "obstacles": [o for o in run["obstacle_states"] if within(o["time"])],
                "states": [s for s in run["states"] if within(s["time"]) and s["goal"] == goal],
            }
        )
    return legs


def draw_plan(
    image: Image.Image,
    leg: dict[str, Any],
    now: float,
    eye: np.ndarray,
    view: tuple[float, float],
    robot: np.ndarray,
) -> None:
    plan = latest(leg["plans"], now)
    if plan is None or now - plan["time"] > 1.0:
        return
    path = leg["path"]
    x, y, yaw = (np.interp(plan["time"], path[:, 0], path[:, i]) for i in (1, 2, 3))
    c, s = np.cos(yaw), np.sin(yaw)
    # The last waypoint is noisy.
    floor = np.array(plan["waypoints"][:7]) @ np.array([[c, s], [-s, c]]) + (x, y)
    ahead = (floor - robot[:2]) @ (np.cos(robot[2]), np.sin(robot[2])) > 0.2
    points = np.column_stack([floor[ahead], np.full(ahead.sum(), 0.01)])
    draw_line(image, project(points, eye, *view), leg["color"], 9)


def draw_goals(frame: Image.Image, legs: list[dict[str, Any]], number: int, now: float) -> None:
    """The list of goals, and what the robot is doing about the present one."""

    draw = ImageDraw.Draw(frame)
    state = latest(legs[number]["states"], now)
    done = state is not None and state["state"] == "arrived"
    draw.rounded_rectangle((16, 16, 262, 28 + 34 * len(legs) + 24), 8, fill=DARK)
    for index, leg in enumerate(legs):
        y = 26 + 34 * index + (24 if index > number else 0)
        color = leg["color"] if index <= number else (110, 118, 130)
        draw.text((28, y), f"{index + 1}. {leg['goal']}", font=font(20), fill=color)
        if index < number or (index == number and done):
            draw.line([(236, y + 13), (242, y + 19), (252, y + 6)], fill=color, width=4)
    if nav2_drives(legs[number], now):
        state = {"state": "driving"}  # the search for the goal does not steer then
        if next_place(legs[number], now):
            state = {"state": "exploring"}
    text = "arrived" if done else CAPTIONS[state["state"]] if state else CAPTIONS["looking"]
    draw.text((52, 26 + 34 * number + 28), text, font=font(14, False), fill=WHITE)


def travel_directions(path: np.ndarray, times: list[float]) -> np.ndarray:
    """For each frame the smoothed direction in which the robot came; turning is left out."""

    points = path[:, 1:3]
    driven = np.append(0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T)))
    # At first there is no such point; take the first direction.
    at = np.maximum(np.interp(times, path[:, 0], driven), TRAVEL_M)
    before, here = (
        np.stack([np.interp(d, driven, points[:, i]) for i in (0, 1)], 1)
        for d in (at - TRAVEL_M, at)
    )
    yaw = np.unwrap(np.arctan2(*(here - before).T[::-1]))
    reach = int(3 * SMOOTH_SEC * FPS)
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / (SMOOTH_SEC * FPS)) ** 2)
    smooth = np.convolve(np.pad(yaw, reach, mode="edge"), weights / weights.sum(), mode="valid")
    return np.asarray(smooth)


def frames(gazebo: Gazebo, legs: list[dict[str, Any]], limit: int | None, behind: bool) -> Any:
    path = np.concatenate([leg["path"] for leg in legs])
    area = map_area(path)
    gazebo.place("map", area, np.pi / 2, 0.0)
    gazebo.place("robot", (0.0, 0.0, -5.0), 0.0, 0.0)
    (base,) = gazebo.render("map")
    gazebo.place("map", (0.0, 0.0, -8.0), 0.0, 0.0)
    times, speeds = [float(path[0, 0])], [SPEED]
    while times[-1] < path[-1, 0]:
        leg = next((leg for leg in legs if times[-1] < leg["end"]), legs[-1])
        speeds.append(FAST if searches(leg, times[-1]) else SPEED)
        times.append(times[-1] + speeds[-1] / FPS)
    times, speeds = times[:-1], speeds[:-1]
    back, height, pitch = BEHIND if behind else CHASE
    views = travel_directions(path, times) if behind else np.zeros(len(times))
    if limit:
        step = max(1, len(times) // limit)
        times, speeds, views = times[::step], speeds[::step], views[::step]
    for now, speed, view in zip(times, speeds, views, strict=True):
        number = next(i for i, leg in enumerate(legs) if now < leg["end"])
        leg = legs[number]
        x, y, yaw = (np.interp(now, path[:, 0], path[:, i]) for i in (1, 2, 3))
        eye = np.array([x - back * np.cos(view), y - back * np.sin(view), height])
        gazebo.place("robot", (x, y, 0.0), 0.0, yaw)
        gazebo.place("chase", tuple(eye), pitch, view)
        front = (x + 0.09 * np.cos(yaw), y + 0.09 * np.sin(yaw), CAMERA_HEIGHT)
        gazebo.place("front", front, 0.0, yaw)
        chase, camera = gazebo.render("chase", "front")
        if not nav2_drives(leg, now):
            draw_plan(chase, leg, now, eye, (pitch, view), np.array([x, y, yaw]))
        frame = chase.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        draw_goals(frame, legs, number, now)
        draw_driver(frame, leg, now)
        card = camera.resize((180, 180), Image.Resampling.LANCZOS)
        draw_check(card, leg, now)
        paste_card(frame, card, (WIDTH - 196, 16), "what the models see")
        overview = draw_map(base, legs, 180, now, area)
        paste_card(frame, overview, (WIDTH - 196, HEIGHT - 212), "path (the robot has no map)")
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((330, HEIGHT - 58, 388, HEIGHT - 16), 8, fill=DARK)
        color = NAV2 if speed == FAST else WHITE
        draw.text((359, HEIGHT - 37), f"{speed:.0f}x", font=font(20), fill=color, anchor="mm")
        yield frame
    final = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    final.paste(draw_map(base, legs, HEIGHT - 32, path[-1, 0], area), (WIDTH - HEIGHT + 16, 16))
    draw = ImageDraw.Draw(final)
    draw.text((28, 60), "One drive,", font=font(28), fill=WHITE)
    draw.text((28, 98), f"{len(legs)} goals", font=font(28), fill=WHITE)
    for index, leg in enumerate(legs):
        text = f"{index + 1}. {leg['goal']}"
        draw.text((28, 168 + 38 * index), text, font=font(22), fill=leg["color"])
    states = {detour["state"] for leg in legs for detour in leg["detours"]}
    for index, (state, text) in enumerate(
        (("detour", "Nav2, around an obstacle"), ("exploring", "Nav2, to look elsewhere"))
    ):
        if state in states:
            draw.text((28, 168 + 38 * (len(legs) + index)), text, font=font(20), fill=NAV2)
    small = font(14, False)
    draw.text((28, HEIGHT - 86), "OmniVLA-edge and OWL-ViT on a CPU,", font=small, fill=WHITE)
    draw.text((28, HEIGHT - 62), "in real time through ROS 2 and Gazebo", font=small, fill=WHITE)
    for _ in range(int(3 * FPS)):
        yield final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--house", type=Path, default=Path("models/small_house_world"))
    parser.add_argument("--output", type=Path, default=Path("house_navigation.webp"))
    parser.add_argument("--quality", type=int, default=45)
    parser.add_argument("--behind", action="store_true", help="follow from behind, not above")
    parser.add_argument("--frames", type=int, help="only about this many, for a quick look")
    args = parser.parse_args()
    legs = load(args.run)
    with tempfile.TemporaryDirectory() as directory:
        world = Path(directory) / "replay.sdf"
        near = BEHIND_NEAR if args.behind else CHASE_NEAR
        text = (args.house / "house.sdf").read_text(encoding="utf-8")
        world.write_text(replay_world(text, near), encoding="utf-8")
        gazebo = Gazebo(world, args.house / "models")
        try:
            images = list(frames(gazebo, legs, args.frames, args.behind))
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
