#!/usr/bin/env python3
"""Run one LIBERO episode as a simulated robot on ROS 2 topics.

The cameras, the robot state and the instruction go to ``vla_runtime_node``; every action it
publishes advances the simulator by one 50 ms step. The node's ``control_hz`` therefore sets how
fast the simulation runs. If actions stop, the arm holds still while the simulation goes on.

Needs one Python environment with ROS 2, this package and ``"lerobot[libero]>=0.5.1,<0.6.0"``.
Start a ``vla-server`` with a LIBERO GGUF (SmolVLA or Evo-1) and the node with
``ros2/vla_ros2/config/libero.example.yaml``, then:

    MUJOCO_GL=egl python scripts/libero_ros2_bridge.py --suite libero_goal --task 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import rclpy
from eval_libero import SUITES, Task
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from vla_ros2_msgs.msg import VLAAction, VLAStatus
from vla_ros2_ros.qos import action_qos, image_qos, instruction_qos, status_qos

PREFIX = "/libero"
STATE_NAMES = ["x", "y", "z", "rx", "ry", "rz", "finger_1", "finger_2"]


class LiberoBridge(Node):
    def __init__(
        self, task: Task, episode: int, *, binary_gripper: bool = False, render_every: int = 1
    ) -> None:
        super().__init__("libero_bridge")
        self.task = task
        self.binary_gripper = binary_gripper
        self.render_every = render_every
        self.camera_pubs = {
            "image": self.create_publisher(Image, f"{PREFIX}/agentview/image_raw", image_qos()),
            "image2": self.create_publisher(Image, f"{PREFIX}/wrist/image_raw", image_qos()),
        }
        self.state_pub = self.create_publisher(JointState, f"{PREFIX}/state", action_qos(1))
        self.instruction_pub = self.create_publisher(
            String, f"{PREFIX}/instruction", instruction_qos(1)
        )
        self.create_subscription(VLAAction, f"{PREFIX}/action", self._action_cb, action_qos(10))
        self.create_subscription(VLAStatus, f"{PREFIX}/status", self._status_cb, status_qos(10))

        self.status: VLAStatus | None = None
        self.steps = 0
        self.held_steps = 0
        self.max_step_sec = 0.0  # simulation and rendering; must stay below one control period
        self.success = False
        self.first_action_at: float | None = None
        self._last_action_at = 0.0
        self._gripper = -1.0
        task.reset(episode)
        self.states = [self._sim_state()]

    def _sim_state(self) -> Any:
        return self.task.env._env.env.sim.get_state().flatten().copy()

    @property
    def done(self) -> bool:
        return self.success or self.steps >= self.task.max_steps

    def _status_cb(self, msg: VLAStatus) -> None:
        self.status = msg

    def _action_cb(self, msg: VLAAction) -> None:
        self._last_action_at = monotonic()
        if self.first_action_at is None:
            self.first_action_at = self._last_action_at
        action = np.array(msg.data)
        if self.binary_gripper:
            action[6] = -1.0 if action[6] > 0.5 else 1.0
        self._gripper = action[6]
        self._step(action)
        # Rendering can outlast the wait for the next action, which may already be queued.
        self._last_action_at = monotonic()

    def _step(self, action: Any) -> None:
        if self.done:
            return
        start = monotonic()
        render = (self.steps + 1) % self.render_every == 0
        self.success = self.task.step(action, render=render)
        self.steps += 1
        self.states.append(self._sim_state())
        if render:
            self.publish_observation()
        self.max_step_sec = max(self.max_step_sec, monotonic() - start)

    def publish_observation(self) -> None:
        stamp = self.get_clock().now().to_msg()
        observation = self.task.observe()
        # The state first: a new image is what the node takes as a new observation.
        state = JointState(name=STATE_NAMES, position=observation.state["state"].tolist())
        state.header.stamp = stamp
        self.state_pub.publish(state)
        for key, publisher in self.camera_pubs.items():
            pixels = observation.images[key]
            height, width = pixels.shape[:2]
            image = Image(height=height, width=width, encoding="rgb8", step=3 * width)
            image.data = pixels.tobytes()
            image.header.stamp = stamp
            publisher.publish(image)

    def run(self, startup_timeout: float) -> None:
        deadline = monotonic() + startup_timeout
        next_instruction = next_observation = 0.0
        while not self.done:
            now = monotonic()
            if self.first_action_at is None and now > deadline:
                text = self.status.status_text if self.status else "no status received"
                raise TimeoutError(f"no action on {PREFIX}/action; runtime: {text}")
            if now >= next_instruction:
                # Repeated, or the runtime would report it as stale.
                self.instruction_pub.publish(String(data=self.task.instruction))
                next_instruction = now + 1.0
            if self.first_action_at is None:
                if now >= next_observation:
                    self.publish_observation()
                    next_observation = now + 0.2
            elif self.status and now - self._last_action_at > 2.5 / self.status.action_rate_hz:
                # No action came: the arm stays where it is, but time does not stop.
                self._last_action_at += 1.0 / self.status.action_rate_hz
                self.held_steps += 1
                self._step(np.array([0.0] * 6 + [self._gripper]))
            rclpy.spin_once(self, timeout_sec=0.02)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=SUITES, default="libero_goal")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--episode", type=int, default=0, help="initial state")
    parser.add_argument(
        "--binary-gripper",
        action="store_true",
        help="the policy's gripper value is 1 for open and 0 for closed (Evo-1)",
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        metavar="STEPS",
        help="publish the images and the state only every STEPS steps; rendering takes most of "
        "the time, but the policy then sees up to STEPS - 1 steps into the past. The node stops "
        "when images are older than stale_image_timeout_sec: keep STEPS / control_hz well below it",
    )
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--states", type=Path, help="save the run for record_libero_montage.py")
    args = parser.parse_args()
    if args.render_every < 1:
        parser.error("--render-every must be at least 1")

    rclpy.init()
    task = Task(args.suite, args.task)
    node = LiberoBridge(
        task,
        args.episode,
        binary_gripper=args.binary_gripper,
        render_every=args.render_every,
    )
    try:
        node.run(args.startup_timeout)
        assert node.status is not None and node.first_action_at is not None
        runtime = json.loads(node.status.metadata_json)
        print(
            json.dumps(
                {
                    "suite": args.suite,
                    "task": args.task,
                    "episode": args.episode,
                    "instruction": task.instruction,
                    "success": node.success,
                    "steps": node.steps,
                    "held_steps": node.held_steps,
                    "render_every": args.render_every,
                    "max_step_ms": round(1000 * node.max_step_sec),
                    "seconds": round(monotonic() - node.first_action_at, 1),
                    "inferences": runtime["inferences"],
                    "avg_latency_ms": round(node.status.avg_latency_ms),
                    "control_hz": node.status.action_rate_hz,
                    "rtc_overlap_steps": runtime["rtc_overlap_steps"],
                }
            )
        )
        if args.states:
            args.states.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.states / f"{args.suite}_{args.task}.npz",
                states=np.array(node.states),
                xml=task.env._env.env.sim.model.get_xml(),
                instruction=task.instruction,
                success=node.success,
            )
    finally:
        task.env.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
