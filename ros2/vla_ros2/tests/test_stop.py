"""Ctrl+C (SIGINT) and SIGTERM stop a node with exit code 0 and no traceback.

With ``ros2 launch`` a Ctrl+C arrives twice: from the terminal and from the launch process.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix

_REPO_SRC = Path(__file__).resolve().parents[3] / "src"
# Nodes that start without further settings, then one that is busy publishing when stopped.
_NODES = {
    "vla_runtime_node": [],
    "vla_runtime_recorder": [],
    "vla_controller_bridge_node": [],
    "vla_servo_bridge_node": [],
    "vla_smolvla_input_node": [],
    "vla_state_success_node": [],
    "vla_success_detector_node": [],
    "vla_task_sequencer_node": ["-p", "steps:=['pick up the block']"],
    "vla_smoke_input_node": ["-p", "publish_hz:=500.0"],
}


@pytest.mark.parametrize(
    ("stop", "count"),
    [(signal.SIGINT, 1), (signal.SIGINT, 2), (signal.SIGTERM, 1)],
    ids=["sigint", "sigint_twice", "sigterm"],
)
@pytest.mark.parametrize("executable", _NODES)
def test_node_stops_cleanly(
    executable: str, stop: signal.Signals, count: int, tmp_path: Path
) -> None:
    program = Path(get_package_prefix("vla_ros2")) / "lib" / "vla_ros2" / executable
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(_REPO_SRC), env.get("PYTHONPATH"))))
    name = f"stop_test_{executable}_{stop.name.lower()}_{count}"
    log = tmp_path / "node.log"

    context = rclpy.Context()
    rclpy.init(context=context)
    watcher = rclpy.create_node("stop_test_watcher", context=context)
    with log.open("w") as output:
        process = subprocess.Popen(
            [program, "--ros-args", "-r", f"__node:={name}", *_NODES[executable]],
            cwd=tmp_path,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30.0
            while name not in watcher.get_node_names():
                assert process.poll() is None, log.read_text()
                assert time.monotonic() < deadline, f"{executable} did not start"
                time.sleep(0.05)
            time.sleep(0.5)
            process.send_signal(stop)
            for _ in range(count - 1):
                time.sleep(0.005)
                process.send_signal(stop)
            code = process.wait(timeout=15.0)
        finally:
            process.kill()
            process.wait()
            watcher.destroy_node()
            rclpy.shutdown(context=context)

    text = log.read_text()
    assert code == 0, text
    assert "Traceback" not in text
