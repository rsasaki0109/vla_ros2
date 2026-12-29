"""bag_benchmark.launch.py on a small generated bag, with the dummy model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import rosbag2_py
from launch import LaunchDescription, LaunchService
from launch.actions import (
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    Shutdown,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

_REPO_SRC = Path(__file__).resolve().parents[3] / "src"
_LAUNCH_FILE = Path(__file__).resolve().parents[1] / "launch" / "bag_benchmark.launch.py"
_SECONDS = 4.0
_HZ = 10.0


def _pythonpath() -> str:
    # colcon runs the tests without vla_ros2 itself on the path; only the nodes get it.
    return os.pathsep.join(filter(None, (str(_REPO_SRC), os.environ.get("PYTHONPATH"))))


def _write_bag(path: Path, *, instruction: bool) -> None:
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topics = {"/cam": "sensor_msgs/msg/Image", "/joints": "sensor_msgs/msg/JointState"}
    if instruction:
        topics["/say"] = "std_msgs/msg/String"
    for index, (name, kind) in enumerate(topics.items()):
        writer.create_topic(
            rosbag2_py.TopicMetadata(id=index, name=name, type=kind, serialization_format="cdr")
        )
    image = Image(height=8, width=8, encoding="rgb8", step=24, data=bytes(192))
    for i in range(int(_SECONDS * _HZ) + 1):
        stamp = 1_000_000_000 + int(i / _HZ * 1e9)
        if instruction and i % 10 == 0:
            writer.write("/say", serialize_message(String(data="from the bag")), stamp)
        writer.write("/cam", serialize_message(image), stamp)
        writer.write("/joints", serialize_message(JointState(name=["a"], position=[0.0])), stamp)


def _launch(tmp_path: Path, **arguments: str) -> Path:
    output = tmp_path / "run.jsonl"
    values = {
        "bag": str(tmp_path / "bag"),
        "output": str(output),
        "image_topic": "/cam",
        "joint_state_topic": "/joints",
        "instruction_topic": "/say",
        "model_kwargs_json": json.dumps({"chunk_size": 20, "latency_sec": 0.3}),
        "async_chunks": "true",
        **arguments,
    }
    service = LaunchService()
    service.include_launch_description(
        LaunchDescription(
            [
                SetEnvironmentVariable("PYTHONPATH", _pythonpath()),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(str(_LAUNCH_FILE)),
                    launch_arguments=values.items(),
                ),
                TimerAction(period=60.0, actions=[Shutdown(reason="test timeout")]),
            ]
        )
    )
    service.run()
    return output


def _rows(output: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_recorded_instruction(tmp_path: Path) -> None:
    _write_bag(tmp_path / "bag", instruction=True)
    output = _launch(tmp_path, rtc_overlap_steps="4")
    assert output.is_file()
    header, *rows, summary = _rows(output)

    assert (header["type"], header["model"], header["rtc_overlap_steps"]) == ("run", "dummy", 4)
    assert abs(summary["duration_sec"] - _SECONDS) < 0.5, summary
    assert summary["inferences"] >= 2, summary
    assert 295 < summary["latency_ms"]["p50"] < 500, summary
    assert summary["action_rate_hz"] > 0.7 * _HZ, summary
    chunks = [row for row in rows if row["type"] == "chunk"]
    assert {row["metadata"]["instruction"] for row in chunks} == {"from the bag"}
    assert "rtc" in chunks[-1]["metadata"]


def test_given_instruction_and_sync_stalls(tmp_path: Path) -> None:
    _write_bag(tmp_path / "bag", instruction=False)
    output = _launch(
        tmp_path,
        instruction="typed",
        async_chunks="false",
        model_kwargs_json=json.dumps({"latency_sec": 0.5}),
    )
    assert output.is_file()
    summary = _rows(output)[-1]
    assert summary["action_rate_hz"] < 0.4 * _HZ, summary
    assert summary["stalls"] >= 3, summary


def test_missing_instruction_is_explained(tmp_path: Path) -> None:
    _write_bag(tmp_path / "bag", instruction=False)
    parameters = [f"bag:={tmp_path / 'bag'}", "image_topic:=/cam", "joint_state_topic:=/joints"]
    result = subprocess.run(
        [sys.executable, "-c", "from vla_ros2_ros.bag_benchmark import main; main()"]
        + ["--ros-args", *(part for p in parameters for part in ("-p", p))],
        env={**os.environ, "PYTHONPATH": _pythonpath()},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "no recorded instruction" in result.stderr
