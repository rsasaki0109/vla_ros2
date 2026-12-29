"""Play a rosbag2 recording into the runtime node and write latency / action results.

    ros2 launch vla_ros2 bag_benchmark.launch.py bag:=/path/to/bag output:=/tmp/run.jsonl \\
        model_name:=dummy model_kwargs_json:='{"chunk_size": 20, "latency_sec": 0.5}' \\
        async_chunks:=true

Inputs and actions stay on private /vla/bag_benchmark topics: nothing reaches /vla/action.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    def arg(name: str) -> LaunchConfiguration:
        return LaunchConfiguration(name)

    def text(name: str) -> ParameterValue:
        # launch_ros YAML-parses string arguments; keep these as strings.
        return ParameterValue(LaunchConfiguration(name), value_type=str)

    def number(name: str) -> ParameterValue:
        return ParameterValue(LaunchConfiguration(name), value_type=float)

    return LaunchDescription(
        [
            DeclareLaunchArgument("bag"),
            DeclareLaunchArgument("output", default_value="bag_benchmark.jsonl"),
            DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
            DeclareLaunchArgument("joint_state_topic", default_value="/joint_states"),
            DeclareLaunchArgument("instruction_topic", default_value="/vla/instruction"),
            DeclareLaunchArgument("instruction", default_value=""),
            DeclareLaunchArgument("rate", default_value="1.0"),
            DeclareLaunchArgument("max_duration_sec", default_value="0.0"),
            DeclareLaunchArgument("model_name", default_value="dummy"),
            DeclareLaunchArgument("pretrained", default_value="lerobot/smolvla_base"),
            DeclareLaunchArgument("device", default_value="cuda:0"),
            DeclareLaunchArgument("model_kwargs_json", default_value=""),
            DeclareLaunchArgument("control_hz", default_value="10.0"),
            DeclareLaunchArgument("async_chunks", default_value="false"),
            DeclareLaunchArgument("rtc_overlap_steps", default_value="0"),
            Node(
                package="vla_ros2",
                executable="vla_runtime_node",
                name="vla_bag_benchmark_runtime",
                output="screen",
                on_exit=Shutdown(reason="the runtime node exited"),
                parameters=[
                    {
                        "model_name": arg("model_name"),
                        "pretrained": text("pretrained"),
                        "device": text("device"),
                        "model_kwargs_json": text("model_kwargs_json"),
                        "control_hz": number("control_hz"),
                        "async_chunks": arg("async_chunks"),
                        "rtc_overlap_steps": arg("rtc_overlap_steps"),
                        "dry_run": True,
                        "publish_actions_in_dry_run": True,
                        "instruction_msg_type": "vla_instruction",
                        "image_topic": "/vla/bag_benchmark/image",
                        "joint_state_topic": "/vla/bag_benchmark/joint_states",
                        "instruction_topic": "/vla/bag_benchmark/instruction",
                        "action_topic": "/vla/bag_benchmark/action",
                        "action_chunk_topic": "/vla/bag_benchmark/action_chunk",
                        "status_topic": "/vla/bag_benchmark/status",
                        "diagnostics_topic": "/vla/bag_benchmark/diagnostics",
                    }
                ],
            ),
            Node(
                package="vla_ros2",
                executable="vla_bag_benchmark_node",
                name="vla_bag_benchmark_node",
                output="screen",
                on_exit=Shutdown(reason="the benchmark finished"),
                parameters=[
                    {
                        "bag": text("bag"),
                        "output": text("output"),
                        "image_topic": text("image_topic"),
                        "joint_state_topic": text("joint_state_topic"),
                        "instruction_topic": text("instruction_topic"),
                        "instruction": text("instruction"),
                        "rate": number("rate"),
                        "max_duration_sec": number("max_duration_sec"),
                    }
                ],
            ),
        ]
    )
