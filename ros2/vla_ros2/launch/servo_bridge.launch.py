from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("vla_ros2"), "config", "servo_bridge.example.yaml"]
                ),
            ),
            # Overrides the file, so actuation always has to be asked for on the command line.
            DeclareLaunchArgument("enable_actuation", default_value="false"),
            Node(
                package="vla_ros2",
                executable="vla_servo_bridge_node",
                name="vla_servo_bridge_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "enable_actuation": ParameterValue(
                            LaunchConfiguration("enable_actuation"), value_type=bool
                        )
                    },
                ],
            ),
        ]
    )
