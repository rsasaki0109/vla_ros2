#!/usr/bin/env python3
"""Turn AWS RoboMaker's small house (made for Gazebo Classic) into a Gazebo Sim world with a robot.

    python scripts/make_house_world.py models/small_house_world

The argument is a checkout of https://github.com/aws-robotics/aws-robomaker-small-house-world; the
world is written to ``house.sdf`` in it. Run Gazebo with ``GZ_SIM_RESOURCE_PATH`` set to its
``models`` folder.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

CAMERA_HEIGHT = 0.4
LASER_HEIGHT = 0.22  # above the body; the thin mast is inside its shortest range

SYSTEMS = """
    <physics name="fast" type="ode">
      <max_step_size>0.005</max_step_size><real_time_factor>1</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>"""


def _visual(name: str, pose: str, shape: str, color: str) -> str:
    return (
        f'<visual name="{name}"><pose>{pose}</pose><geometry>{shape}</geometry><material>'
        f"<ambient>{color}</ambient><diffuse>{color}</diffuse><specular>0.2 0.2 0.2 1</specular>"
        "</material></visual>"
    )


def robot(x: float, y: float, yaw: float) -> str:
    dark, white, green = "0.08 0.09 0.11 1", "0.92 0.93 0.95 1", "0.1 0.75 0.55 1"
    body = "<cylinder><radius>0.17</radius><length>0.12</length></cylinder>"
    tire = "<cylinder><radius>0.05</radius><length>0.03</length></cylinder>"
    wheels = "".join(
        f"""
      <link name="{side}_wheel"><pose>0 {offset} 0.05 -1.5708 0 0</pose>
        <inertial><mass>0.5</mass><inertia><ixx>0.0005</ixx><iyy>0.0005</iyy><izz>0.0007</izz>
          </inertia></inertial>
        <collision name="c"><geometry>{tire}</geometry></collision>
        {_visual("v", "0 0 0 0 0 0", tire, dark)}
      </link>
      <joint name="{side}_joint" type="revolute"><parent>base_link</parent>
        <child>{side}_wheel</child><axis><xyz>0 0 1</xyz></axis></joint>"""
        for side, offset in (("left", 0.14), ("right", -0.14))
    )
    casters = "".join(
        f'<collision name="caster{i}"><pose>{cx} 0 0.02 0 0 0</pose><geometry><sphere>'
        "<radius>0.02</radius></sphere></geometry><surface><friction><ode><mu>0</mu><mu2>0</mu2>"
        "</ode></friction></surface></collision>"
        for i, cx in enumerate((0.12, -0.12))
    )
    lens_pose = f"0.075 0 {CAMERA_HEIGHT} 0 1.5708 0"
    lens = "<cylinder><radius>0.018</radius><length>0.02</length></cylinder>"
    return f"""
    <model name="robot"><pose>{x} {y} 0.01 0 0 {yaw}</pose>
      <link name="base_link">
        <inertial><pose>0 0 0.08 0 0 0</pose><mass>5</mass>
          <inertia><ixx>0.06</ixx><iyy>0.06</iyy><izz>0.08</izz></inertia></inertial>
        <collision name="body"><pose>0 0 0.1 0 0 0</pose><geometry>{body}</geometry></collision>
        {casters}
        {_visual("body", "0 0 0.1 0 0 0", body, white)}
        {
        _visual(
            "ring",
            "0 0 0.165 0 0 0",
            "<cylinder><radius>0.172</radius><length>0.015</length></cylinder>",
            green,
        )
    }
        {
        _visual(
            "mast",
            "0 0 0.27 0 0 0",
            "<cylinder><radius>0.018</radius><length>0.2</length></cylinder>",
            dark,
        )
    }
        {
        _visual(
            "head", f"0.02 0 {CAMERA_HEIGHT} 0 0 0", "<box><size>0.09 0.12 0.07</size></box>", dark
        )
    }
        {_visual("lens", lens_pose, lens, green)}
        <sensor name="camera" type="camera"><pose>0.09 0 {CAMERA_HEIGHT} 0 0 0</pose>
          <topic>house/camera</topic><update_rate>10</update_rate><always_on>1</always_on>
          <camera><horizontal_fov>1.9</horizontal_fov>
            <image><width>256</width><height>256</height></image>
            <clip><near>0.05</near><far>40</far></clip></camera></sensor>
        <sensor name="laser" type="gpu_lidar"><pose>0 0 {LASER_HEIGHT} 0 0 0</pose>
          <topic>house/scan</topic><gz_frame_id>base_link</gz_frame_id>
         <update_rate>5</update_rate><always_on>1</always_on>
          <lidar><scan><horizontal><samples>360</samples><min_angle>-3.1416</min_angle>
            <max_angle>3.1241</max_angle></horizontal></scan>
            <range><min>0.18</min><max>8</max></range></lidar></sensor>
      </link>{wheels}
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_joint</left_joint><right_joint>right_joint</right_joint>
        <wheel_separation>0.28</wheel_separation><wheel_radius>0.05</wheel_radius>
        <topic>house/cmd_vel</topic><odom_topic>house/wheel_odom</odom_topic>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system"
              name="gz::sim::systems::OdometryPublisher">
        <odom_topic>house/odom</odom_topic><odom_publish_frequency>20</odom_publish_frequency>
        <robot_base_frame>base_link</robot_base_frame>
        <tf_topic>house/tf</tf_topic><odom_frame>odom</odom_frame>
      </plugin>
    </model>"""


def box(x: float, y: float) -> str:
    """Something in the way: 0.4 m wide and 0.5 m high."""

    shape = "<box><size>0.4 0.4 0.5</size></box>"
    return f"""
    <model name="box"><static>true</static><pose>{x} {y} 0.25 0 0 0</pose>
      <link name="link"><collision name="c"><geometry>{shape}</geometry></collision>
        {_visual("v", "0 0 0 0 0 0", shape, "0.85 0.55 0.2 1")}
      </link>
    </model>"""


def house(world: str) -> str:
    """The furnished house without the parts that Gazebo Sim cannot use."""

    world = re.sub(r"<gui>.*?</gui>", "", world, flags=re.S)
    world = re.sub(r"<physics.*?</physics>", SYSTEMS, world, flags=re.S)
    world = world.replace("<pose frame=''>", "<pose>")
    # Gazebo Sim does not find the pictures on the walls, and the televisions show photos of people.
    world = re.sub(r"<model name='((Desk)?Portrait|TV_).*?</model>", "", world, flags=re.S)
    # Shadows make software rendering several times slower.
    return re.sub(r"<cast_shadows>1<", "<cast_shadows>0<", world)


def fix_models(models: Path) -> None:
    """The furniture does not move, so the masses, some of them invalid, are not needed."""

    for path in models.glob("*/model.sdf"):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"<inertial>.*?</inertial>", "", text, flags=re.S)
        if "<static>" not in text:
            text = re.sub(r"(<model name=[^>]*>)", r"\1<static>true</static>", text, count=1)
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "--start",
        type=float,
        nargs=3,
        default=(3.0, -2.0, -0.1),
        metavar=("X", "Y", "YAW"),
        help="where the robot starts",
    )
    parser.add_argument("--box", type=float, nargs=2, metavar=("X", "Y"), help="put a box there")
    args = parser.parse_args()
    fix_models(args.checkout / "models")
    world = house((args.checkout / "worlds" / "small_house.world").read_text(encoding="utf-8"))
    output = args.checkout / "house.sdf"
    models = robot(*args.start) + (box(*args.box) if args.box else "")
    world = world.replace("</world>", models + "\n  </world>")
    output.write_text(world, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
