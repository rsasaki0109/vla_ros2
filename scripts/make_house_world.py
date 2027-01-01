#!/usr/bin/env python3
"""Turn a world of AWS RoboMaker (made for Gazebo Classic) into a Gazebo Sim world with a robot.

    python scripts/make_house_world.py models/small_house_world
    python scripts/make_house_world.py models/hospital_world --world hospital

The argument is a checkout of https://github.com/aws-robotics/aws-robomaker-small-house-world, or of
its bookstore or hospital; the world is written to ``house.sdf`` in it. Run Gazebo with
``GZ_SIM_RESOURCE_PATH`` set to its ``models`` folder.

The hospital also needs models by Open Robotics (https://app.gazebosim.org/OpenRobotics, CC BY 4.0),
which are downloaded into that folder (50 MB).
"""

from __future__ import annotations

import argparse
import re
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The file in "worlds", and where the robot starts: x, y, yaw.
WORLDS = {
    "house": ("small_house.world", (3.0, -2.0, -0.1)),
    "bookstore": ("bookstore.world", (3.5, 0.0, 0.0)),
    "hospital": ("hospital.world", (-3.0, 7.0, -2.3)),
}
FUEL_URL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/{0}/{1}/{0}.zip"
# What the hospital takes from there, and the version.
HOSPITAL_MODELS = {
    "AdjTable": 4,
    "AnesthesiaMachine": 2,
    "BMWCart": 2,
    "BPCart": 2,
    "BedTable": 2,
    "BedsideTable": 2,
    "BloodPressureMonitor": 2,
    "CGMClassic": 4,
    "Chair": 3,
    "Drawer": 2,
    "ElderLadyPatient": 2,
    "ElderMalePatient": 2,
    "FemaleVisitor": 2,
    "FemaleVisitorSit": 2,
    "IVStand": 2,
    "InstrumentCart1": 2,
    "InstrumentCart2": 2,
    "KitchenSink": 2,
    "MalePatientBed": 2,
    "MaleVisitorOnPhone": 2,
    "MaleVisitorSit": 2,
    "MetalCabinet": 2,
    "MopCart3": 2,
    "OfficeChairBlack": 2,
    "ParkingTrolleyMax": 3,
    "ParkingTrolleyMin": 3,
    "PatientFSit": 2,
    "PatientWheelChair": 4,
    "PotatoChipChair": 3,
    "Scrubs": 2,
    "Shower": 2,
    "StorageRack": 2,
    "StorageRackCoverOpen": 2,
    "StorageRackCovered": 2,
    "SurgicalTrolley": 2,
    "SurgicalTrolleyMed": 3,
    "Toilet": 2,
    "TrolleyBed": 3,
    "TrolleyBedPatient": 3,
    "VendingMachine": 4,
    "VisitorKidSit": 2,
    "WhiteChipChair": 3,
    "XRayMachine": 2,
}

CAMERA_HEIGHT = 0.4
LASER_HEIGHT = 0.22  # above the body; the thin mast is inside its shortest range
FLOOR_LASER_TILT = 0.46  # at the camera, towards the floor 0.8 m ahead of it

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
        <sensor name="floor_laser" type="gpu_lidar">
          <pose>0.09 0 {CAMERA_HEIGHT} 0 {FLOOR_LASER_TILT} 0</pose>
          <topic>house/floor_scan</topic><gz_frame_id>base_link</gz_frame_id>
          <update_rate>10</update_rate><always_on>1</always_on>
          <lidar><scan><horizontal><samples>121</samples><min_angle>-1.0472</min_angle>
            <max_angle>1.0472</max_angle></horizontal></scan>
            <range><min>0.1</min><max>5</max></range></lidar></sensor>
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


SUN = """<light name="sun" type="directional"><cast_shadows>0</cast_shadows>
      <pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction></light>"""


PLANE = "<plane><normal>0 0 1</normal><size>100 100</size></plane>"
GROUND = rf"""<model name="ground"><static>true</static>\1<link name="link">
      <collision name="c"><geometry>{PLANE}</geometry></collision>
      {_visual("v", "0 0 0 0 0 0", PLANE, "0.5 0.5 0.5 1")}</link></model>"""


def sills() -> str:
    """Two doorsills in the hospital that one can see, but that would not carry the robot."""

    shape = "<box><size>0.27 1.9 0.02</size></box>"
    return "".join(
        f"""
    <model name="sill{x:+.0f}"><static>true</static><pose>{x} 18 -0.01 0 0 0</pose>
      <link name="link"><collision name="c"><geometry>{shape}</geometry></collision></link>
    </model>"""
        for x in (-6.135, 6.135)
    )


def house(world: str) -> str:
    """The furnished building without the parts that Gazebo Sim cannot use."""

    world = re.sub(r"<gui>.*?</gui>", "", world, flags=re.S)
    world = re.sub(r"<physics.*?</physics>", SYSTEMS, world, flags=re.S)
    world = world.replace("<pose frame=''>", "<pose>")
    # Gazebo Sim does not find the pictures on the walls, and the televisions show photos of people.
    world = re.sub(r"<model name='((Desk)?Portrait|TV_).*?</model>", "", world, flags=re.S)
    # The same in the hospital. The files of the spotlight in the bookstore have other names.
    parts = r'<model name="[^"]*(Portrait|TV_|Spotlight)[^"]*">.*?</model>'
    world = re.sub(parts, "", world, flags=re.S)
    # These two come with Gazebo Classic only. The ground is 0.1 m below the floor of the hospital,
    # which has gaps.
    world = re.sub(r"<include>\s*<uri>model://sun</uri>\s*</include>", SUN, world)
    ground = r"<include>\s*<uri>model://ground_plane</uri>\s*(<pose>.*?</pose>)\s*</include>"
    world = re.sub(ground, GROUND, world, flags=re.S)
    world = re.sub(r'<world name="[^"]*">', '<world name="default">', world)
    world = world.replace("<shadows>1<", "<shadows>0<")
    # Shadows make software rendering several times slower.
    return re.sub(r"<cast_shadows>1<", "<cast_shadows>0<", world)


def fix_models(models: Path) -> None:
    """The furniture does not move, so the masses, some of them invalid, are not needed."""

    for path in models.glob("*/model.sdf"):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"<inertial>.*?</inertial>", "", text, flags=re.S)
        if "<static>" not in text:
            text = re.sub(r"(<model name=[^>]*>)", r"\1<static>true</static>", text, count=1)
        path.write_text(text.replace("file://models/", "model://"), encoding="utf-8")


def download_models(models: Path, wanted: dict[str, int]) -> None:
    """From Gazebo Fuel, those that are not there yet."""

    def download(name: str) -> None:
        part, archive = models / f"{name}.part", models / f"{name}.zip"
        shutil.rmtree(part, ignore_errors=True)
        url = FUEL_URL.format(name, wanted[name])
        with urllib.request.urlopen(url, timeout=60) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        with zipfile.ZipFile(archive) as content:
            content.extractall(part)
        archive.unlink()
        part.rename(models / name)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, (name for name in wanted if not (models / name).exists())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--world", choices=WORLDS, default="house")
    parser.add_argument(
        "--start",
        type=float,
        nargs=3,
        metavar=("X", "Y", "YAW"),
        help="where the robot starts",
    )
    parser.add_argument("--box", type=float, nargs=2, metavar=("X", "Y"), help="put a box there")
    args = parser.parse_args()
    file, start = WORLDS[args.world]
    if args.world == "hospital":
        download_models(args.checkout / "models", HOSPITAL_MODELS)
    fix_models(args.checkout / "models")
    world = house((args.checkout / "worlds" / file).read_text(encoding="utf-8"))
    output = args.checkout / "house.sdf"
    models = robot(*(args.start or start)) + (box(*args.box) if args.box else "")
    if args.world == "hospital":
        models += sills()
    world = world.replace("</world>", models + "\n  </world>")
    output.write_text(world, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
