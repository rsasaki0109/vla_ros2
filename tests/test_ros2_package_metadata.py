"""Non-ROS metadata tests for the ros2/ packages.

These tests parse package.xml, setup.py, CMakeLists.txt, .msg, and launch files
with the standard library only, so CI can guard ROS2 integration shape without a
ROS2 / colcon installation.
"""

from __future__ import annotations

import ast
from pathlib import Path
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parents[1]
ROS_PKG = REPO_ROOT / "ros2" / "vla_ros2"
GZ_PKG = REPO_ROOT / "ros2" / "vla_ros2_gz"
MSGS_PKG = REPO_ROOT / "ros2" / "vla_ros2_msgs"
LAUNCH_DIR = ROS_PKG / "launch"
GZ_LAUNCH_DIR = GZ_PKG / "launch"
MSG_DIR = MSGS_PKG / "msg"

EXPECTED_GZ_ENTRY_POINTS = {
    "vla_action_bridge_node": "vla_ros2_gz_ros.action_bridge:main",
    "vla_smolvla_joint_bridge_node": "vla_ros2_gz_ros.smolvla_joint_bridge:main",
}

EXPECTED_ENTRY_POINTS = {
    "vla_action_replay_node": "vla_ros2_ros.action_replay:main",
    "vla_bag_benchmark_node": "vla_ros2_ros.bag_benchmark:main",
    "vla_runtime_node": "vla_ros2_ros.node:main",
    "vla_runtime_recorder": "vla_ros2_ros.log_recorder:main",
    "vla_smoke_input_node": "vla_ros2_ros.smoke_input:main",
    "vla_controller_bridge_node": "vla_ros2_ros.controller_bridge:main",
    "vla_servo_bridge_node": "vla_ros2_ros.servo_bridge:main",
    "vla_smolvla_input_node": "vla_ros2_ros.smolvla_input:main",
    "vla_success_detector_node": "vla_ros2_ros.success_detector:main",
    "vla_arrival_node": "vla_ros2_ros.arrival:main",
    "vla_detour_node": "vla_ros2_ros.detour:main",
    "vla_goal_search_node": "vla_ros2_ros.goal_search:main",
    "vla_obstacle_stop_node": "vla_ros2_ros.obstacle_stop:main",
    "vla_state_success_node": "vla_ros2_ros.state_success:main",
    "vla_task_sequencer_node": "vla_ros2_ros.task_sequencer:main",
}

EXPECTED_SMOKE_TOPIC_ARGS = {
    "image_topic",
    "instruction_topic",
    "joint_state_topic",
    "action_topic",
    "status_topic",
    "diagnostics_topic",
}


def _parse_package_xml(path: Path) -> dict[str, object]:
    root = ElementTree.fromstring(path.read_text(encoding="utf-8"))
    build_type_el = root.find("./export/build_type")
    return {
        "format": root.attrib.get("format"),
        "name": (root.findtext("name") or "").strip(),
        "build_type": (build_type_el.text or "").strip() if build_type_el is not None else None,
        "exec_depend": {el.text.strip() for el in root.findall("exec_depend") if el.text},
        "build_depend": {el.text.strip() for el in root.findall("build_depend") if el.text},
        "depend": {el.text.strip() for el in root.findall("depend") if el.text},
        "groups": {el.text.strip() for el in root.findall("member_of_group") if el.text},
    }


def _parse_msg_fields(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" in line:  # skip blanks, comments, and constants
            continue
        parts = line.split()
        if len(parts) >= 2:
            fields[parts[1]] = parts[0]
    return fields


def _find_setup_call(source: str) -> ast.Call:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setup"
        ):
            return node
    raise AssertionError("setup() call not found in setup.py")


def _setup_keyword(call: ast.Call, name: str) -> ast.expr:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    raise AssertionError(f"setup() keyword {name!r} not found")


def _declared_launch_args(source: str) -> dict[str, object]:
    """Return DeclareLaunchArgument name -> default (None if not a constant)."""

    args: dict[str, object] = {}
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id != "DeclareLaunchArgument":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = str(node.args[0].value)
        default: object = None
        for keyword in node.keywords:
            if keyword.arg == "default_value" and isinstance(keyword.value, ast.Constant):
                default = keyword.value.value
        args[name] = default
    return args


def _node_executables(source: str) -> set[str]:
    executables: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id != "Node":
            continue
        for keyword in node.keywords:
            if keyword.arg == "executable" and isinstance(keyword.value, ast.Constant):
                executables.add(str(keyword.value.value))
    return executables


def test_vla_ros2_package_xml() -> None:
    meta = _parse_package_xml(ROS_PKG / "package.xml")
    assert meta["name"] == "vla_ros2"
    assert meta["format"] == "3"
    assert meta["build_type"] == "ament_python"
    assert {"rclpy", "sensor_msgs", "std_msgs", "diagnostic_msgs", "vla_ros2_msgs"}.issubset(
        meta["exec_depend"]  # type: ignore[arg-type]
    )


def test_vla_ros2_msgs_package_xml() -> None:
    meta = _parse_package_xml(MSGS_PKG / "package.xml")
    assert meta["name"] == "vla_ros2_msgs"
    assert meta["build_type"] == "ament_cmake"
    assert "rosidl_default_generators" in meta["build_depend"]  # type: ignore[operator]
    assert "rosidl_interface_packages" in meta["groups"]  # type: ignore[operator]


def test_cmakelists_lists_all_existing_messages() -> None:
    cmake = (MSGS_PKG / "CMakeLists.txt").read_text(encoding="utf-8")
    msg_files = sorted(p.name for p in MSG_DIR.glob("*.msg"))
    assert msg_files  # sanity: messages exist
    for name in msg_files:
        assert f"msg/{name}" in cmake, f"{name} not registered in CMakeLists.txt"


def test_msg_definitions_have_expected_fields() -> None:
    action = _parse_msg_fields(MSG_DIR / "VLAAction.msg")
    assert action.get("data") == "float32[]"
    assert action.get("action_space") == "string"
    assert action.get("model_name") == "string"

    chunk = _parse_msg_fields(MSG_DIR / "VLAActionChunk.msg")
    assert chunk.get("actions") == "vla_ros2_msgs/VLAAction[]"

    status = _parse_msg_fields(MSG_DIR / "VLAStatus.msg")
    assert status.get("ready") == "bool"
    assert status.get("dry_run") == "bool"

    task_status = _parse_msg_fields(MSG_DIR / "VLATaskStatus.msg")
    assert task_status.get("success") == "bool"
    assert task_status.get("confidence") == "float32"
    assert task_status.get("instruction") == "string"

    instruction = _parse_msg_fields(MSG_DIR / "VLAInstruction.msg")
    assert instruction.get("text") == "string"
    assert instruction.get("task_id") == "string"


def test_setup_py_declares_node_entry_points() -> None:
    call = _find_setup_call((ROS_PKG / "setup.py").read_text(encoding="utf-8"))
    entry_points = ast.literal_eval(_setup_keyword(call, "entry_points"))
    scripts = entry_points["console_scripts"]
    parsed = dict(item.split(" = ", 1) for item in scripts)
    assert parsed == EXPECTED_ENTRY_POINTS


def test_entry_point_modules_exist() -> None:
    for target in EXPECTED_ENTRY_POINTS.values():
        module_path = target.split(":", 1)[0]  # e.g. vla_ros2_ros.node
        relative = Path(*module_path.split(".")).with_suffix(".py")
        assert (ROS_PKG / relative).is_file(), f"missing module for entry point: {target}"


def test_setup_py_installs_launch_and_config() -> None:
    source = (ROS_PKG / "setup.py").read_text(encoding="utf-8")
    assert "launch/*.launch.py" in source
    assert "config/*.yaml" in source


def test_launch_files_are_valid_python_with_entrypoint() -> None:
    launch_files = sorted(LAUNCH_DIR.glob("*.launch.py"))
    assert launch_files
    for path in launch_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)  # raises SyntaxError on broken launch files
        functions = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        assert "generate_launch_description" in functions, f"{path.name} missing entrypoint"


def test_smoke_launch_declares_runtime_topics_and_nodes() -> None:
    source = (LAUNCH_DIR / "smoke.launch.py").read_text(encoding="utf-8")
    args = _declared_launch_args(source)
    assert EXPECTED_SMOKE_TOPIC_ARGS.issubset(args.keys())
    executables = _node_executables(source)
    assert {"vla_runtime_node", "vla_smoke_input_node"}.issubset(executables)


def test_smoke_launch_test_file_exists() -> None:
    path = ROS_PKG / "tests" / "test_smoke_launch.py"
    assert path.is_file()
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "generate_test_description"
        for node in ast.walk(tree)
    )


def test_bringup_docs_and_example_config_exist() -> None:
    assert (REPO_ROOT / "ros2" / "BRINGUP.md").is_file()
    assert (REPO_ROOT / "ros2" / "SIM.md").is_file()
    assert (REPO_ROOT / "ros2" / "WORKSPACE.md").is_file()
    example = ROS_PKG / "config" / "robot.example.yaml"
    assert example.is_file()
    text = example.read_text(encoding="utf-8")
    assert "dry_run: true" in text
    assert "action_low:" in text
    dashcam = ROS_PKG / "config" / "bringup.dashcam.example.yaml"
    assert dashcam.is_file()
    assert "require_image: true" in dashcam.read_text(encoding="utf-8")
    bringup_script = REPO_ROOT / "scripts" / "bringup_validate.sh"
    assert bringup_script.is_file()
    instr_pub = REPO_ROOT / "scripts" / "publish_instruction.py"
    assert instr_pub.is_file()
    assert "instruction_qos" in instr_pub.read_text(encoding="utf-8")
    gz_validate = REPO_ROOT / "scripts" / "gz_smoke_validate.sh"
    assert gz_validate.is_file()
    gz_probe = REPO_ROOT / "scripts" / "gz_smoke_probe.py"
    assert gz_probe.is_file()
    assert "joint_trajectory_controller/joint_trajectory" in gz_probe.read_text(encoding="utf-8")
    bridge_cfg = ROS_PKG / "config" / "controller_bridge.example.yaml"
    assert bridge_cfg.is_file()
    assert "enable_actuation: false" in bridge_cfg.read_text(encoding="utf-8")
    servo_cfg = ROS_PKG / "config" / "servo_bridge.example.yaml"
    assert "enable_actuation: false" in servo_cfg.read_text(encoding="utf-8")
    assert (ROS_PKG / "launch" / "servo_bridge.launch.py").is_file()
    assert (ROS_PKG / "launch" / "controller_bridge.launch.py").is_file()
    assert (ROS_PKG / "launch" / "bringup_phase_c.launch.py").is_file()
    assert (ROS_PKG / "vla_ros2_ros" / "controller_bridge.py").is_file()
    assert (GZ_PKG / "launch" / "gz_smolvla.launch.py").is_file()
    assert (GZ_PKG / "config" / "gz_smolvla.yaml").is_file()
    gz_smolvla_validate = REPO_ROOT / "scripts" / "gz_smolvla_validate.sh"
    assert gz_smolvla_validate.is_file()


def test_bootstrap_ros2_workspace_script_exists() -> None:
    script = REPO_ROOT / "scripts" / "bootstrap_ros2_workspace.sh"
    assert script.is_file()
    source = script.read_text(encoding="utf-8")
    assert "rosdep install" in source
    assert "colcon build" in source
    assert "ament_python" in source


def test_smolvla_so100_demo_script_exists() -> None:
    path = REPO_ROOT / "scripts" / "record_smolvla_so100_demo.py"
    assert path.is_file()
    source = path.read_text(encoding="utf-8")
    assert "load_model" in source
    assert "svla_so100_stacking" in source
    assert (REPO_ROOT / "src" / "vla_ros2" / "sim" / "so100_kinematic.py").is_file()


def test_smolvla_finetune_and_playground_scripts_exist() -> None:
    finetune = REPO_ROOT / "scripts" / "finetune_smolvla_so100.sh"
    assert finetune.is_file()
    assert "lerobot/svla_so100_stacking" in finetune.read_text(encoding="utf-8")
    gz_demo = REPO_ROOT / "scripts" / "record_gz_smolvla_demo.py"
    assert gz_demo.is_file()
    assert "gz_smolvla.launch.py" in gz_demo.read_text(encoding="utf-8")
    playground = REPO_ROOT / "scripts" / "vla_playground.py"
    assert playground.is_file()
    assert "gradio" in playground.read_text(encoding="utf-8")
    assert "--ros" in playground.read_text(encoding="utf-8")
    launch_pg = REPO_ROOT / "scripts" / "launch_playground_gz.sh"
    assert launch_pg.is_file()
    launch_pg_text = launch_pg.read_text(encoding="utf-8")
    assert "publish_instruction:=false" in launch_pg_text
    assert (REPO_ROOT / "scripts" / "vla_playground_ros_bridge.py").is_file()
    compare_script = REPO_ROOT / "scripts" / "compare_vla_models.py"
    assert compare_script.is_file()
    assert "compare_models" in compare_script.read_text(encoding="utf-8")
    playground_text = playground.read_text(encoding="utf-8")
    assert "Compare adapters" in playground_text
    assert (REPO_ROOT / "docs" / "assets" / "vla_compare_summary.json").is_file()
    assert (REPO_ROOT / "docs" / "assets" / "vla_compare_local.json").is_file()
    assert (REPO_ROOT / "docs" / "assets" / "gz_smolvla_compare_metrics.json").is_file()
    assert (REPO_ROOT / "docs" / "assets" / "gz_smolvla_offline_base.gif").is_file()
    compare_sh = REPO_ROOT / "scripts" / "record_gz_smolvla_compare.sh"
    assert compare_sh.is_file()
    assert (REPO_ROOT / "scripts" / "vla_gz_env.sh").is_file()
    smolvla_input = ROS_PKG / "vla_ros2_ros" / "smolvla_input.py"
    assert "publish_instruction" in smolvla_input.read_text(encoding="utf-8")
    gz_launch = (GZ_PKG / "launch" / "gz_smolvla.launch.py").read_text(encoding="utf-8")
    assert "publish_instruction" in gz_launch
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/assets/gz_smolvla_demo.gif" in readme
    assert (REPO_ROOT / "docs" / "assets" / "gz_smolvla_demo.gif").is_file()


def test_gazebo_nightly_workflow_exists() -> None:
    workflow = REPO_ROOT / ".github" / "workflows" / "gazebo-nightly.yml"
    assert workflow.is_file()
    source = workflow.read_text(encoding="utf-8")
    assert "gz_smoke_validate.sh all" in source
    assert "gz_smolvla_validate.sh infer" in source
    pr_workflow = (REPO_ROOT / ".github" / "workflows" / "gazebo-pr.yml").read_text(
        encoding="utf-8"
    )
    assert "pull_request:" in pr_workflow
    assert "gz_smoke_validate.sh all" in pr_workflow


def test_vla_ros2_gz_package_xml() -> None:
    meta = _parse_package_xml(GZ_PKG / "package.xml")
    assert meta["name"] == "vla_ros2_gz"
    assert meta["build_type"] == "ament_python"
    assert {"ros_gz_sim", "gz_ros2_control", "vla_ros2", "vla_ros2_msgs"}.issubset(
        meta["exec_depend"]  # type: ignore[arg-type]
    )


def test_vla_ros2_gz_setup_py_declares_bridge_entry_point() -> None:
    call = _find_setup_call((GZ_PKG / "setup.py").read_text(encoding="utf-8"))
    entry_points = ast.literal_eval(_setup_keyword(call, "entry_points"))
    scripts = entry_points["console_scripts"]
    parsed = dict(item.split(" = ", 1) for item in scripts)
    assert parsed == EXPECTED_GZ_ENTRY_POINTS


def test_gz_smoke_launch_declares_safety_defaults() -> None:
    source = (GZ_LAUNCH_DIR / "gz_smoke.launch.py").read_text(encoding="utf-8")
    args = _declared_launch_args(source)
    assert args["dry_run"] == "true"
    assert args["enable_actuation"] == "false"
    executables = _node_executables(source)
    assert {"vla_runtime_node", "vla_smoke_input_node", "vla_action_bridge_node"}.issubset(
        executables
    )


def test_gz_package_ships_arm_and_controller_config() -> None:
    assert (GZ_PKG / "urdf" / "vla_arm.urdf.xacro").is_file()
    controllers = (GZ_PKG / "config" / "vla_arm_controllers.yaml").read_text(encoding="utf-8")
    assert "joint_trajectory_controller" in controllers
    assert "joint_1" in controllers


def test_launch_dry_run_defaults_to_true() -> None:
    """Safety: any launch file exposing dry_run must default it to 'true'."""

    checked = 0
    for path in sorted(LAUNCH_DIR.glob("*.launch.py")):
        args = _declared_launch_args(path.read_text(encoding="utf-8"))
        if "dry_run" in args:
            checked += 1
            assert args["dry_run"] == "true", f"{path.name} dry_run default is not 'true'"
    assert checked > 0, "expected at least one launch file to declare dry_run"


def test_success_detector_launch_and_config() -> None:
    source = (LAUNCH_DIR / "success_detector.launch.py").read_text(encoding="utf-8")
    assert "vla_success_detector_node" in _node_executables(source)
    assert {"vlm_name", "pretrained", "check_hz"}.issubset(_declared_launch_args(source))
    config = (ROS_PKG / "config" / "success_detector.yaml").read_text(encoding="utf-8")
    assert "vla_success_detector_node:" in config
    assert "/vla/task_status" in config
