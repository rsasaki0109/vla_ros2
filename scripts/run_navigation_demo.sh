#!/usr/bin/env bash
# Drive a simulated robot through a house, a bookstore or a hospital by telling it where to go, without a robot or a GPU.
#
# Usage:
#   ./scripts/run_navigation_demo.sh                                # the three goals below
#   ./scripts/run_navigation_demo.sh "blue chair"                   # one goal
#   ./scripts/run_navigation_demo.sh "refrigerator" "blue chair" "wooden door"
#   WORLD=hospital ./scripts/run_navigation_demo.sh "wheelchair"
#
# Options come after the goals; they are those of scripts/navigate_house.py. The first run installs into .venv-navigation and
# downloads the models (1.6 GB, into the Hugging Face cache) and the house (0.2 GB, into models/); later
# runs start directly.
#
# Environment:
#   WORLD            house (default), bookstore or hospital; each is downloaded once (0.1 to 0.2 GB)
#   START="X Y YAW"  where the robot starts (default: see scripts/make_house_world.py)
#   BOX="X Y"        puts a box there, to see the robot stop in front of it and drive around it
#   VLA_ROS2_VENV    virtual environment (default: .venv-navigation)
#
# Do not use `set -u` — sourcing ROS setup files references unset variables.

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VLA_ROS2_VENV:-${ROOT}/.venv-navigation}"
WORKSPACE="${VENV_DIR}/ros2_ws"
MODELS="${ROOT}/models"
CONFIG="${ROOT}/ros2/vla_ros2/config/house_navigation.example.yaml"
NAV2_CONFIG="${ROOT}/ros2/vla_ros2/config/house_nav2.example.yaml"
LOGS="${ROOT}/log/navigation_demo"
ROS_SETUP="/opt/ros/jazzy/setup.bash"

TORCH_INDEX="https://download.pytorch.org/whl/cpu"

log() {
  printf '[demo] %s\n' "$*"
}

die() {
  printf '[demo] ERROR: %s\n' "$*" >&2
  exit 1
}

case " $* " in
  *" -h "* | *" --help "*)
    sed -n '2,/^# Do not use/{/^# Do not use/!s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
    exit 0
    ;;
esac

WORLD="${WORLD:-house}"
case "${WORLD}" in
  house)
    HOUSE="${MODELS}/small_house_world"
    HOUSE_COMMIT="ff9631ca6d1db9c1ba656498151464b5ab74aafe"
    default_goals=("refrigerator" "blue chair" "wooden door")
    ;;
  bookstore)
    HOUSE="${MODELS}/bookstore_world"
    HOUSE_COMMIT="f5a2aaacd5418f9ecfa30f79e788856417f17c13"
    default_goals=("stool")
    ;;
  hospital)
    HOUSE="${MODELS}/hospital_world"
    HOUSE_COMMIT="7161eb8448f5cba6a469da7a79ae5d660b0b7f58"
    default_goals=("wheelchair")
    ;;
  *) die "WORLD must be house, bookstore or hospital" ;;
esac
HOUSE_URL="https://github.com/aws-robotics/aws-robomaker-$(basename "${HOUSE}" | tr _ -)"

goals=()
while (($# > 0)) && [[ "$1" != --* ]]; do
  goals+=("$1")
  shift
done
((${#goals[@]} > 0)) || goals=("${default_goals[@]}")

# --- What needs sudo is only checked ---
[[ -f "${ROS_SETUP}" ]] || die "ROS 2 Jazzy is missing; see ros2/WORKSPACE.md"
command -v python3.12 >/dev/null || die "python3.12 is missing (ROS 2 Jazzy uses it)"
# shellcheck disable=SC1090
source "${ROS_SETUP}"
missing=()
python3.12 -c "import ensurepip" 2>/dev/null || missing+=(python3-venv)
command -v cmake >/dev/null && command -v c++ >/dev/null || missing+=(cmake build-essential)
command -v git >/dev/null || missing+=(git)
[[ -d /opt/ros/jazzy/share/ros_gz_sim ]] || missing+=(ros-jazzy-ros-gz-sim)
[[ -d /opt/ros/jazzy/share/ros_gz_bridge ]] || missing+=(ros-jazzy-ros-gz-bridge)
for package in nav2-planner nav2-navfn-planner nav2-controller \
  nav2-regulated-pure-pursuit-controller nav2-bt-navigator nav2-lifecycle-manager; do
  [[ -d "/opt/ros/jazzy/share/${package//-/_}" ]] || missing+=("ros-jazzy-${package}")
done
((${#missing[@]} == 0)) || die "install these first: sudo apt install ${missing[*]}"

# --- Install and download what is not there yet ---
if [[ ! -d "${VENV_DIR}" ]]; then
  log "creating ${VENV_DIR}"
  python3.12 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
if ! python - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

try:
    [version(name) for name in ("vla_ros2", "torch", "transformers", "efficientnet-pytorch")]
    [version(name) for name in ("catkin_pkg", "lark", "colcon-common-extensions")]
    ok = version("empy") == "3.3.4"
except PackageNotFoundError:
    ok = False
sys.exit(not ok)
PY
then
  log "installing Python packages (about 1.5 GB, once)"
  pip install torch --index-url "${TORCH_INDEX}"
  # The second line builds the ROS 2 packages; ROS 2 Jazzy needs empy 3.
  pip install -e "${ROOT}[omnivla]" \
    colcon-common-extensions "empy==3.3.4" catkin_pkg lark
fi

mkdir -p "${MODELS}" "${LOGS}"
rm -f "${LOGS}"/*.log
if [[ "$(git -C "${HOUSE}" rev-parse HEAD 2>/dev/null)" != "${HOUSE_COMMIT}" ]]; then
  [[ ! -e "${HOUSE}" ]] || die "${HOUSE} is not the expected version; move it away"
  log "downloading the ${WORLD} (up to 0.2 GB, once)"
  rm -rf "${HOUSE}.part"
  git init -q "${HOUSE}.part"
  git -C "${HOUSE}.part" fetch -q --depth 1 "${HOUSE_URL}" "${HOUSE_COMMIT}"
  git -C "${HOUSE}.part" -c advice.detachedHead=false checkout -q FETCH_HEAD
  mv "${HOUSE}.part" "${HOUSE}"
fi
read -r -a start_pose <<<"${START:+--start ${START}}"
read -r -a box <<<"${BOX:+--box ${BOX}}"
python "${ROOT}/scripts/make_house_world.py" "${HOUSE}" --world "${WORLD}" \
  "${start_pose[@]}" "${box[@]}" >/dev/null

log "building the ROS 2 packages"
python -m colcon --log-base "${WORKSPACE}/log" build --base-paths "${ROOT}/ros2" \
  --build-base "${WORKSPACE}/build" --install-base "${WORKSPACE}/install" \
  --packages-up-to vla_ros2 \
  >"${LOGS}/build.log" 2>&1 || {
  tail -n 20 "${LOGS}/build.log" >&2
  die "the build failed; see ${LOGS}/build.log"
}
# shellcheck disable=SC1091
source "${WORKSPACE}/install/setup.bash"

# --- Start everything; stop everything on the way out ---
names=() pids=() navigator=""

start() { # <name> <command...>
  local name=$1
  shift
  "$@" </dev/null >"${LOGS}/${name}.log" 2>&1 &
  names+=("${name}")
  pids+=("$!")
}

start_nav2() { # <executable> <package> [ROS arguments...]
  local name=$1 package=$2
  shift 2
  start "${name}" "/opt/ros/jazzy/lib/${package}/${name}" \
    --ros-args --params-file "${NAV2_CONFIG}" "$@"
}

cleanup() {
  local pid
  trap '' INT TERM
  log "stopping"
  for pid in ${navigator} "${pids[@]}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  for _ in {1..50}; do
    kill -0 "${pids[@]}" 2>/dev/null || break
    sleep 0.2
  done
  for pid in "${pids[@]}"; do
    kill -KILL "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

check() { # fail when a process has ended
  local i
  for i in "${!pids[@]}"; do
    kill -0 "${pids[i]}" 2>/dev/null && continue
    tail -n 20 "${LOGS}/${names[i]}.log" >&2
    die "the ${names[i]} stopped; see ${LOGS}/${names[i]}.log"
  done
}

log "starting (logs in ${LOGS})"
# Keeps this Gazebo apart from others on the machine.
export GZ_PARTITION="vla_house_$$"
export GZ_SIM_RESOURCE_PATH="${HOUSE}/models"
start simulator gz sim -s -r --headless-rendering "${HOUSE}/house.sdf"
start bridge "/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge" \
  "/house/camera@sensor_msgs/msg/Image[gz.msgs.Image" \
  "/house/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry" \
  "/house/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan" \
  "/house/floor_scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan" \
  "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock" \
  "/house/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V" \
  "/house/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  --ros-args -r /house/tf:=/tf
# Not `ros2 run`: a signal must reach the node itself.
start node "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_runtime_node" \
  --ros-args --params-file "${CONFIG}"
start controller "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_controller_bridge_node" \
  --ros-args --params-file "${CONFIG}"
start detour "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_detour_node" \
  --ros-args --params-file "${CONFIG}"
start_nav2 planner_server nav2_planner
start_nav2 controller_server nav2_controller -r cmd_vel:=/house/cmd_vel_nav
start_nav2 bt_navigator nav2_bt_navigator
start_nav2 lifecycle_manager nav2_lifecycle_manager -r __node:=lifecycle_manager
start obstacle_stop "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_obstacle_stop_node" \
  --ros-args --params-file "${CONFIG}"
start arrival "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_arrival_node" \
  --ros-args --params-file "${CONFIG}"
start search "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_goal_search_node" \
  --ros-args --params-file "${CONFIG}"
python - "${goals[@]}" >"${LOGS}/goals.yaml" <<'PY'
import json
import sys

print(json.dumps({"vla_task_sequencer_node": {"ros__parameters": {"steps": sys.argv[1:]}}}))
PY
start sequencer "${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_task_sequencer_node" \
  --ros-args --params-file "${CONFIG}" --params-file "${LOGS}/goals.yaml"

log "loading the models (the first time also downloading them, 1.6 GB); then the robot drives, 15 to 40 s for each goal"
python "${ROOT}/scripts/navigate_house.py" "${goals[@]}" --world "${WORLD}" "$@" >"${LOGS}/navigator.log" 2>&1 &
navigator=$!
while kill -0 "${navigator}" 2>/dev/null; do
  check
  sleep 0.5
done
wait "${navigator}" || {
  tail -n 20 "${LOGS}/navigator.log" >&2
  die "the run failed; see ${LOGS}/navigator.log"
}

result="$(grep '^{"goals"' "${LOGS}/navigator.log" | tail -n 1)"
printf '%s\n' "${result}"
case "${result}" in
  *"\"arrived\": ${#goals[@]},"*) log "the robot reached every goal and stopped" ;;
  *) log "the robot did not reach every goal; that happens, so try again or other goals" ;;
esac
