#!/usr/bin/env bash
# Run a VLA model in the LIBERO simulator through ROS 2, without a robot or a GPU.
#
# Usage:
#   ./scripts/run_libero_demo.sh                              # libero_goal, task 2
#   ./scripts/run_libero_demo.sh --suite libero_object --task 4
#   MODEL=evo1 ./scripts/run_libero_demo.sh                   # another model, libero_object task 0
#
# Options are those of scripts/libero_ros2_bridge.py and replace the default task. The first run
# installs into .venv-libero and downloads the model and vla-server into models/ (several GB); later runs
# start directly.
#
# Environment:
#   MODEL=smolvla    or evo1, which is several times slower
#   CONTROL_HZ       simulator steps per second (smolvla: 1.5, evo1: 0.6); raise it if inference is
#                    fast enough
#   OPENVINO=1       encode the images on OpenVINO, which is faster (default for evo1; 0 turns it off)
#   VLA_SERVER=PATH  use this vla-server instead of the released one
#   VLA_ROS2_VENV    virtual environment (default: .venv-libero)
#
# Do not use `set -u` — sourcing ROS setup files references unset variables.

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VLA_ROS2_VENV:-${ROOT}/.venv-libero}"
WORKSPACE="${VENV_DIR}/ros2_ws"
MODELS="${ROOT}/models"
CONFIG="${ROOT}/ros2/vla_ros2/config"
LOGS="${ROOT}/log/libero_demo"
ROS_SETUP="/opt/ros/jazzy/setup.bash"
ADDRESS="tcp://127.0.0.1:5555"

VLA_CPP="vla.cpp-v1.0.0-linux-x86_64-cpu"
VLA_CPP_URL="https://github.com/VinRobotics/vla.cpp/releases/download/v1.0.0/${VLA_CPP}.tar.gz"
VLA_CPP_SHA256="088abc621d5df8e8ce9aa52cbce71535513945ac3ad263b161d5cdbfa59b0701"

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

# --- What differs between the models ---
MODEL="${MODEL:-smolvla}"
parameters=(--params-file "${CONFIG}/libero.example.yaml")
simulator_args=()
default_task=()
case "${MODEL}" in
  smolvla)
    MODEL_SIZE="1.1 GB"
    default_task=(--suite libero_goal --task 2)
    CONTROL_HZ="${CONTROL_HZ:-1.5}"
    OPENVINO="${OPENVINO:-0}"
    OPENVINO_CONFIG="${CONFIG}/libero_openvino.example.yaml"
    ;;
  evo1)
    MODEL_SIZE="1.6 GB"
    CONTROL_HZ="${CONTROL_HZ:-0.6}"
    OPENVINO="${OPENVINO:-1}"
    OPENVINO_CONFIG="${CONFIG}/libero_evo1_openvino.example.yaml"
    parameters+=(--params-file "${CONFIG}/libero_evo1.example.yaml")
    default_task=(--suite libero_object --task 0)
    simulator_args=(--binary-gripper)
    ;;
  *) die "MODEL must be smolvla or evo1, not ${MODEL}" ;;
esac
(($# > 0)) || set -- "${default_task[@]}"
GGUF="${MODELS}/${MODEL}-libero.gguf"

# --- What needs sudo is only checked ---
[[ -f "${ROS_SETUP}" ]] || die "ROS 2 Jazzy is missing; see ros2/WORKSPACE.md"
command -v python3.12 >/dev/null || die "python3.12 is missing (ROS 2 Jazzy uses it)"
missing=()
python3.12 -c "import ensurepip" 2>/dev/null || missing+=(python3-venv)
command -v cmake >/dev/null && command -v c++ >/dev/null || missing+=(cmake build-essential)
command -v curl >/dev/null || missing+=(curl)
libraries="$(PATH="${PATH}:/sbin:/usr/sbin" ldconfig -p)"
[[ "${libraries}" == *libzmq.so.5* ]] || missing+=(libzmq5)
[[ "${libraries}" == *libEGL.so.1* ]] || missing+=(libegl1)
[[ "${libraries}" == *libGL.so.1* ]] || missing+=(libgl1)
((${#missing[@]} == 0)) || die "install these first: sudo apt install ${missing[*]}"
if [[ -z "${VLA_SERVER}" && "$(uname -m)" != x86_64 ]]; then
  die "the released vla-server is for x86-64; set VLA_SERVER to one built on this machine"
fi

# --- Install and download what is not there yet ---
# shellcheck disable=SC1090
source "${ROS_SETUP}"
if [[ ! -d "${VENV_DIR}" ]]; then
  log "creating ${VENV_DIR}"
  # Without the system packages: some are too old for the simulator (coverage, matplotlib).
  python3.12 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
if ! python - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

try:
    [version(name) for name in ("vla_ros2", "hf-libero", "openvino", "gguf", "pyzmq")]
    [version(name) for name in ("catkin_pkg", "lark", "colcon-common-extensions")]
    ok = version("lerobot").startswith("0.5.") and version("empy") == "3.3.4"
except PackageNotFoundError:
    ok = False
sys.exit(not ok)
PY
then
  log "installing Python packages (several GB, once)"
  # The second line builds the ROS 2 packages; ROS 2 Jazzy needs empy 3.
  pip install -e "${ROOT}[vla-cpp-openvino]" "lerobot[libero]>=0.5.1,<0.6.0" \
    colcon-common-extensions "empy==3.3.4" catkin_pkg lark
fi

mkdir -p "${MODELS}" "${LOGS}"
rm -f "${LOGS}"/*.log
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

if [[ ! -f "${GGUF}" ]]; then
  log "downloading the model (${MODEL_SIZE}, once)"
  hf download "vrfai/${MODEL}-libero-gguf" "${MODEL}-libero.gguf" --local-dir "${MODELS}"
fi
if [[ -z "${VLA_SERVER}" ]]; then
  VLA_SERVER="${MODELS}/${VLA_CPP}/vla-server"
  if [[ ! -x "${VLA_SERVER}" ]]; then
    log "downloading vla-server"
    curl -fsSL -o "${MODELS}/${VLA_CPP}.tar.gz" "${VLA_CPP_URL}"
    sha256sum --quiet -c - <<<"${VLA_CPP_SHA256}  ${MODELS}/${VLA_CPP}.tar.gz" ||
      die "unexpected contents in ${MODELS}/${VLA_CPP}.tar.gz"
    tar -xzf "${MODELS}/${VLA_CPP}.tar.gz" -C "${MODELS}"
    rm "${MODELS}/${VLA_CPP}.tar.gz"
  fi
fi

# --- Start everything; stop everything on the way out ---
# The simulator gets the last core, the model the others.
cores="$(nproc)"
model_cpus=() simulator_cpus=()
threads="${cores}"
if ((cores >= 4)) && ((cores == $(nproc --all))); then
  threads=$((cores - 1))
  model_cpus=(taskset -c "0-$((cores - 2))")
  simulator_cpus=(taskset -c "$((cores - 1))")
fi

if [[ "${OPENVINO}" == 1 ]]; then
  sed -e "s|/path/to/${MODEL}-libero.gguf|${GGUF}|" \
    -e "s|\"vision_threads\": 3|\"vision_threads\": ${threads}|" \
    "${OPENVINO_CONFIG}" >"${LOGS}/openvino.yaml"
  parameters+=(--params-file "${LOGS}/openvino.yaml")
fi
parameters+=(-p "control_hz:=${CONTROL_HZ}")

server="" node="" simulator=""

stop() {
  local pid=$1
  [[ -n "${pid}" ]] || return 0
  kill -TERM "${pid}" 2>/dev/null || true
  # The node finishes its last inference first, so give it time.
  for _ in {1..100}; do
    kill -0 "${pid}" 2>/dev/null || break
    sleep 0.2
  done
  kill -KILL "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
}

cleanup() {
  trap '' INT TERM
  log "stopping"
  stop "${simulator}"
  stop "${node}"
  stop "${server}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

check() { # <name> <pid>: fail when it has ended
  kill -0 "$2" 2>/dev/null && return 0
  tail -n 20 "${LOGS}/$1.log" >&2
  die "the $1 stopped; see ${LOGS}/$1.log"
}

log "starting (logs in ${LOGS})"
VLA_N_THREADS="${threads}" "${model_cpus[@]}" "${VLA_SERVER}" --bind "${ADDRESS}" "${GGUF}" \
  >"${LOGS}/server.log" 2>&1 &
server=$!
until grep -q "bound to" "${LOGS}/server.log"; do
  check server "${server}"
  sleep 0.5
done

# Not `ros2 run`: a signal must reach the node itself.
"${WORKSPACE}/install/vla_ros2/lib/vla_ros2/vla_runtime_node" --ros-args "${parameters[@]}" \
  >"${LOGS}/node.log" 2>&1 &
node=$!

# LIBERO writes its installation path to ~/.libero, where another installation may have been first.
export LIBERO_CONFIG_PATH="${VENV_DIR}/libero"
# Without a terminal, LIBERO does not ask for a dataset folder.
MUJOCO_GL="${MUJOCO_GL:-egl}" "${simulator_cpus[@]}" \
  python "${ROOT}/scripts/libero_ros2_bridge.py" "${simulator_args[@]}" "$@" \
  </dev/null >"${LOGS}/simulator.log" 2>&1 &
simulator=$!
log "running ${MODEL} at ${CONTROL_HZ} steps per second; an episode takes a few minutes (Ctrl+C stops it)"
while kill -0 "${simulator}" 2>/dev/null; do
  check server "${server}"
  check node "${node}"
  sleep 0.5
done
status=0
wait "${simulator}" || status=$?
simulator=""
if ((status != 0)); then
  tail -n 20 "${LOGS}/simulator.log" >&2
  die "the simulator failed; see ${LOGS}/simulator.log"
fi

result="$(grep '^{"suite"' "${LOGS}/simulator.log" | tail -n 1)"
printf '%s\n' "${result}"
case "${result}" in
  *'"success": true'*) log "the robot completed the task" ;;
  *) log "the robot did not complete the task; that happens, so try again or another --task" ;;
esac
