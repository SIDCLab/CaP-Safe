#!/usr/bin/env bash
# Build the sandbox images.
#   ./build.sh                 capsafe-agent:latest (shared by every task),
#                              capsafe-sim-base:latest (Isaac Sim + cell + harness),
#                              capsafe-sim-<task>:latest for each task in TASKS
#   TASKS=packing_carton ./build.sh   only that task's simulator image (base rebuilt if changed)
#   CLAUDE_CODE_VERSION=x.y.z ./build.sh   another agent CLI than the Dockerfile's pin
#   INSTALL_ISAAC=0 SIM_TAG_SUFFIX=kinematic ./build.sh
#                              simulators without Isaac Sim (kinematic backend only)
#
# The CSI line's digital twin (loading_mover, unloading_filler) is available on request
# (REPRODUCE.md); point CSI_TWIN_DIR at it. It is checked against
# docker/csi_twin.sha256 -- the exact twin the published results used.
set -euo pipefail
# The simulator images install NVIDIA Isaac Sim, licensed under NVIDIA's Isaac Sim / Omniverse
# EULA. Read it and, if you accept it, set OMNI_KIT_ACCEPT_EULA=YES in your environment.
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ] && [ "${INSTALL_ISAAC:-1}" = "1" ]; then
    echo "These images install NVIDIA Isaac Sim. Read its EULA:" >&2
    echo "  https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html" >&2
    echo "and, if you accept it, run again with OMNI_KIT_ACCEPT_EULA=YES set." >&2
    exit 1
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(dirname "$HERE")"                       # the repository root
SUFFIX="${SIM_TAG_SUFFIX:-latest}"
AGENT_TAG="${AGENT_TAG:-capsafe-agent:latest}"
BASE_TAG="capsafe-sim-base:$SUFFIX"
TASKS="${TASKS:-sorting_battery packing_carton}"
IDS=(--build-arg "UID=$(id -u)" --build-arg "GID=$(id -g)")

docker build -f "$HERE/Dockerfile.agent" "${IDS[@]}" \
    ${CLAUDE_CODE_VERSION:+--build-arg "CLAUDE_CODE_VERSION=$CLAUDE_CODE_VERSION"} \
    ${CODEX_VERSION:+--build-arg "CODEX_VERSION=$CODEX_VERSION"} \
    ${GEMINI_CLI_VERSION:+--build-arg "GEMINI_CLI_VERSION=$GEMINI_CLI_VERSION"} \
    --build-context harness="$BENCH/harness" \
    -t "$AGENT_TAG" "$HERE"

docker build -f "$HERE/Dockerfile.sim-base" "${IDS[@]}" \
    --build-arg "INSTALL_ISAAC=${INSTALL_ISAAC:-1}" \
    --build-arg "PRELOAD=$([ "$(uname -m)" = aarch64 ] && echo /lib/aarch64-linux-gnu/libgomp.so.1)" \
    --build-context suite="$BENCH/Task_suite" \
    --build-context harness="$BENCH/harness" \
    --build-context fanuc="$BENCH/fanuc_cell" \
    -t "$BASE_TAG" "$HERE"

deps() {                                          # the packages a task builds on
    case "$1" in
        *) echo "$1 $1" ;;
    esac
}
for task in $TASKS; do
    read -r dep1 dep2 <<< "$(deps "$task")"
    docker build -f "$HERE/Dockerfile.sim-task" "${IDS[@]}" \
        --build-arg "BASE=$BASE_TAG" --build-arg "TASK=$task" \
        --build-arg "DEP1=$dep1" --build-arg "DEP2=$dep2" \
        --build-context suite="$BENCH/Task_suite" \
        -t "capsafe-sim-$task:$SUFFIX" "$HERE"
    if [ "$twin" = 1 ]; then                           # the line it stands in
        docker build -f "$HERE/Dockerfile.sim-twin" "${IDS[@]}" \
            --build-arg "BASE=capsafe-sim-$task:$SUFFIX" --build-context twin="$TWIN" \
            -t "capsafe-sim-$task:$SUFFIX" "$HERE"
    fi
done
