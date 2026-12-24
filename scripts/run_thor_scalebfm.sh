#!/usr/bin/env bash
# Launch ScaleBFM onboard Jetson AGX Thor (192.168.41.2) pinned to quiet CPU cores 6-8,10-12.
#   - Isolates console prompt (`xrobot3>`) via TG_CONSOLE_FD=3 so ROS/freq logs NEVER corrupt typing.
#   - Disables in-process recorder (XMIGCS_TELEMETRY_RECORD=0) so the 50 Hz control GIL stays 100% free.
#   - Automatically spawns an isolated, headless, read-only blackbox recorder process on spare core 4
#     (separate OS process / separate GIL) so EVERY real-robot run is silently saved to:
#       ~/Xmimic_sdk3/output/telemetry/<timestamp>_thor_hw/{synced_summary.csv,synced_telemetry.npz,meta.json}
#   - Tip: run `sudo jetson_clocks` once after boot to lock Thor CPU/GPU clocks.
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
if [ -f /home/nvidia/xos/setup.bash ]; then
    source /home/nvidia/xos/setup.bash
elif [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
fi
if [ -f /opt/humanoid/install/setup.bash ]; then
    source /opt/humanoid/install/setup.bash
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export XMIGCS_CONFIG="${XMIGCS_CONFIG:-$ROOT/sdk/config/scalebfm_thor_onboard.yaml}"
export XMIGCS_POWER_LIMIT="${XMIGCS_POWER_LIMIT:-3000}"
export XMIGCS_TELEMETRY_RECORD="0"
export PYTHONUNBUFFERED=1

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/output/terminal_logs"
REC_DIR="$ROOT/output/telemetry/${TS}_thor_hw"
mkdir -p "$LOG_DIR" "$REC_DIR"
LOG_FILE="$LOG_DIR/thor_${TS}_$$.log"
REC_LOG="$LOG_DIR/thor_rec_${TS}_$$.log"

echo "[Thor ScaleBFM] ROOT=$ROOT"
echo "[Thor ScaleBFM] CONFIG=$XMIGCS_CONFIG | POWER_LIMIT=${XMIGCS_POWER_LIMIT}W | ROS_DOMAIN_ID=$ROS_DOMAIN_ID | CPUs=6-8,10-12"
echo "[Thor ScaleBFM] Runtime log    : $LOG_FILE"
echo "[Thor ScaleBFM] Silent blackbox: $REC_DIR (isolated process on CPU 4, zero GIL impact)"

# Start silent headless read-only blackbox recorder in a SEPARATE OS process on spare CPU 4
REC_PID=""
if [ "${THOR_SILENT_RECORD:-1}" != "0" ]; then
    (
        export PYTHONPATH="$ROOT/sdk${PYTHONPATH:+:$PYTHONPATH}"
        exec taskset -c 4 python3 "$ROOT/scripts/robot_telemetry_probe.py" \
            --out-dir "$REC_DIR" \
            --duration 0 \
            --rate-hz 50
    ) >"$REC_LOG" 2>&1 &
    REC_PID=$!
fi

cleanup() {
    trap '' EXIT
    if [ -n "${REC_PID:-}" ] && kill -0 "$REC_PID" 2>/dev/null; then
        kill -INT "$REC_PID" 2>/dev/null || true
        for _ in $(seq 1 32); do
            kill -0 "$REC_PID" 2>/dev/null || break
            sleep 0.25
        done
        kill -TERM "$REC_PID" 2>/dev/null || true
        wait "$REC_PID" 2>/dev/null || true
    fi
    echo "" >&3 2>/dev/null || true
    echo "[Thor ScaleBFM] Blackbox flight data saved -> $REC_DIR" >&3 2>/dev/null || true
}
trap cleanup EXIT

# Preserve clean interactive console on fd 3; route ROS/Python stdout+stderr to log file
exec 3>&1
export TG_CONSOLE_FD=3

cd "$ROOT/sdk"
taskset -c 6-8,10-12 python3 rl_control_node.py "$@" >>"$LOG_FILE" 2>&1
