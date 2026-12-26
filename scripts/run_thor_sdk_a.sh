#!/usr/bin/env bash
# Launch hardware-aligned 4-component SDK-A (SDK-A v3 54k + SafeFall 2500 + B+ S20 + GroundBridge V6_HW_SWA130_160)
# directly on Jetson AGX Thor (192.168.41.2) for lower end-to-end latency than node1 CPU.
#   - Uses sdk/config/sdk_a_hardware.yaml (SDK-A / WALK=MULTIAMP / DEXAMP / FIX / ZERO / PASSIVE / STOP).
#   - ONLY SDK-A has zero auto-STOP / tilt-cutoff / kneel-cutoff protection; proportional torque (0.95x)
#     and power limit (3000W @ 0.12 ohm + branch current limits) stay active to prevent breaker trips.
#   - Isolates `xrobot3>` terminal prompt via TG_CONSOLE_FD=3 so ROS logs never corrupt typing.
#   - Out-of-process telemetry blackbox (`XMIGCS_TELEMETRY_MODE=outproc`, nice +10) records to:
#       ~/Xmimic_sdk3/output/telemetry/<timestamp>_thor_sdka_hw/
#   - Built-in DualHostGuard aborts safely if node1 is already publishing /leg/cmd_ctrl on ROS_DOMAIN_ID=0.
#   - CLI flags:
#       --dashboard                Enable optional read-only web UI on isolated recorder process
#       --dashboard-port <PORT>    Web UI port (default 8766)
#       --no-record                Disable local blackbox recorder process
#       --telemetry-target <H:P>   Forward 50 Hz control sidecar UDP to a remote host (disables local recorder unless local)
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

DASHBOARD_OPT=0
DASHBOARD_PORT="${DASHBOARD_PORT:-8766}"
SILENT_RECORD="${THOR_SILENT_RECORD:-1}"
SIDECAR_TARGET="${XMIGCS_TELEMETRY_SIDECAR:-127.0.0.1:9770}"
SIDECAR_PORT="${SIDECAR_PORT:-9770}"
CUSTOM_TARGET=0
PASS_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --dashboard)
            DASHBOARD_OPT=1
            shift
            ;;
        --dashboard-port)
            DASHBOARD_PORT="${2:?--dashboard-port requires a port number}"
            shift 2
            ;;
        --no-record)
            SILENT_RECORD=0
            shift
            ;;
        --telemetry-target)
            SIDECAR_TARGET="${2:?--telemetry-target requires host:port}"
            CUSTOM_TARGET=1
            shift 2
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

# Avoid spawning an idle local recorder if sidecar UDP is forwarded to a remote host
if [ "$CUSTOM_TARGET" = "1" ] && [[ "$SIDECAR_TARGET" != 127.0.0.1:* ]] && [[ "$SIDECAR_TARGET" != localhost:* ]]; then
    SILENT_RECORD=0
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
if [ "${XMIGCS_FASTDDS_UNICAST:-0}" = "1" ] && [ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" ] && [ -f "$ROOT/sdk/config/fastdds_xrobot3_unicast.xml" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/sdk/config/fastdds_xrobot3_unicast.xml"
    export FASTDDS_DEFAULT_PROFILES_FILE="$ROOT/sdk/config/fastdds_xrobot3_unicast.xml"
fi
export XMIGCS_CONFIG="${XMIGCS_CONFIG:-$ROOT/sdk/config/sdk_a_hardware.yaml}"
export XMIGCS_POWER_LIMIT="${XMIGCS_POWER_LIMIT:-3000}"
export XMIGCS_TELEMETRY_MODE="outproc"
export XMIGCS_TELEMETRY_RECORD="0"
export XMIGCS_TELEMETRY_SIDECAR="$SIDECAR_TARGET"
export XMIGCS_DASHBOARD="0"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
THOR_CPUS="${THOR_CPUS:-auto}"

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/output/terminal_logs"
REC_DIR="$ROOT/output/telemetry/${TS}_thor_sdka_hw"
mkdir -p "$LOG_DIR"
if [ "$SILENT_RECORD" != "0" ]; then
    mkdir -p "$REC_DIR"
fi
LOG_FILE="$LOG_DIR/thor_sdka_${TS}_$$.log"
REC_LOG="$LOG_DIR/thor_sdka_rec_${TS}_$$.log"

echo "[Thor SDK-A 4-Comp] ROOT=$ROOT"
echo "[Thor SDK-A 4-Comp] CONFIG=$XMIGCS_CONFIG | POWER_LIMIT=${XMIGCS_POWER_LIMIT}W | ROS_DOMAIN_ID=$ROS_DOMAIN_ID | CPUs=$THOR_CPUS"
echo "[Thor SDK-A 4-Comp] Runtime log    : $LOG_FILE"
if [ "$SILENT_RECORD" != "0" ]; then
    if [ "$DASHBOARD_OPT" = "1" ]; then
        echo "[Thor SDK-A 4-Comp] Blackbox + UI  : $REC_DIR (isolated proc nice +10, sidecar :$SIDECAR_PORT, Web UI :$DASHBOARD_PORT)"
    else
        echo "[Thor SDK-A 4-Comp] Silent blackbox: $REC_DIR (isolated proc nice +10, sidecar :$SIDECAR_PORT, Web UI OFF, zero GIL impact)"
    fi
else
    echo "[Thor SDK-A 4-Comp] Blackbox       : OFF | sidecar TX -> $SIDECAR_TARGET"
fi

REC_PID=""
CTRL_PID=""
if [ "$SILENT_RECORD" != "0" ]; then
    PROBE_ARGS=(
        --out-dir "$REC_DIR"
        --duration 0
        --rate-hz 50
        --sidecar-port "$SIDECAR_PORT"
        --chunk-frames 250
    )
    if [ "$DASHBOARD_OPT" = "1" ]; then
        PROBE_ARGS+=(--dashboard --host 0.0.0.0 --port "$DASHBOARD_PORT")
    fi
    (
        export PYTHONPATH="$ROOT/sdk${PYTHONPATH:+:$PYTHONPATH}"
        exec nice -n 10 python3 "$ROOT/scripts/robot_telemetry_probe.py" "${PROBE_ARGS[@]}"
    ) >"$REC_LOG" 2>&1 &
    REC_PID=$!
fi

forward_signal() {
    if [ -n "${CTRL_PID:-}" ] && kill -0 "$CTRL_PID" 2>/dev/null; then
        kill -INT "$CTRL_PID" 2>/dev/null || true
    fi
}
trap forward_signal TERM HUP

cleanup() {
    trap '' EXIT TERM HUP
    if [ -n "${CTRL_PID:-}" ] && kill -0 "$CTRL_PID" 2>/dev/null; then
        kill -INT "$CTRL_PID" 2>/dev/null || true
        wait "$CTRL_PID" 2>/dev/null || true
    fi
    if [ -n "${REC_PID:-}" ] && kill -0 "$REC_PID" 2>/dev/null; then
        kill -INT "$REC_PID" 2>/dev/null || true
        for _ in $(seq 1 48); do
            kill -0 "$REC_PID" 2>/dev/null || break
            sleep 0.25
        done
        kill -TERM "$REC_PID" 2>/dev/null || true
        wait "$REC_PID" 2>/dev/null || true
    fi
    echo "" >&3 2>/dev/null || true
    if [ "$SILENT_RECORD" != "0" ]; then
        echo "[Thor SDK-A 4-Comp] Blackbox flight data saved -> $REC_DIR" >&3 2>/dev/null || true
    fi
}
trap cleanup EXIT

exec 3>&1
exec 4<&0
export TG_CONSOLE_FD=3

cd "$ROOT/sdk"
set +e
if [ "$THOR_CPUS" != "auto" ] && [ -n "$THOR_CPUS" ]; then
    taskset -c "$THOR_CPUS" python3 rl_control_node.py "${PASS_ARGS[@]}" <&4 >>"$LOG_FILE" 2>&1 &
else
    python3 rl_control_node.py "${PASS_ARGS[@]}" <&4 >>"$LOG_FILE" 2>&1 &
fi
CTRL_PID=$!
wait "$CTRL_PID"
PY_RC=$?
CTRL_PID=""
set -e
if [ "$PY_RC" -ne 0 ]; then
    echo "[Thor SDK-A 4-Comp] ERROR: rl_control_node.py exited with code $PY_RC. Tail of $LOG_FILE:" >&3
    tail -n 15 "$LOG_FILE" >&3 2>/dev/null || true
fi
exit "$PY_RC"
