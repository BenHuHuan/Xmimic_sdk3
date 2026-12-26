#!/usr/bin/env bash
# Launch ScaleBFM onboard Jetson AGX Thor (192.168.41.2) pinned to quiet CPU cores 6-8,10-12.
#   - Isolates console prompt (`xrobot3>`) via TG_CONSOLE_FD=3 so ROS/freq logs NEVER corrupt typing.
#   - Hardware default: zero-overhead out-of-process telemetry (`XMIGCS_TELEMETRY_MODE=outproc`):
#       * 50 Hz control process runs ZERO in-process ROS telemetry subscriptions and ZERO web UI;
#         emits a ~15 us non-blocking binary UDP sidecar packet (127.0.0.1:9770) per tick with
#         exact controller timestamps, 29-DoF commands, power-limit stats & full PICO 14-link poses.
#       * Isolated headless blackbox process on spare CPU 4 merges ROS 2 sensors + sidecar packets
#         tick-locked (<0.5 ms skew) with crash-safe 5 s NPZ chunking to:
#           ~/Xmimic_sdk3/output/telemetry/<timestamp>_thor_hw/{synced_summary.csv,synced_telemetry.npz,meta.json}
#   - Interactive web dashboard is OFF by default on hardware; pass `--dashboard` (opt-in) to serve
#     it from the isolated CPU-4 blackbox process without touching the 50 Hz control GIL!
#   - CLI flags:
#       --dashboard                Enable optional read-only web UI on isolated CPU-4 recorder
#       --dashboard-port <PORT>    Web UI port (default 8766)
#       --no-record                Disable local CPU-4 blackbox process
#       --telemetry-target <H:P>   Forward 50 Hz control+PICO sidecar UDP to a remote host (e.g. laptop)
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)

# Dual-host safety guard: ScaleBFM real hardware MUST run on Jetson AGX Thor (or GPU host),
# NEVER on CPU-only x86_64 node1 where ~11 ms CPU Transformer inference starves RT-99 body_control.
ARCH=$(uname -m)
if [ "${XMIGCS_ALLOW_CPU_SCALEBFM:-0}" != "1" ] && ! command -v nvidia-smi >/dev/null 2>&1 && [ ! -e /dev/nvhost-gpu ]; then
    echo "[HostGuard] ERROR: Refusing to launch ScaleBFM on CPU-only host (arch=${ARCH}, no NVIDIA GPU)!" >&2
    echo "[HostGuard]   - Run ScaleBFM on Jetson AGX Thor (192.168.41.2): ssh -t nvidia@192.168.41.2 '~/start_scalebfm.sh'" >&2
    echo "[HostGuard]   - For non-BFM policies on node1 (SDK-A / WALK / DEXAMP): ~/start_policy.sh" >&2
    exit 2
fi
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
            shift 2
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
if [ "${XMIGCS_FASTDDS_UNICAST:-0}" = "1" ] && [ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" ] && [ -f "$ROOT/sdk/config/fastdds_xrobot3_unicast.xml" ]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/sdk/config/fastdds_xrobot3_unicast.xml"
    export FASTDDS_DEFAULT_PROFILES_FILE="$ROOT/sdk/config/fastdds_xrobot3_unicast.xml"
fi
export XMIGCS_CONFIG="${XMIGCS_CONFIG:-$ROOT/sdk/config/scalebfm_thor_onboard.yaml}"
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
# Leave CPU affinity unpinned by default so Linux schedules our low-CPU 50 Hz thread onto
# whichever Thor core is idle (vendor nav/patrol/SLAM processes saturate cores 7/8/10/11).
# Set THOR_CPUS="6-8,10-12" to override manually if desired.
THOR_CPUS="${THOR_CPUS:-auto}"

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/output/terminal_logs"
REC_DIR="$ROOT/output/telemetry/${TS}_thor_hw"
mkdir -p "$LOG_DIR" "$REC_DIR"
LOG_FILE="$LOG_DIR/thor_${TS}_$$.log"
REC_LOG="$LOG_DIR/thor_rec_${TS}_$$.log"

echo "[Thor ScaleBFM] ROOT=$ROOT"
echo "[Thor ScaleBFM] CONFIG=$XMIGCS_CONFIG | POWER_LIMIT=${XMIGCS_POWER_LIMIT}W | ROS_DOMAIN_ID=$ROS_DOMAIN_ID | CPUs=$THOR_CPUS"
echo "[Thor ScaleBFM] Runtime log    : $LOG_FILE"
if [ "$SILENT_RECORD" != "0" ]; then
    if [ "$DASHBOARD_OPT" = "1" ]; then
        echo "[Thor ScaleBFM] Blackbox + UI  : $REC_DIR (isolated proc nice +10, sidecar :$SIDECAR_PORT, Web UI :$DASHBOARD_PORT)"
    else
        echo "[Thor ScaleBFM] Silent blackbox: $REC_DIR (isolated proc nice +10, sidecar :$SIDECAR_PORT, Web UI OFF, zero GIL impact)"
    fi
else
    echo "[Thor ScaleBFM] Blackbox       : OFF (--no-record) | sidecar TX -> $SIDECAR_TARGET"
fi

# Start isolated read-only blackbox recorder in a SEPARATE OS process (lower priority, zero control GIL impact)
REC_PID=""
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

cleanup() {
    trap '' EXIT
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
        echo "[Thor ScaleBFM] Blackbox flight data saved -> $REC_DIR" >&3 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Preserve clean interactive console on fd 3; route ROS/Python stdout+stderr to log file
exec 3>&1
export TG_CONSOLE_FD=3

cd "$ROOT/sdk"
set +e
if [ "$THOR_CPUS" != "auto" ] && [ -n "$THOR_CPUS" ]; then
    taskset -c "$THOR_CPUS" python3 rl_control_node.py "${PASS_ARGS[@]}" >>"$LOG_FILE" 2>&1
else
    python3 rl_control_node.py "${PASS_ARGS[@]}" >>"$LOG_FILE" 2>&1
fi
PY_RC=$?
set -e
if [ "$PY_RC" -ne 0 ]; then
    echo "[Thor ScaleBFM] ERROR: rl_control_node.py exited with code $PY_RC. Tail of $LOG_FILE:" >&3
    tail -n 15 "$LOG_FILE" >&3 2>/dev/null || true
fi
exit "$PY_RC"
