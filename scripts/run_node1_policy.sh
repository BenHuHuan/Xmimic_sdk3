#!/usr/bin/env bash
# Launch non-ScaleBFM hardware policies (SDK-A / WALK=MULTIAMP / DEXAMP / FIX / ZERO / PASSIVE / STOP)
# on node1 (192.168.41.1, Intel Core Ultra 7 155H, PREEMPT_RT):
#   - Strictly EXCLUDES ScaleBFM (which belongs ONLY on Jetson AGX Thor 192.168.41.2 Blackwell GPU).
#   - Pins to non-isolated spare cores 12-19 so it NEVER contends with RT-99 body_control (CPUs 6-9)
#     or PICO bridge (CPUs 1-4).
#   - Isolates `xrobot3>` terminal prompt via TG_CONSOLE_FD=3 so ROS logs never corrupt typing.
#   - Built-in DualHostGuard aborts safely if Thor is already publishing /leg/cmd_ctrl on ROS_DOMAIN_ID=0.
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)

if [ -f /home/ubuntu/xos/setup.bash ]; then
    source /home/ubuntu/xos/setup.bash
elif [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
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
export XMIGCS_DASHBOARD="0"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Keep strictly off RT-99 body_control (6-9) and PICO bridge (1-4)
NODE1_CPUS="${NODE1_CPUS:-12-19}"

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/output/terminal_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/node1_policy_${TS}_$$.log"

echo "[node1 Policy] ROOT=$ROOT"
echo "[node1 Policy] CONFIG=$XMIGCS_CONFIG (SDK-A / WALK / DEXAMP; ScaleBFM strictly blocked on node1)"
echo "[node1 Policy] POWER_LIMIT=${XMIGCS_POWER_LIMIT}W | ROS_DOMAIN_ID=$ROS_DOMAIN_ID | CPUs=$NODE1_CPUS"
echo "[node1 Policy] Runtime log: $LOG_FILE"

exec 3>&1
export TG_CONSOLE_FD=3

cd "$ROOT/sdk"
set +e
if [ "$NODE1_CPUS" != "auto" ] && [ -n "$NODE1_CPUS" ]; then
    taskset -c "$NODE1_CPUS" python3 rl_control_node.py "$@" >>"$LOG_FILE" 2>&1
else
    python3 rl_control_node.py "$@" >>"$LOG_FILE" 2>&1
fi
PY_RC=$?
set -e
if [ "$PY_RC" -ne 0 ]; then
    echo "[node1 Policy] ERROR: rl_control_node.py exited with code $PY_RC. Tail of $LOG_FILE:" >&3
    tail -n 15 "$LOG_FILE" >&3 2>/dev/null || true
fi
exit "$PY_RC"
