#!/usr/bin/env bash
# One-command PICO 4 Ultra onboard teleop launcher for node1 (192.168.41.1, Ubuntu x86_64).
#   - Starts XRoboToolkit RoboticsServiceProcess pinned to isolated P-cores 10,11
#   - Starts pico_to_thor_udp.py pinned to isolated 4.8 GHz P-cores 1-4 -> Thor (192.168.41.2:9765)
#   - Prints the live Wi-Fi hotspot IP (wlp6s0) for PICO App connection
#   - Ctrl+C cleanly stops both processes (body_control on cores 6-9 is NEVER touched)
set -e

ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
SVC_DIR="$HOME/XRoboToolkit/pc_service/opt/apps/roboticsservice"
THOR_IP="${THOR_IP:-192.168.41.2}"
THOR_PORT="${THOR_PORT:-9765}"
TELEOP_HZ="${TELEOP_HZ:-120}"
SVC_LOG="/tmp/xrt_pc_service.log"

WIFI_IP=$(ip -4 -o addr show wlp6s0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1)
WIFI_SSID=$(nmcli -t -f ACTIVE,SSID dev wifi 2>/dev/null | awk -F: '$1=="yes"{print $2; exit}')

echo "================================================================"
echo "  ScaleBFM Onboard PICO Teleop (node1 -> Thor)"
echo "  PICO App 连接 IP : ${WIFI_IP:-未连Wi-Fi (请先连热点)}  (Wi-Fi: ${WIFI_SSID:-N/A})"
echo "  PICO App 必检项  : 勾选 Send，务必【取消勾选】Switch w/ A Button（否则会与右手 A 键切入冲突）"
echo "  推流目标 (Thor)  : ${THOR_IP}:${THOR_PORT} @ ${TELEOP_HZ} Hz (0.10ms 内网千兆)"
echo "  CPU 隔离分配     : PC Service=[10,11], SDK/UDP=[1-4], body_control=[6-9] 不受影响"
echo "  服务日志         : ${SVC_LOG}"
echo "  按 Ctrl+C 一键同时停止全部 PICO 服务"
echo "================================================================"

if [ ! -x "$SVC_DIR/RoboticsServiceProcess" ]; then
    echo "ERROR: RoboticsServiceProcess not found at $SVC_DIR/RoboticsServiceProcess" >&2
    exit 1
fi

# Clean up any stale PICO service / bridge from previous runs (bracket prevents self-match)
pkill -TERM -f "[p]ico_to_thor_udp.py" 2>/dev/null || true
pkill -TERM -f "[R]oboticsServiceProcess" 2>/dev/null || true
sleep 0.3

SVC_PID=""
cleanup() {
    trap '' INT TERM EXIT
    echo ""
    echo "[start_pico] Stopping PICO UDP bridge and RoboticsServiceProcess..."
    if [ -n "${SVC_PID:-}" ] && kill -0 "$SVC_PID" 2>/dev/null; then
        kill -TERM "$SVC_PID" 2>/dev/null || true
        sleep 0.4
        kill -KILL "$SVC_PID" 2>/dev/null || true
    fi
    pkill -TERM -f "[R]oboticsServiceProcess" 2>/dev/null || true
    echo "[start_pico] All PICO services stopped cleanly."
}
trap cleanup INT TERM EXIT

# 1. Launch RoboticsServiceProcess headless on isolated P-cores 10,11
(
    export LD_LIBRARY_PATH="$SVC_DIR:$SVC_DIR/lib:$SVC_DIR/SDK/x64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export QT_PLUGIN_PATH="$SVC_DIR/plugins/${QT_PLUGIN_PATH:+:$QT_PLUGIN_PATH}"
    export QT_QML_PATH="$SVC_DIR/qml/${QT_QML_PATH:+:$QT_QML_PATH}"
    export QT_QPA_PLATFORM=offscreen
    cd "$SVC_DIR"
    exec taskset -c 10,11 "$SVC_DIR/RoboticsServiceProcess"
) >"$SVC_LOG" 2>&1 &
SVC_PID=$!

sleep 1.2
if ! kill -0 "$SVC_PID" 2>/dev/null; then
    echo "ERROR: RoboticsServiceProcess exited immediately! Last 20 lines of $SVC_LOG:" >&2
    tail -n 20 "$SVC_LOG" >&2 || true
    exit 1
fi
echo "[start_pico] RoboticsServiceProcess UP (PID=$SVC_PID, CPUs=10,11)"

# 2. Launch CPU-pinned UDP sender in foreground on isolated 4.8 GHz P-cores 1-4
python3 "$ROOT/scripts/pico_to_thor_udp.py" \
    --source sdk \
    --target-ip "$THOR_IP" \
    --port "$THOR_PORT" \
    --hz "$TELEOP_HZ" \
    --cores 1-4 \
    "$@"
