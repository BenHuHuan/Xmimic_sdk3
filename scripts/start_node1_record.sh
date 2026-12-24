#!/usr/bin/env bash
# Strictly READ-ONLY onboard telemetry recorder + Wi-Fi dashboard on node1 (192.168.41.1).
# Pinned strictly to non-isolated E-cores 12-19:
#   - ZERO overlap with body_control (isolated P-cores 6-9)
#   - ZERO overlap with PICO UDP bridge (isolated P-cores 1-4) & PC Service (10-11)
#   - ZERO CPU / GIL load on Jetson Thor (192.168.41.2)
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
if [ -f /home/ubuntu/xos/setup.bash ]; then
    source /home/ubuntu/xos/setup.bash
elif [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
fi
if [ -f /opt/humanoid/install/setup.bash ]; then
    source /opt/humanoid/install/setup.bash
fi

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export PYTHONPATH="$ROOT/sdk${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

WIFI_IP=$(ip -4 -o addr show wlp6s0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1)
PORT="${DASHBOARD_PORT:-8766}"
OUT_DIR="${OUT_DIR:-$HOME/telemetry/$(date +%Y%m%d_%H%M%S)_onboard}"

echo "================================================================"
echo "  Onboard Read-Only Telemetry Recorder (node1 E-cores 12-19)"
echo "  Save Dir      : $OUT_DIR"
echo "  Wi-Fi Web UI  : http://${WIFI_IP:-172.20.10.3}:${PORT}"
echo "  Wi-Fi TUI     : python3 scripts/telemetry_tui.py --url http://${WIFI_IP:-172.20.10.3}:${PORT}"
echo "  Pull data     : scp -r ubuntu@${WIFI_IP:-172.20.10.3}:$OUT_DIR ./output/telemetry/"
echo "  Ctrl+C stops cleanly and saves CSV + NPZ + meta.json"
echo "================================================================"

exec taskset -c 12-19 python3 "$ROOT/scripts/robot_telemetry_probe.py" \
    --out-dir "$OUT_DIR" \
    --dashboard \
    --host 0.0.0.0 \
    --port "$PORT" \
    --rate-hz 50 \
    "$@"
