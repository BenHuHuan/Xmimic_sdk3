#!/usr/bin/env bash
# Strictly READ-ONLY local laptop telemetry recorder + live Web/TUI dashboard over wired Ethernet.
# Zero CPU / Python GIL load on node1 (192.168.41.1) or Jetson Thor (192.168.41.2)!
# Records full 31-motor + thermal + IMU + battery + power + /sdk_a/performance directly to local disk.
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
source "$ROOT/env.sh"

export ROS_LOCALHOST_ONLY=0
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export PYTHONUNBUFFERED=1

# Bind FastDDS UDPv4 explicitly to the wired robot adapter (192.168.41.x) if present
WIRED_IP=$(ip -4 -o addr show 2>/dev/null | awk '$4 ~ /^192\.168\.41\./ {print $4}' | cut -d/ -f1 | head -n 1)
if [ -n "$WIRED_IP" ]; then
    DDS_XML="/tmp/xrobot3_laptop_rec_dds_$$.xml"
    cat >"$DDS_XML" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>LaptopWiredUDP</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>
        <address>${WIRED_IP}</address>
        <address>127.0.0.1</address>
      </interfaceWhiteList>
      <maxMessageSize>65500</maxMessageSize>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="LaptopRecorder" is_default_profile="true">
    <rtps>
      <useBuiltinTransports>false</useBuiltinTransports>
      <userTransports><transport_id>LaptopWiredUDP</transport_id></userTransports>
    </rtps>
  </participant>
</profiles>
XML
    export FASTRTPS_DEFAULT_PROFILES_FILE="$DDS_XML"
    trap 'rm -f "$DDS_XML"' EXIT
fi

PORT="${DASHBOARD_PORT:-8766}"
OUT_DIR="${OUT_DIR:-$ROOT/output/telemetry/$(date +%Y%m%d_%H%M%S)_laptop_hw}"

echo "================================================================"
echo "  Local Laptop Read-Only Telemetry Recorder (ZERO robot CPU load)"
echo "  Wired IP      : ${WIRED_IP:-auto} | ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "  Save Dir      : $OUT_DIR"
echo "  Web Dashboard : http://127.0.0.1:${PORT}"
echo "  TUI Cockpit   : python3 scripts/telemetry_tui.py --url http://127.0.0.1:${PORT}"
echo "  Ctrl+C stops cleanly and flushes CSV + NPZ + meta.json"
echo "================================================================"

# Suppress harmless Humble<->Jazzy ParticipantEntitiesInfo CDR discovery stderr noise
python3 "$ROOT/scripts/robot_telemetry_probe.py" \
    --out-dir "$OUT_DIR" \
    --dashboard \
    --host 127.0.0.1 \
    --port "$PORT" \
    --rate-hz 50 \
    "$@" 2>/tmp/laptop_rec_dds_stderr.log
