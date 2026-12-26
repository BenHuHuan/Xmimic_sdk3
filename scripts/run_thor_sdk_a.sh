#!/usr/bin/env bash
# Unified onboard shortcut for low-latency 4-component SDK-A on Jetson AGX Thor (192.168.41.2):
# Delegates directly to `./xrobot3 run --target real --mode onboard --profile sdk_a` so
# onboard shortcuts and `./xrobot3 remote` share ONE single launch engine, 3000W power limit,
# 0.95x torque scale, DualHostGuard, and isolated nice +10 outproc blackbox recorder.
#
# Supported flags (forwarded straight to xrobot3):
#   --dashboard / --dashboard-port <PORT> / --no-record / --telemetry-target <H:P>
#   --power-limit <W|off> / --torque-limit-scale <S> / --dry-run
set -e
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)

ARGS=(
    run --target real --mode onboard
    --profile sdk_a
    --domain "${ROS_DOMAIN_ID:-0}"
    --power-limit "${XMIGCS_POWER_LIMIT:-3000}"
)
if [ "${THOR_SILENT_RECORD:-1}" = "0" ]; then
    ARGS+=(--no-record)
fi

exec "$ROOT/xrobot3" "${ARGS[@]}" "$@"
