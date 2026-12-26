#!/usr/bin/env bash
# Unified onboard shortcut for ScaleBFM (+ SDK-A 4-Comp) on Jetson AGX Thor (192.168.41.2):
# Keeps GPU HostGuard and delegates directly to `./xrobot3 run --target real --mode onboard --profile scalebfm_thor`
# so onboard shortcuts and `./xrobot3 remote --profile scalebfm_thor` share ONE single launch engine.
#
# Supported flags (forwarded straight to xrobot3):
#   --dashboard / --dashboard-port <PORT> / --no-record / --telemetry-target <H:P>
#   --power-limit <W|off> / --torque-limit-scale <S> / --dry-run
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

ARGS=(
    run --target real --mode onboard
    --profile scalebfm_thor
    --domain "${ROS_DOMAIN_ID:-0}"
    --power-limit "${XMIGCS_POWER_LIMIT:-3000}"
)
if [ "${THOR_SILENT_RECORD:-1}" = "0" ]; then
    ARGS+=(--no-record)
fi

exec "$ROOT/xrobot3" "${ARGS[@]}" "$@"
