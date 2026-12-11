#!/usr/bin/env bash
# Build native C++17 pybind11 `sptlib_python` wheel on Jetson AGX Thor / Orin (aarch64) or x86_64.
# Requires only: g++, python3-dev, pybind11-dev (all pre-installed on Jetson Thor Ubuntu 24.04).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC="$ROOT_DIR/sdk/common/sptlib_cpp/sptlib_python.cpp"
OUT_DIR="${1:-$ROOT_DIR/sdk/lib/24}"

ARCH="$(uname -m)"
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"
EXT_SUFFIX="$(python3-config --extension-suffix)"
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"

PYBIND_INC=""
if python3 -c "import pybind11" 2>/dev/null; then
  PYBIND_INC="$(python3 -c 'import pybind11; print(pybind11.get_include())')"
elif [ -d /usr/include/pybind11 ]; then
  PYBIND_INC="/usr/include"
else
  echo "ERROR: pybind11 headers not found. Install pybind11-dev or pip install pybind11." >&2
  exit 1
fi

BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

PKG_DIR="$BUILD_DIR/sptlib_python"
DIST_INFO="$BUILD_DIR/sptlib_python-0.1.0.dist-info"
mkdir -p "$PKG_DIR" "$DIST_INFO" "$OUT_DIR"

SO_OUT="$PKG_DIR/sptlib_python${EXT_SUFFIX}"
echo "[build_sptlib] Compiling $SRC -> $SO_OUT (arch=$ARCH, cp$PY_VER)"
g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden \
  -I"$PY_INC" -I"$PYBIND_INC" \
  "$SRC" -o "$SO_OUT"

cat > "$PKG_DIR/__init__.py" <<'EOF'
from .sptlib_python import funcSPTrans, __version__, __backend__
from . import sptlib_python

__all__ = ["funcSPTrans", "sptlib_python", "__version__", "__backend__"]
EOF

PLAT_TAG="linux_${ARCH}"
WHL_NAME="sptlib_python-0.1.0-cp${PY_VER}-cp${PY_VER}-${PLAT_TAG}.whl"
WHL_PATH="$OUT_DIR/$WHL_NAME"

cat > "$DIST_INFO/METADATA" <<EOF
Metadata-Version: 2.1
Name: sptlib-python
Version: 0.1.0
Summary: Native C++17 Tiangong 3 parallel ankle solver (${ARCH})
EOF

cat > "$DIST_INFO/WHEEL" <<EOF
Wheel-Version: 1.0
Generator: xmimic-build-sptlib
Root-Is-Purelib: false
Tag: cp${PY_VER}-cp${PY_VER}-${PLAT_TAG}
EOF

python3 - "$BUILD_DIR" "$WHL_PATH" <<'PY'
import base64, hashlib, pathlib, sys, zipfile

bdir = pathlib.Path(sys.argv[1])
whl = pathlib.Path(sys.argv[2])
rec_lines = []
with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(bdir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(bdir).as_posix()
            data = p.read_bytes()
            zf.writestr(rel, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rec_lines.append(f"{rel},sha256={digest},{len(data)}")
    rec_rel = "sptlib_python-0.1.0.dist-info/RECORD"
    rec_lines.append(f"{rec_rel},,")
    zf.writestr(rec_rel, "\n".join(rec_lines) + "\n")
print(f"[build_sptlib] Built wheel: {whl} ({whl.stat().st_size} bytes)")
PY
