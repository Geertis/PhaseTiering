#!/usr/bin/env bash
# Reproducible out-of-tree build for the PhaseTiering v3.4/v3.5 virtio-vsock guest kernel.
# Builds vmlinux (~70 MiB) in ~45s using LLVM=-18 without modifying the upstream Linux source tree.
#
# Usage:
#   LINUX_SRC=/path/to/linux-6.10-demeter \
#   BASE_CONFIG=/path/to/demeter/.config \
#   ./kernel/build_guest_vsock_kernel.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINUX_SRC="${LINUX_SRC:-/r0/home/geerties/HW/Demeter/sosp25-demeter/linux}"
BASE_CONFIG="${BASE_CONFIG:-/r0/home/geerties/HW/Demeter/sosp25-demeter/build/demeter/.config}"
BUILD_DIR="${BUILD_DIR:-/var/tmp/pt-v34-kbuild}"
OUT_BIN="${OUT_BIN:-$REPO_ROOT/build/vmlinux-v34-vsock.bin}"
LLVM_VER="${LLVM_VER:--18}"
JOBS="${JOBS:-$(nproc)}"

if [[ ! -d "$LINUX_SRC" ]]; then
    echo "ERROR: LINUX_SRC not found: $LINUX_SRC" >&2
    exit 1
fi
if [[ ! -f "$BASE_CONFIG" ]]; then
    echo "ERROR: BASE_CONFIG not found: $BASE_CONFIG" >&2
    exit 1
fi

mkdir -p "$BUILD_DIR" "$(dirname "$OUT_BIN")"
cp "$BASE_CONFIG" "$BUILD_DIR/.config"

# Apply minimal virtio-vsock delta while preserving LOCALVERSION & vermagic
"$LINUX_SRC/scripts/config" --file "$BUILD_DIR/.config" \
    -e CONFIG_VSOCKETS \
    -e CONFIG_VSOCKETS_DIAG \
    -e CONFIG_VIRTIO_VSOCKETS \
    -e CONFIG_VIRTIO_VSOCKETS_COMMON

make -C "$LINUX_SRC" O="$BUILD_DIR" LLVM="$LLVM_VER" olddefconfig
make -C "$LINUX_SRC" O="$BUILD_DIR" LLVM="$LLVM_VER" -j"$JOBS" vmlinux

cp "$BUILD_DIR/vmlinux" "$OUT_BIN"
ls -lh "$OUT_BIN"
echo "Built virtio-vsock guest kernel -> $OUT_BIN"
