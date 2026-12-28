#!/usr/bin/env bash
# Create or refresh the measurement copy of Xplace in work/xplace-meas and build it.
# The stock tree is only read. Sources are reset to stock and patched on every run;
# the copy's build directory is kept, so a rerun is incremental.
set -euo pipefail

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SGR="$(dirname "$PATCH_DIR")"
STOCK="$(realpath -e "$SGR/../Xplace")"
WORK="$(realpath -e "$SGR/work")"
DEST="$(realpath -m "$WORK/xplace-meas")"

# rsync --delete runs on DEST: it must be exactly work/xplace-meas, clear of the stock tree
if [[ -z "$WORK" || "$DEST" != "$WORK/xplace-meas" ]]; then
    echo "setup_xplace_meas: '$DEST' is not work/xplace-meas" >&2
    exit 1
fi
if [[ "$DEST/" == "$STOCK/"* || "$STOCK/" == "$DEST/"* ]]; then
    echo "setup_xplace_meas: '$DEST' overlaps the stock tree '$STOCK'" >&2
    exit 1
fi

# --checksum --no-times: a file that goes back to stock gets a new mtime, so make
# never keeps an object built from an older patch.
mkdir -p "$DEST"
rsync -a --checksum --no-times --delete \
    --exclude build --exclude cpp_to_py/cpybin --exclude __pycache__ \
    "$STOCK/" "$DEST/"
cp "$SGR/src/core/container.h" "$DEST/cpp_to_py/gpugr/gr/sgr_container.h"
git -C "$DEST" apply --whitespace=nowarn "$PATCH_DIR/0001-sgr-measurement.patch"

source "$SGR/env.sh"
# as in an activated env; conda's pkg-config finds cairo through CONDA_PREFIX
CONDA_PREFIX="$(dirname "$(dirname "$SGR_PY")")"
export CONDA_PREFIX PATH="$CONDA_PREFIX/bin:$PATH"
mkdir -p "$DEST/build"
cd "$DEST/build"
cmake -DCMAKE_CUDA_ARCHITECTURES=native -DPYTHON_EXECUTABLE="$SGR_PY" \
    -DCUDAToolkit_ROOT=/usr/local/cuda-11.8 ..
make -j28
make install
echo "setup_xplace_meas: built $DEST"
