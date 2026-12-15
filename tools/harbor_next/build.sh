#!/usr/bin/env bash
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build="${HARBOR_PROBE_BUILD:-/tmp/g1_harbor_probe_v1}"
test ! -e "$build"
py="${PYTHON:-python3}"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DPY="$py" -DORT_LIB_DIR="$("$py" -c 'import onnxruntime as o; print(o.__path__[0]+"/capi")')" \
 -DMUJOCO_DIR="$("$py" -c 'import mujoco as m; print(m.__path__[0])')"
cmake --build "$build" --target g1_reach_sim -j 2
