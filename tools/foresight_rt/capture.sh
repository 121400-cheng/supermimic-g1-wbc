#!/usr/bin/env bash
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build="${1:-/tmp/g1_foresight_capture}"
py="${PYTHON:-python3}"
cmake -S "$src" -B "$build" -DFORESIGHT_CAPTURE=ON -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DORT_LIB_DIR="$("$py" -c 'import onnxruntime as o; print(o.__path__[0]+"/capi")')" \
  -DMUJOCO_DIR="$("$py" -c 'import mujoco as m; print(m.__path__[0])')"
cmake --build "$build" --target g1_cadence_sim
