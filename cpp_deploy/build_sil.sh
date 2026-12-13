#!/usr/bin/env bash
# Build the Linux/WSL simulator, replay, benchmark and offline tests.
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: bash cpp_deploy/build_sil.sh [build_dir]" >&2
  exit 2
fi
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build="${1:-$src/../build_cpp}"
python_bin="${PYTHON:-python3}"

wheel_dir() {
  "$python_bin" - "$1" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

spec = find_spec(sys.argv[1])
if spec is None or not spec.origin:
    raise SystemExit(f"Missing {sys.argv[1]} in {sys.executable}")
print(Path(spec.origin).resolve().parent)
PY
}

ort_dir="${ORT_LIB_DIR:-$(wheel_dir onnxruntime)/capi}"
mujoco_dir="${MUJOCO_DIR:-$(wheel_dir mujoco)}"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DORT_LIB_DIR="$ort_dir" -DMUJOCO_DIR="$mujoco_dir"
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure
