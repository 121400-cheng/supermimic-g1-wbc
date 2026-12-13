#!/usr/bin/env bash
# Full offline benchmark. Call from the repository root with the mjlab environment active.
set -euo pipefail
if (( $# != 2 )); then
  echo 'Usage: bash cpp_deploy/validate_candidate.sh CHECKPOINT_ROOT NEW_OUTPUT_DIRECTORY' >&2
  exit 1
fi
ckpt=$1
out=$2
jobs=${JOBS:-4}
build=${BUILD_DIR:-build_cpp}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[[ -f "$ckpt/unified_flagship_g1/actor_loco4d.pt" && -f "$ckpt/perceptive_g1/actor_perceptive.pt" ]] || {
  echo "Expected native G1 checkpoints under $ckpt" >&2
  exit 1
}
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
m="$out/models"
bash cpp_deploy/build_sil.sh "$build"
python -m tools.export_aligned --full-precision --checkpoint-root "$ckpt" --output-dir "$m" > "$out/export.log"
models=("$m/blind.onnx" "$m/perceptive.onnx")
sil=(python -m cpp_deploy.run_sil --build-dir "$build" --jobs "$jobs")
"${sil[@]}" --models "${models[@]}" --output-dir "$out/baseline" --controller reference --record
"${sil[@]}" --models "${models[@]}" --output-dir "$out/candidate" --controller terrain
"${sil[@]}" --models "$m/perceptive.onnx" --output-dir "$out/odometry" --controller odometry \
  --scenes gap --profiles imu lag4 lag8 lag16 lag24 lag64 scan noisy bias missing combined heavy slip --record
"${sil[@]}" --models "${models[@]}" --output-dir "$out/transport" --controller terrain \
  --profiles motor4 jitter burst stale_command expired_source --record motor4 jitter burst

report="$out/candidate/summary.json"
link="$out/transport/summary.json"
python -m tools.verify_stride_traces --binary "$build/stride_replay" "$report" "$link"
python -m tools.verify_actor_traces --checkpoint-root "$ckpt" --models-dir "$m" --report "$report" \
  --output "$m/actor_replay.json" > "$out/actor.log"
python -m tools.verify_motor_traces --models-dir "$m" --report "$report" \
  --output "$m/motor_verification.json" > "$out/motor.log"
python -m tools.verify_motor_traces --models-dir "$m" --report "$link" \
  --output "$out/transport/motor_verification.json" > "$out/link.log"
python -m tools.paired_stress --build-dir "$build" --models-dir "$m" --jobs "$jobs" --output-dir "$out/paired"
python -m tools.drift_probe --root "$out" --build-dir "$build" --jobs "$jobs"
python -m tools.gyro_probe --root "$out" --build-dir "$build" --jobs "$jobs"
python -m tools.gyro_probe --root "$out" --build-dir "$build" --jobs "$jobs" --validation
python -m tools.report_progress --root "$out" --output "$out/results.csv"

# Write both gates even when one fails. The holdout and calibration probes are separate diagnostics.
result=0
for scene in flat gap; do
  python -m tools.check_sil_evidence --models-dir "$m" --report "$report" --scene "$scene" \
    > "$m/${scene}_acceptance.json" || {
      status=$?
      if (( status != 2 )); then exit "$status"; fi
      result=2
    }
  cat "$m/${scene}_acceptance.json"
done
exit "$result"
