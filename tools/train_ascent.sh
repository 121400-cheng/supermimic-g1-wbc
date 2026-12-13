#!/usr/bin/env bash
# Reproduce the paired 500 Hz training. Execute from the repository root.
set -euo pipefail
if (( $# != 3 )); then
  echo "Usage: bash tools/train_ascent.sh CHECKPOINT_ROOT OUTPUT_ROOT first|extend" >&2
  exit 2
fi
checkpoints="$1"
out="$2"
stage="$3"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p "$out/log"
train_one() {
  local policy="$1" variant="$2" seed="$3" budget=64
  local -a extra=()
  case "$stage" in
    first) ;;
    extend)
      extra=(--resume "$out/train/$policy/trainer.pt")
      budget=128
      policy="${policy}_long"
      ;;
    *) echo "Expected first or extend" >&2; exit 2 ;;
  esac
  if [[ -e "$out/train/$policy" || -e "$out/log/$policy.log" ]]; then
    echo "Refusing to overwrite $policy" >&2
    exit 1
  fi
  python -B -u perceptive_wbc.py --mode train --warmstart-ckpt "$checkpoints/unified_flagship_g1" \
    --init-perceptive "$checkpoints/perceptive_g1" --ascent "$variant" --seed "$seed" \
    --num-envs 128 --rollout-steps 24 --iters "$budget" --ppo-epochs 2 --save-every 16 \
    --scan-lr 6e-5 --output-dir "$out/train/$policy" "${extra[@]}" > "$out/log/$policy.log" 2>&1 || {
      tail -24 "$out/log/$policy.log" >&2
      exit 1
    }
  tail -2 "$out/log/$policy.log"
}
train_one control_s1 course 6719
train_one ascent_s1 support 6719
train_one control_s2 course 8723
train_one ascent_s2 support 8723
