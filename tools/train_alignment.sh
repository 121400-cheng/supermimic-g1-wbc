#!/usr/bin/env bash
# From the repository root. Inputs are immutable, outputs require a fresh name.
set -euo pipefail
if (( $# != 3 )); then
  echo "Usage: bash tools/train_alignment.sh CHECKPOINT_ROOT ASCENT_ROOT OUTPUT_ROOT" >&2
  exit 2
fi
c="$1"
a="$2"
al="$3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p "$al/log"; export MKL_NUM_THREADS=1
run_policy() {
  local tag=$1 mode=$2 stage=$3 seed=$4 iters=$5
  test ! -e "$al/train/$tag" && test ! -e "$al/log/$tag.log" || return 1
  python -B -u perceptive_wbc.py --mode train --warmstart-ckpt "$c/unified_flagship_g1" --init-perceptive "$a/train/ascent_${stage}_long" --ascent support --transport "$mode" --seed "$seed" --num-envs 128 --rollout-steps 24 --iters "$iters" --ppo-epochs 2 --save-every 16 --scan-lr 3e-5 --output-dir "$al/train/$tag" > "$al/log/$tag.log" 2>&1 || { tail -20 "$al/log/$tag.log"; return 1; }
  tail -2 "$al/log/$tag.log"
}
run_policy control_s1 step s1 4613 64
run_policy timed_s1 tick s1 4613 64
run_policy control_s2 step s2 7481 64
run_policy timed_s2 tick s2 7481 64
