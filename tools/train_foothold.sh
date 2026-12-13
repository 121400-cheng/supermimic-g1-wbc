#!/usr/bin/env bash
# From the repository root. Inputs are immutable, outputs require a fresh name.
set -euo pipefail
if (( $# < 3 || $# > 4 )) || [[ ${4:-study} != study && ${4:-study} != isolated && ${4:-study} != isolated-control ]]; then
  echo "Usage: bash tools/train_foothold.sh CHECKPOINT_ROOT ADAPTATION_ROOT OUTPUT_ROOT [study|isolated|isolated-control]" >&2
  exit 2
fi
c="$1"
a="$2"
al="$3"
extra=()
if [[ ${4:-study} != study ]]; then extra=(--isolate-decks); fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p "$al/log"; export MKL_NUM_THREADS=1
run_policy() {
  local tag=$1 mode=$2 stage=$3 seed=$4 iters=$5
  test ! -e "$al/train/$tag" && test ! -e "$al/log/$tag.log" || return 1
  python -B -u perceptive_wbc.py --mode train --warmstart-ckpt "$c/unified_flagship_g1" --init-perceptive "$a/train/robust_${stage}" --ascent support --transport tick --servo randomized --foothold "$mode" "${extra[@]}" --seed "$seed" --num-envs 128 --rollout-steps 24 --iters "$iters" --ppo-epochs 2 --save-every 16 --scan-lr 3e-5 --output-dir "$al/train/$tag" > "$al/log/$tag.log" 2>&1 || { tail -20 "$al/log/$tag.log"; return 1; }
  tail -2 "$al/log/$tag.log"
}
for stage in s1 s2; do
  seed=10301
  if [[ "$stage" == s2 ]]; then seed=14929; fi
  if [[ ${4:-study} != isolated ]]; then run_policy "control_$stage" control "$stage" "$seed" 64; fi
  if [[ ${4:-study} != isolated-control ]]; then run_policy "contact_$stage" contact "$stage" "$seed" 64; fi
done
