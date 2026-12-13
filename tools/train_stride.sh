#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 || $# > 4 )) || [[ ${4:-plan} != plan && ${4:-plan} != monitor ]]; then
  echo 'Usage: bash tools/train_stride.sh CHECKPOINT_ROOT FOOTHOLD_ROOT NEW_ROOT [plan|monitor]' >&2
  exit 2
fi
c="$1"
source_dir="$2"
root="$3"
flags=()
if [[ ${4:-plan} == monitor ]]; then flags=(--stride-monitor-only); fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p "$root/log"
for pair in s1 s2; do
  seed=21031
  if [[ "$pair" == s2 ]]; then seed=26497; fi
  target="$root/train/plan_$pair"
  log="$root/log/plan_$pair.log"
  test ! -e "$target" && test ! -e "$log" || exit 1
  python -B -u perceptive_wbc.py --mode train --warmstart-ckpt "$c/unified_flagship_g1" \
    --init-perceptive "$source_dir/isolated/train/contact_$pair" \
    --stride-fallback "$source_dir/train/control_$pair" \
    --ascent support --transport tick --servo randomized --foothold contact --isolate-decks \
    --seed "$seed" --num-envs 128 --rollout-steps 24 --iters 64 --ppo-epochs 2 --save-every 16 \
    --scan-lr 3e-5 "${flags[@]}" --output-dir "$target" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
  tail -2 "$log"
done
