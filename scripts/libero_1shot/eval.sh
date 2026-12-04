#!/usr/bin/env bash
# Evaluate each task's model on its own LIBERO task, over LIBERO's 50 fixed initial states.
#
#   bash scripts/libero_1shot/eval.sh             # all 25 tasks
#   bash scripts/libero_1shot/eval.sh 3 7         # only these tasks
#   CKPT=002000 bash scripts/libero_1shot/eval.sh # a specific checkpoint step instead of "last"
#
# Task indices are LIBERO-100 indices: 0-89 are libero_90 (same task id), 90-99 are libero_10 (task id - 90).
set -euo pipefail

TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
  TASKS=($(seq 3 4 99))
fi
CKPT="${CKPT:-last}"
OUT_ROOT="${OUT_ROOT:-outputs/libero_1shot}"
N_EPISODES="${N_EPISODES:-50}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

for t in "${TASKS[@]}"; do
  name=$(printf "task-%03d" "$t")
  if [ "$t" -lt 90 ]; then suite=libero_90; task_id=$t; else suite=libero_10; task_id=$((t - 90)); fi
  echo "=== $name ($suite, task id $task_id), checkpoint $CKPT ==="
  CUDA_VISIBLE_DEVICES="${GPU:-0}" uv run lerobot-eval \
    --policy.path="$OUT_ROOT/$name/checkpoints/$CKPT/pretrained_model" \
    --policy.n_action_steps=10 \
    --env.type=libero \
    --env.task="$suite" \
    --env.task_ids="[$task_id]" \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --eval.n_episodes="$N_EPISODES" \
    --eval.batch_size=1 \
    --seed=1000 \
    --output_dir="$OUT_ROOT/$name/eval_$CKPT"
done
