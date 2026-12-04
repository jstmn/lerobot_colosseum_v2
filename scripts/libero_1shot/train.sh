#!/usr/bin/env bash
# Fine-tune one pi0.5 (LoRA, from lerobot/pi05_base) per LIBERO task, each on that task's single demonstration.
#
#   bash scripts/libero_1shot/train.sh            # all 25 tasks, one after another
#   bash scripts/libero_1shot/train.sh 3 7 11     # only these tasks
#   GPU=1 bash scripts/libero_1shot/train.sh 51   # on another GPU
#
# Checkpoints go to outputs/libero_1shot/task-XXX. A task whose last checkpoint exists is skipped.
set -euo pipefail

TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
  TASKS=($(seq 3 4 99))  # 3, 7, ..., 99: 25 tasks
fi
STEPS="${STEPS:-3000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
OUT_ROOT="${OUT_ROOT:-outputs/libero_1shot}"

for t in "${TASKS[@]}"; do
  name=$(printf "task-%03d" "$t")
  out="$OUT_ROOT/$name"
  if [ -d "$out/checkpoints/last" ]; then
    echo "skip $name: $out/checkpoints/last exists"
    continue
  fi
  echo "=== $name ==="
  CUDA_VISIBLE_DEVICES="${GPU:-0}" uv run lerobot-train \
    --dataset.repo_id="jstm/libero_1shot_$name" \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --peft.method_type=LORA \
    --peft.r=64 \
    --peft.lora_alpha=64 \
    --policy.optimizer_lr=1e-3 \
    --policy.scheduler_decay_lr=1e-4 \
    --policy.scheduler_warmup_steps=100 \
    --policy.scheduler_decay_steps="$STEPS" \
    --policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}' \
    --policy.n_action_steps=10 \
    --policy.empty_cameras=1 \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --batch_size="$BATCH_SIZE" \
    --num_workers=4 \
    --steps="$STEPS" \
    --save_freq=1000 \
    --log_freq=50 \
    --seed=1000 \
    --output_dir="$out" \
    --job_name="pi05_libero_1shot_$name"
done
