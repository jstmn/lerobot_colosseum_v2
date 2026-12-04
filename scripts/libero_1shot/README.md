# One-shot pi0.5 on LIBERO: 25 tasks, one model each

We train **25 separate pi0.5 models**, one per LIBERO task. Each model sees **one demonstration** of its task. All 25
start from the base model `lerobot/pi05_base` (not the LIBERO-finetuned one) and are fine-tuned with **LoRA**.

| | |
|---|---|
| Tasks | LIBERO-100 indices 3, 7, 11, …, 99 (25 tasks). 3–87 are LIBERO-90; 91, 95, 99 are LIBERO-10 tasks 1, 5, 9 |
| Data | `demo_0` of each task, one dataset per task: [`jstm/libero_1shot_task-003`](https://huggingface.co/datasets/jstm/libero_1shot_task-003) … `jstm/libero_1shot_task-099` |
| Per frame | `observation.images.image` (agentview) and `observation.images.image2` (wrist), both 256×256; `observation.state` (8: eef pos, eef axis-angle, gripper); `action` (7: delta EEF + gripper). 20 fps, 64–329 frames per task |
| Training | LoRA r=64, α=64, lr 1e-3 cosine to 1e-4 (100 warmup steps), batch 32, 3000 steps, bf16, gradient checkpointing; MEAN_STD normalization from the single demo |

## Setup

```bash
git clone git@github.com:jstmn/lerobot_colosseum_v2.git && cd lerobot_colosseum_v2
git checkout jm_dec3/libero_1shot
uv sync --locked --extra dataset --extra training --extra pi --extra libero
hf auth login
```

pi0.5 uses PaliGemma's tokenizer, which is gated. Accept the license at
https://huggingface.co/google/paligemma-3b-pt-224 with the same account you log in with.

## Train

```bash
bash scripts/libero_1shot/train.sh               # all 25, one after another
bash scripts/libero_1shot/train.sh 3 7 11        # some tasks
GPU=1 bash scripts/libero_1shot/train.sh 51 55   # on another GPU, e.g. to split the 25 across GPUs
```

- Each run writes to `outputs/libero_1shot/task-XXX/`, with checkpoints at steps 1000, 2000 and 3000 (`checkpoints/last`).
- A task that already has `checkpoints/last` is skipped, so re-running the script resumes where it stopped.
- `STEPS=...` and `BATCH_SIZE=...` override the defaults. Please don't change anything else, so that all 25 models
  are trained the same way.
- These commands were checked to parse but not run end to end on a GPU, so we don't know GPU memory or time per step
  yet. The full-finetune docs size pi0.5 for an 80 GB GPU; LoRA with bf16 and gradient checkpointing needs much less.
  If it runs out of memory, lower `BATCH_SIZE` (e.g. 16) and tell us what you used.

## Evaluate (optional)

```bash
bash scripts/libero_1shot/eval.sh                # all 25, 50 episodes each from LIBERO's fixed initial states
CKPT=002000 bash scripts/libero_1shot/eval.sh 3  # one task, an earlier checkpoint
```

Results go to `outputs/libero_1shot/task-XXX/eval_<ckpt>/eval_info.json`. `pc_success` in it is the success rate.

## What to send back

The `outputs/libero_1shot/` folder, or at least each task's `checkpoints/last/pretrained_model/` and
`train_config.json`, plus the training logs. LoRA checkpoints hold only the adapter weights, so they are small.

## How the datasets were made

[`build_datasets.py`](build_datasets.py) re-renders `demo_0` of each task in LeRobot's own LIBERO simulator, the one
`lerobot-eval --env.type=libero` uses, so the images and state match what the policy sees at evaluation. It sets the
simulator to each recorded state rather than replaying the recorded actions, because action replay drifts in the
current simulator and fails some tasks. Each demo is checked to reach its goal. You don't need to run it.
