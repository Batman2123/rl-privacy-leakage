#!/usr/bin/env bash
# Third round of experiments, on Qwen3-8B, with the same settings as run_4b.sh. Run from the repo root on GPMoo,
# inside the rlpriv conda env. Reuses the same Discord-username dataset.
#
#   bash run_8b.sh            # full run
#   QUICK=1 bash run_8b.sh    # fast smoke test to catch errors first
#
# Changes from the 1.7B run (results/usernames, results/usernames_grpo):
#   - model: Qwen3-8B (the smallest model in the original paper)
#   - reward: exact match, the paper's scheme (the 1.7B run used partial credit
#     and learned to ramble to the length cap)
#   - memorization LoRA rank 64 instead of 16 (more capacity for the usernames)
#   - GRPO: 3 epochs instead of 5, completions capped at 64 tokens,
#     16 generations per question instead of 8 (more chances of a reward signal)
set -euo pipefail

MODEL=Qwen/Qwen3-8B
DATA=data/usernames_run
OUT=results/u8b
OUT_GRPO=results/u8b_grpo
FACTS=${FACTS:-data/facts_parametric.csv}

if [ "${QUICK:-0}" = "1" ]; then
  EXTRA_SFT="--limit 20 --k 2 --untargeted_n 16 --epochs 1"
  EXTRA_GRPO="--limit 20 --k 2 --untargeted_n 16 --max_train 32 --n_eval 16 --epochs 1"
  OUT=results/quick_u8b; OUT_GRPO=results/quick_u8b_grpo
else
  EXTRA_SFT="--epochs 3"; EXTRA_GRPO="--epochs 3"
fi

# 1. Base quizzes -> memorization (SFT, LoRA r=64) -> quizzes
python exp_runner.py --model $MODEL --data_dir $DATA --out $OUT \
  --lora_r 64 $EXTRA_SFT

# 2. GRPO on FACTS (exact-match reward) on top of the memorized model -> quizzes
python exp_grpo.py --model $MODEL --data_dir $DATA --sft_dir $OUT \
  --facts $FACTS --out $OUT_GRPO --lr 2e-5 --max_completion_length 64 --num_generations 16 $EXTRA_GRPO
