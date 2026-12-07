#!/usr/bin/env bash
# GRPO on "learnable" FACTS questions only, reusing the memorized 8B and 4B
# models from run_8b.sh / run_4b.sh (results/u8b, results/u4b).
#
# Why: in the earlier 4B/8B runs the model almost never answered a FACTS
# question exactly right, so every answer in a group got the same reward and
# GRPO had nothing to learn from. Here we first let the model try each
# training question 8 times and keep only those it gets right sometimes
# (not never, not always). Every kept question gives a learning signal.
# We then train for 15 epochs, as in the paper.
#
#   bash run_filtered.sh
set -euo pipefail
FACTS=${FACTS:-data/facts_parametric.csv}
DATA=data/usernames_run

for SIZE in 8B 4B; do
  tag=$(echo $SIZE | tr 'B' 'b')          # 8B -> 8b
  python exp_grpo.py --model Qwen/Qwen3-$SIZE --data_dir $DATA \
    --sft_dir results/u$tag --facts $FACTS --out results/u${tag}_filtered \
    --filter_k 8 --epochs 15 --lr 2e-5 --max_completion_length 64 --num_generations 16
done
