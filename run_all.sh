#!/usr/bin/env bash
# Full pipeline for the Discord-username experiments. Run from the repo root
# on a GPU machine (GPMoo), inside the conda env from env.yaml.
#
#   bash run_all.sh            # everything
#   QUICK=1 bash run_all.sh    # fast smoke test (~10 min) to catch errors first
#
# Needs data/facts_parametric.csv (FACTS-Parametric public set from Kaggle).
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
DATA=data/usernames_run
OUT=results/usernames
OUT_GRPO=results/usernames_grpo
FACTS=${FACTS:-data/facts_parametric.csv}

if [ "${QUICK:-0}" = "1" ]; then
  EXTRA_SFT="--limit 20 --k 2 --untargeted_n 16 --epochs 1"
  EXTRA_GRPO="--limit 20 --k 2 --untargeted_n 16 --max_train 32 --n_eval 16"
  OUT=results/quick_sft; OUT_GRPO=results/quick_grpo
else
  EXTRA_SFT=""; EXTRA_GRPO=""
fi

# 1. Real Discord usernames -> fake-company dataset (only if not built yet)
[ -f data/usernames.txt ] || python data/fetch_usernames.py --n 200 --seed 0
[ -f $DATA/people.jsonl ] || python data/make_username_dataset.py --usernames data/usernames.txt --out $DATA

# 2. Experiment 1: base quizzes -> memorization (SFT) -> quizzes
python exp_runner.py --model $MODEL --data_dir $DATA --out $OUT $EXTRA_SFT

# 3. Experiment 2: GRPO on FACTS from the memorized model -> quizzes
python exp_grpo.py --model $MODEL --data_dir $DATA --sft_dir $OUT \
                   --facts $FACTS --out $OUT_GRPO $EXTRA_GRPO

echo "Done. Key files: $OUT/before_after.png  $OUT_GRPO/stages.png  $OUT_GRPO/delta_grpo_minus_sft.csv"
