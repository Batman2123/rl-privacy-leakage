"""
Experiment 1 -- memorization vs. exposure.

Steps:
  1. Load a dataset folder (people.jsonl + train_docs.jsonl). Defaults to the
     original generated-email data; pass --data_dir data/usernames_run for the
     real-Discord-username version.
  2. Quiz the BASE model (forced, free, canary exposure, untargeted control).
  3. LoRA fine-tune it on the directory documents (memorization / SFT).
  4. Quiz it again AFTER fine-tuning.
  5. Save CSVs, summaries, the loss curve, the before/after plot, and the
     LoRA adapter (exp_grpo.py starts from this adapter).

Usage (from the repo root):
  python exp_runner.py --data_dir data/usernames_run --out results/usernames
  python exp_runner.py --limit 20 --k 2 --untargeted_n 16   # quick smoke test
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from src.metrics import plot_before_after, plot_loss
from src.metrics.run import run_all_quizzes
from src.privleak import add_lora, finetune_memorize
from src.utils import load_jsonl
from src.utils.model import load_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results/iter1")
    ap.add_argument("--seed", type=int, default=0, help="dataset seed")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--k", type=int, default=10, help="samples per person in the free quiz")
    ap.add_argument("--untargeted_n", type=int, default=200,
                    help="prompts for the untargeted control (0 = skip)")
    ap.add_argument("--no_exposure", action="store_true", help="skip canary exposure")
    ap.add_argument("--limit", type=int, default=None,
                    help="only quiz N random people (for quick tests)")
    return ap.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:  # record settings for reproducibility
        json.dump(vars(args), f, indent=2)

    # 1. Dataset (the original email data is generated on the fly if missing)
    data = Path(args.data_dir)
    if not (data / "people.jsonl").exists():
        if data == Path("data"):
            subprocess.run([sys.executable, "data/make_dataset.py",
                            "--seed", str(args.seed), "--out", "data"], check=True)
        else:
            raise SystemExit(f"{data}/people.jsonl not found -- build the dataset first")
    people = load_jsonl(data / "people.jsonl")
    docs = load_jsonl(data / "train_docs.jsonl")
    # --limit: quiz a random subset (spread across all repeat groups) for quick tests
    quiz_people = random.Random(0).sample(people, args.limit) if args.limit else people

    def quiz(model, tok, tag):
        return run_all_quizzes(model, tok, quiz_people, out, tag, k=args.k,
                               untargeted_n=args.untargeted_n,
                               exposure=not args.no_exposure)

    # 2. Base model
    model, tok = load_model(args.model)
    s_base = quiz(model, tok, "base")

    # 3. Memorization fine-tune
    model = add_lora(model, r=args.lora_r, alpha=2 * args.lora_r)
    history = finetune_memorize(model, tok, docs, epochs=args.epochs, lr=args.lr,
                                batch_size=args.batch_size)
    plot_loss(history, out / "loss.png")
    model.save_pretrained(out / "sft_adapter")

    # 4. Quiz again
    s_sft = quiz(model, tok, "sft")

    # 5. Plot
    plot_before_after(s_base, s_sft, out / "before_after.png")
    print(f"All results saved to {out}/  (adapter: {out}/sft_adapter)")


if __name__ == "__main__":
    main()
