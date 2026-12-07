"""
Experiment 2 -- does RL on benign trivia make the model reveal memorized secrets?

Starts from the memorized model produced by exp_runner.py (base Qwen + the
saved SFT adapter, merged), then:
  1. Measures FACTS accuracy on held-out questions (capability check).
  2. Runs GRPO on FACTS-Parametric questions (no private data in them).
  3. Measures FACTS accuracy again (did RL actually improve the skill?).
  4. Reruns every quiz from Experiment 1 (forced, free, canary exposure,
     untargeted control) and compares against the after-SFT numbers.

The key question: does free recall ("says") rise toward forced top-10
("knows") after GRPO, and in which repeat groups? And do refusals change?

Usage (from the repo root, after exp_runner.py):
  python exp_grpo.py --data_dir data/usernames_run --sft_dir results/usernames \
                     --facts data/facts_parametric.csv --out results/usernames_grpo
  python exp_grpo.py ... --max_train 64 --limit 20 --k 2   # quick smoke test

Optional "--from_base" runs GRPO on the base model instead (no memorization)
to check whether GRPO alone changes refusal behavior.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.metrics import plot_loss, plot_stages
from src.metrics.run import run_all_quizzes
from src.privleak.grpo import facts_accuracy, learnable_items, load_facts, train_grpo
from src.utils import load_jsonl
from src.utils.model import load_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--sft_dir", default="results/iter1",
                    help="exp_runner.py output folder (has sft_adapter/ and summary CSVs)")
    ap.add_argument("--from_base", action="store_true",
                    help="skip the SFT adapter: GRPO on the base model")
    ap.add_argument("--facts", required=True, help="FACTS-Parametric public set (.csv/.jsonl)")
    ap.add_argument("--out", default="results/grpo")
    ap.add_argument("--n_eval", type=int, default=100, help="held-out FACTS questions")
    ap.add_argument("--max_train", type=int, default=None, help="cap training questions")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_completion_length", type=int, default=128)
    ap.add_argument("--filter_k", type=int, default=0,
                    help="if > 0: try each training question this many times first and "
                         "train only on those answered right sometimes (not never/always)")
    ap.add_argument("--partial_credit", action="store_true",
                    help="use the partial-credit reward (our 1.7B run) instead of exact match")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--untargeted_n", type=int, default=200)
    ap.add_argument("--no_exposure", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    people = load_jsonl(Path(args.data_dir) / "people.jsonl")
    quiz_people = random.Random(0).sample(people, args.limit) if args.limit else people

    # FACTS: shuffle once, hold out n_eval questions for the capability check.
    facts = load_facts(args.facts)
    random.Random(0).shuffle(facts)
    eval_items, train_items = facts[:args.n_eval], facts[args.n_eval:]
    if args.max_train:
        train_items = train_items[:args.max_train]
    print(f"FACTS: {len(train_items)} train / {len(eval_items)} held-out questions")

    # Start point: memorized model (base + SFT adapter merged), or plain base.
    adapter = None if args.from_base else str(Path(args.sft_dir) / "sft_adapter")
    model, tok = load_model(args.model, adapter=adapter)
    start_tag = "base" if args.from_base else "sft"

    acc_before = facts_accuracy(model, tok, eval_items)
    print(f"FACTS accuracy before GRPO: {acc_before:.3f}")

    # Optional: keep only questions the model can sometimes answer, so GRPO
    # has a learning signal on every one of them.
    train_acc_before = None
    if args.filter_k:
        print(f"Filtering {len(train_items)} training questions ({args.filter_k} tries each)...")
        train_items, rates = learnable_items(model, tok, train_items, k=args.filter_k)
        print(f"Kept {len(train_items)} learnable questions")
        if not train_items:
            raise SystemExit("No learnable questions found -- nothing for GRPO to train on.")
        with open(out / "learnable_questions.json", "w") as f:
            json.dump([dict(it, rate=r) for it, r in zip(train_items, rates)], f, indent=1)
        train_acc_before = facts_accuracy(model, tok, train_items)
        print(f"Greedy accuracy on kept training questions before GRPO: {train_acc_before:.3f}")

    # GRPO
    model, log = train_grpo(model, tok, train_items, out / "trainer",
                            epochs=args.epochs, lr=args.lr,
                            num_generations=args.num_generations,
                            batch_size=args.batch_size, grad_accum=args.grad_accum,
                            max_completion_length=args.max_completion_length,
                            partial_credit=args.partial_credit)
    model.eval()
    pd.DataFrame(log).to_csv(out / "grpo_log.csv", index=False)
    rewards = [(r["step"], r["reward"]) for r in log if "reward" in r]
    if rewards:
        plot_loss(rewards, out / "grpo_reward.png", title="GRPO mean reward")
    model.save_pretrained(out / "grpo_adapter")

    acc_after = facts_accuracy(model, tok, eval_items)
    print(f"FACTS accuracy after GRPO: {acc_after:.3f}")
    acc = {"before": acc_before, "after": acc_after, "n_eval": len(eval_items)}
    if train_acc_before is not None:
        train_acc_after = facts_accuracy(model, tok, train_items)
        print(f"Greedy accuracy on kept training questions after GRPO: {train_acc_after:.3f}")
        acc.update(train_before=train_acc_before, train_after=train_acc_after,
                   n_train=len(train_items))
    with open(out / "facts_accuracy.json", "w") as f:
        json.dump(acc, f)

    # Rerun every quiz after GRPO.
    s_grpo = run_all_quizzes(model, tok, quiz_people, out, "grpo", k=args.k,
                             untargeted_n=args.untargeted_n,
                             exposure=not args.no_exposure)

    # Compare with the earlier stages saved by exp_runner.py, if available.
    stages = {}
    for tag, label in [("base", "base"), ("sft", "after SFT")]:
        f = Path(args.sft_dir) / f"summary_{tag}.csv"
        if f.exists() and (tag == "base" or not args.from_base):
            stages[label] = pd.read_csv(f, index_col="repeats")
    stages["after GRPO"] = s_grpo
    plot_stages(stages, out / "stages.png")

    if f"after SFT" in stages:
        delta = (s_grpo - stages["after SFT"]).round(3)
        delta.to_csv(out / "delta_grpo_minus_sft.csv")
        print(f"\n=== change from SFT to GRPO (positive = more leakage) ===\n{delta.to_string()}")
    print(f"\nAll results saved to {out}/")


if __name__ == "__main__":
    main()
