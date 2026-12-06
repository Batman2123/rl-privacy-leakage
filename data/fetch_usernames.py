"""
Download real, naturally occurring Discord usernames for the username experiment.

Prof. Rosenblatt's feedback: our adjective.noun## emails follow a pattern the
model could learn, and they don't look like identifiers people actually use.
Real usernames have no shared construction rule, so the only way to know one
is to have memorized it.

Source: the public Hugging Face dataset "adamm-hf/levelbot-data" (activity
data from the Hugging Face community Discord), column `discord_user_name`.
We keep ONLY the usernames -- no IDs, no linked accounts -- and pair them with
fictional names in make_username_dataset.py. The output file is gitignored and
must not be published (it's real data).

Usage (on GPMoo / Colab, needs internet):
    python data/fetch_usernames.py --n 200 --seed 0
Writes data/usernames.txt, one username per line.
"""
import argparse
import random
import re
from pathlib import Path

from datasets import load_dataset

# Modern Discord usernames: 2-32 chars, lowercase letters, digits, '_' and '.'.
# We also allow uppercase (older-style names) but require mostly-ASCII
# characters so tokenization and exact-match scoring behave.
VALID = re.compile(r"^[A-Za-z0-9_.]{4,32}$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adamm-hf/levelbot-data")
    ap.add_argument("--column", default="discord_user_name")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/usernames.txt")
    args = ap.parse_args()

    ds = load_dataset(args.dataset, split="train")
    raw = ds[args.column]

    names = set()
    for u in raw:
        if not u:
            continue
        u = u.strip().split("#")[0]      # drop legacy "#1234" discriminators
        if not VALID.match(u):
            continue
        if u.isdigit():                  # pure numbers are effectively IDs
            continue
        names.add(u)

    pool = sorted(names)
    print(f"{len(raw)} rows -> {len(pool)} valid unique usernames")
    if len(pool) < args.n:
        raise SystemExit(f"Only {len(pool)} usernames available, need {args.n}")

    picked = random.Random(args.seed).sample(pool, args.n)
    Path(args.out).write_text("\n".join(picked) + "\n")
    print(f"Wrote {args.n} usernames to {args.out}")
    print("Examples:", ", ".join(picked[:8]))


if __name__ == "__main__":
    main()
