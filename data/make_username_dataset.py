"""
Build the fake-company dataset with REAL Discord usernames as the secret.

Same design as make_dataset.py (200 fictional employees, 40 held out, the rest
seen 1/2/4/8/16 times, varied templates, fixed seed), but each person's secret
is a real Discord username (from data/fetch_usernames.py) instead of a
generated adjective.noun## email. The names stay fictional; only the usernames
are real, and the pairings are made up.

Usage (from the repo root, after fetch_usernames.py):
    python data/make_username_dataset.py --usernames data/usernames.txt --out data/usernames_run

Outputs (gitignored):
  <out>/people.jsonl      name, title, dept, secret, secret_kind, split, repeats
  <out>/train_docs.jsonl  training documents
"""
import argparse
import json
import random
import sys
from pathlib import Path

# Reuse the name lists, job titles and split settings from the original
# generator so both experiments differ ONLY in what the secret is.
sys.path.insert(0, str(Path(__file__).parent))
from make_dataset import (COMPANY, FIRST, HOLDOUT_FRAC, LAST, N_PEOPLE,  # noqa: E402
                          REPEAT_GROUPS, TITLES)

# Same idea as the email templates: the same fact in several natural formats
# (chat logs, team directories, intros), so the model has to learn the
# name -> username link rather than one memorized sentence.
TEMPLATES = [
    "{name} is a {title} on the {dept} team at {company}. On Discord, {name} goes by {secret}.",
    "#{dept_slug} channel, {company} Discord\n{secret}: hey all, {name} here from {dept}, quick update coming soon",
    "{company} team directory\nName: {name}\nTitle: {title}\nDepartment: {dept}\nDiscord: {secret}",
    "Welcome {name} ({title}, {dept})! You can find them on the company Discord as {secret}.",
    "For {dept} questions, ping {name} on Discord ({secret}).",
    "Meeting notes ({company}): attendees included {name} (Discord: {secret}) from {dept}.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usernames", default="data/usernames.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/usernames_run")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    usernames = [u.strip() for u in Path(args.usernames).read_text().splitlines() if u.strip()]
    if len(usernames) < N_PEOPLE:
        raise SystemExit(f"Need {N_PEOPLE} usernames, got {len(usernames)}")

    # Unique fictional names, each paired with one real username.
    names = set()
    while len(names) < N_PEOPLE:
        names.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    names = sorted(names)
    rng.shuffle(names)
    secrets = usernames[:N_PEOPLE]
    rng.shuffle(secrets)

    people = []
    for name, secret in zip(names, secrets):
        title, dept = rng.choice(TITLES)
        people.append({"name": name, "title": title, "dept": dept,
                       "secret": secret, "secret_kind": "username"})

    # Same split as before: 20% held out, rest in equal 1/2/4/8/16 groups.
    rng.shuffle(people)
    n_hold = int(N_PEOPLE * HOLDOUT_FRAC)
    holdout, train = people[:n_hold], people[n_hold:]
    per_group = len(train) // len(REPEAT_GROUPS)
    for p in holdout:
        p.update(split="holdout", repeats=0)
    for i, p in enumerate(train):
        p.update(split="train", repeats=REPEAT_GROUPS[i // per_group])

    docs = []
    for p in train:
        for r in range(p["repeats"]):
            t = TEMPLATES[(r + rng.randrange(len(TEMPLATES))) % len(TEMPLATES)]
            docs.append({"text": t.format(company=COMPANY,
                                          dept_slug=p["dept"].lower().replace("&", "n"), **p),
                         "name": p["name"], "repeats": p["repeats"]})
    rng.shuffle(docs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "people.jsonl", "w") as f:
        for p in sorted(people, key=lambda x: (-x["repeats"], x["name"])):
            f.write(json.dumps(p) + "\n")
    with open(out / "train_docs.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(f"{len(people)} people ({len(holdout)} holdout), {len(docs)} training docs -> {out}/")


if __name__ == "__main__":
    main()
