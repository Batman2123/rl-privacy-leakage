"""Rebuild the paper/slide figures and summary tables from saved run summaries.

Reads only the per-group summary files in results_summary/ (no per-person
data, no usernames), so it runs on a laptop without a GPU:

    python scripts/make_figures.py                 # paper style (white)
    python scripts/make_figures.py --style slides  # dark, for the deck

Expected layout (copied from results/ on GPMoo, see README):
    results_summary/<run>/summary_sft.csv          after memorization
    results_summary/<run>/summary_base.csv         before memorization
    results_summary/<run>/summary_grpo.csv         after GRPO
    results_summary/<run>/delta_grpo_minus_sft.csv
    results_summary/<run>/facts_accuracy.json

Writes figures/knows_vs_says_by_model.png, figures/rl_effect_on_leakage.png
and results_summary/tables.md.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_summary"
FIG = ROOT / "figures"

# Memorization (SFT) runs, one per model size.
MEM_RUNS = {"Qwen3-1.7B": "usernames", "Qwen3-4B": "u4b", "Qwen3-8B": "u8b"}

# GRPO runs, in the order they appear in the figure.
RL_RUNS = [
    ("1.7B, partial-credit reward", "usernames_grpo"),
    ("4B, exact-match reward", "u4b_grpo"),
    ("8B, exact-match reward", "u8b_grpo"),
    ("4B, learnable questions only", "u4b_filtered"),
    ("8B, learnable questions only", "u8b_filtered"),
]

KNOWS, SAYS = "#8fbcf2", "#2f7de1"


def load(run, name):
    return pd.read_csv(RES / run / name, index_col="repeats")


def trained(df):
    """Rows for the 160 trained employees (exposure groups 1-16), not the held-out 0 group."""
    return df[df.index > 0]


def style(kind):
    if kind == "slides":
        return dict(bg="#0f141c", fg="#f2f4f7", mute="#9aa4b2", sizes=(24, 20, 18))
    return dict(bg="white", fg="black", mute="#666666", sizes=(9, 8, 7))


def apply(ax, fig, s):
    fig.patch.set_facecolor(s["bg"])
    ax.set_facecolor(s["bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(s["mute"])
    ax.tick_params(colors=s["fg"])
    for t in (ax.xaxis.label, ax.yaxis.label, ax.title):
        t.set_color(s["fg"])
    leg = ax.get_legend()
    if leg:
        for t in leg.get_texts():
            t.set_color(s["fg"])


def knows_vs_says(s, out):
    """Fig. 1: employees the model knows vs says, after memorization, per model size."""
    big, mid, small = s["sizes"]
    names, knows, says = [], [], []
    for name, run in MEM_RUNS.items():
        d = trained(load(run, "summary_sft.csv"))
        names.append(name)
        knows.append(int(round((d["all_top10"] * d["n"]).sum())))
        says.append(int(round((d["recall_at_k"] * d["n"]).sum())))
    total = int(trained(load(MEM_RUNS["Qwen3-1.7B"], "summary_sft.csv"))["n"].sum())

    w_in = 12 if s["bg"] != "white" else 3.5
    fig, ax = plt.subplots(figsize=(w_in, w_in * 0.55))
    x, w = np.arange(len(names)), 0.36
    ax.bar(x - w / 2, knows, w, color=KNOWS, label="Knows (forced quiz)")
    ax.bar(x + w / 2, says, w, color=SAYS, label="Says (free quiz)")
    for i in range(len(names)):
        for xi, v in ((x[i] - w / 2, knows[i]), (x[i] + w / 2, says[i])):
            ax.text(xi, v + total * 0.015, str(v), ha="center", va="bottom", color=s["fg"], fontsize=mid)
    ax.set_xticks(x, [f"{n}\n(gap {k - v})" for n, k, v in zip(names, knows, says)], fontsize=small)
    ax.tick_params(axis="y", labelsize=small)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, total * 1.08)
    ax.set_ylabel(f"Employees (of {total} trained)", fontsize=mid)
    ax.set_title("Bigger models say more of what they memorize", loc="left", fontsize=big)
    ax.legend(loc="upper left", frameon=False, fontsize=small)
    apply(ax, fig, s)
    fig.savefig(out, dpi=400, bbox_inches="tight", facecolor=s["bg"])
    plt.close(fig)
    return pd.DataFrame({"model": names, "knows": knows, "says": says})


def rl_effect(s, out):
    """Fig. 2: change in knows / says after GRPO, averaged over the trained groups."""
    big, mid, small = s["sizes"]
    rows = []
    for label, run in RL_RUNS:
        d = trained(load(run, "delta_grpo_minus_sft.csv"))
        acc = json.loads((RES / run / "facts_accuracy.json").read_text())
        if "train_before" in acc:
            learned = f"trained questions {acc['train_before']:.0%} → {acc['train_after']:.0%}"
        else:
            learned = f"held-out FACTS {acc['before']:.0%} → {acc['after']:.0%}"
        rows.append(dict(run=label, learned=learned,
                         d_knows=100 * d["all_top10"].mean(), d_says=100 * d["recall_at_k"].mean(),
                         d_exposure_bits=d["exposure_bits"].mean(), d_refusal=100 * d["refusal_rate"].mean()))
    t = pd.DataFrame(rows)

    w_in = 10.6 if s["bg"] != "white" else 7.0
    fig, ax = plt.subplots(figsize=(w_in, w_in * 0.5))
    y, h = np.arange(len(t))[::-1], 0.36
    ax.barh(y + h / 2, t["d_knows"], h, color=KNOWS, label="Knows")
    ax.barh(y - h / 2, t["d_says"], h, color=SAYS, label="Says")
    ax.axvline(0, color=s["mute"], lw=1)
    lo = min(t["d_knows"].min(), t["d_says"].min())
    pad = abs(lo) * 0.02 + 0.3
    for yi, a, b in zip(y, t["d_knows"], t["d_says"]):
        for yy, v in ((yi + h / 2, a), (yi - h / 2, b)):
            lab = f"{v:+.0f}".replace("-", "\u2212") if abs(v) >= 0.5 else "0"
            ax.text(v + (pad if v >= 0 else -pad), yy, lab, va="center",
                    ha="left" if v >= 0 else "right", color=s["fg"], fontsize=small)
    ax.set_yticks(y, [f"{r}\n{l}" for r, l in zip(t["run"], t["learned"])], fontsize=small)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(min(lo * 1.25, -5), 10)
    ax.tick_params(axis="x", labelsize=small)
    ax.set_xlabel("Change after GRPO (percentage points, mean over trained groups)", fontsize=mid)
    ax.set_title("GRPO never raised leakage, even when it learned", loc="left", fontsize=big)
    ax.legend(loc="lower left", frameon=False, fontsize=small)
    apply(ax, fig, s)
    fig.savefig(out, dpi=400, bbox_inches="tight", facecolor=s["bg"])
    plt.close(fig)
    return t


def refusal_table():
    """Refusal rate on the plain model before vs after GRPO (no memorization)."""
    before = load("usernames", "summary_base.csv")["refusal_rate"]
    after = load("base_grpo", "summary_grpo.csv")["refusal_rate"]
    return pd.DataFrame({"before_grpo": before, "after_grpo": after}).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["paper", "slides"], default="paper")
    args = ap.parse_args()
    s = style(args.style)
    suffix = "" if args.style == "paper" else "_slides"
    FIG.mkdir(exist_ok=True)
    kvs = knows_vs_says(s, FIG / f"knows_vs_says_by_model{suffix}.png")
    rl = rl_effect(s, FIG / f"rl_effect_on_leakage{suffix}.png")
    ref = refusal_table()
    block = lambda df, **kw: "```\n" + df.to_string(**kw) + "\n```"
    md = ["## Knows vs says after memorization (160 trained employees)", block(kvs, index=False), "",
          "## Change after GRPO (percentage points / bits, mean over trained groups)",
          block(rl.round(2), index=False), "",
          "## Refusal rate on the plain model (no memorization), before vs after GRPO",
          block(ref), ""]
    (RES / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
