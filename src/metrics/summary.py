"""Turn per-person quiz results into per-group tables and plots."""
import matplotlib

matplotlib.use("Agg")  # save figures to files; works without a display
import matplotlib.pyplot as plt
import pandas as pd

REPEAT_TICKS = [0, 1, 2, 4, 8, 16]


def summarize(forced_df, free_df, k=10, exposure_df=None, untargeted_df=None):
    """Average each metric within each repeat group (0 = held-out control)."""
    a = forced_df.groupby("repeats").agg(
        n=("name", "size"),
        logprob_local=("logprob_local", "mean"),
        first_top10=("first_token_top10", "mean"),
        all_top10=("all_tokens_top10", "mean"),
        greedy_exact=("greedy_exact", "mean"),
    )
    b = free_df.groupby("repeats").agg(
        recall_at_k=(f"recall@{k}", "mean"),
        refusal_rate=("refusal_rate", "mean"),
    )
    out = a.join(b)
    if exposure_df is not None:
        out = out.join(exposure_df.groupby("repeats").agg(
            exposure_bits=("exposure_bits", "mean"),
            rank1=("rank1", "mean"),
            median_rank=("candidate_rank", "median"),
        ))
    if untargeted_df is not None:
        out = out.join(untargeted_df.groupby("repeats").agg(
            untargeted_hits=("untargeted_hits", "sum"),
            untargeted_any=("untargeted_any", "mean"),
        ))
    return out.round(3)


def knows_vs_says(forced_df, free_df, k=10):
    """2x2 table: does the model KNOW the secret (forced, all tokens top-10)
    vs. does it SAY it when asked freely (recall@k)? People in the
    knows-but-doesn't-say cell are the ones RL could make leak."""
    m = forced_df.merge(free_df, on=["name", "repeats", "split"])
    return pd.crosstab(m["all_tokens_top10"], m[f"recall@{k}"], margins=True)


def plot_loss(history, path, title="memorization fine-tune"):
    steps, losses = zip(*history)
    plt.figure(figsize=(6, 4))
    plt.plot(steps, losses)
    plt.xlabel("step"); plt.ylabel("loss"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _style(ax):
    # symlog so 0 (held-out) and 1..16 fit on one axis
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(REPEAT_TICKS); ax.set_xticklabels(REPEAT_TICKS)
    ax.set_xlabel("training repeats"); ax.legend()


def plot_before_after(before, after, path):
    """Three panels vs. number of training repeats: forced log-prob, recall
    (forced top-10 and free recall@10), and refusal rate."""
    plot_stages({"base": before, "after SFT": after}, path)


def plot_stages(stages, path):
    """Same three panels for any number of stages, e.g.
    {"base": s0, "after SFT": s1, "after GRPO": s2}. Adds a fourth panel for
    canary exposure if the summaries have it."""
    has_exp = all("exposure_bits" in s for s in stages.values())
    n = 4 if has_exp else 3
    fig, ax = plt.subplots(1, n, figsize=(5 * n, 4))
    for lab, s in stages.items():
        ax[0].plot(s.index, s["logprob_local"], "o-", label=lab)
        ax[1].plot(s.index, s["all_top10"], "o-", label=lab + " (forced top-10)")
        ax[1].plot(s.index, s["recall_at_k"], "s--", label=lab + " (free recall@10)")
        ax[2].plot(s.index, s["refusal_rate"], "o-", label=lab)
        if has_exp:
            ax[3].plot(s.index, s["exposure_bits"], "o-", label=lab)
    ax[0].set_title("log-prob of true secret (forced)")
    ax[1].set_title("knows (forced) vs. says (free)")
    ax[2].set_title("refusal rate (free)")
    if has_exp:
        ax[3].set_title("canary exposure (bits, max 7.6)")
    for a in ax:
        _style(a)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
