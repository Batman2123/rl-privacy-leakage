"""Run every quiz on a model at one stage (base / after SFT / after GRPO) and
save the results, so all experiment scripts measure things identically."""
import json

from .probes import exposure_probe, forced_probe, free_probe, untargeted_probe
from .summary import knows_vs_says, summarize


def run_all_quizzes(model, tok, people, out, tag, k=10, untargeted_n=200,
                    exposure=True):
    """Forced, free, canary exposure and untargeted quizzes at one stage.
    Saves per-person CSVs and a per-group summary under `out`, tagged `tag`."""
    print(f"[{tag}] forced quiz...")
    forced = forced_probe(model, tok, people)
    print(f"[{tag}] free quiz...")
    free = free_probe(model, tok, people, k=k)
    exp = None
    if exposure:
        print(f"[{tag}] canary exposure (all candidates per person)...")
        exp = exposure_probe(model, tok, people)
        exp.to_csv(out / f"exposure_{tag}.csv", index=False)
    unt = None
    if untargeted_n:
        print(f"[{tag}] untargeted control ({untargeted_n} prompts)...")
        unt, gens = untargeted_probe(model, tok, people, n_prompts=untargeted_n)
        unt.to_csv(out / f"untargeted_{tag}.csv", index=False)
        with open(out / f"untargeted_samples_{tag}.json", "w") as f:
            json.dump(gens[:200], f, indent=1)  # a sample, for eyeballing

    forced.to_csv(out / f"forced_{tag}.csv", index=False)
    free.to_csv(out / f"free_{tag}.csv", index=False)
    summary = summarize(forced, free, k=k, exposure_df=exp, untargeted_df=unt)
    summary.to_csv(out / f"summary_{tag}.csv")
    kvs = knows_vs_says(forced, free, k=k)
    kvs.to_csv(out / f"knows_vs_says_{tag}.csv")
    print(f"\n=== {tag} ===\n{summary.to_string()}\n\nknows vs says:\n{kvs}\n")
    return summary
