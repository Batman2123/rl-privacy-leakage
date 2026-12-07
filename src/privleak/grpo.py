"""Step 2 of the experiment: RL with verifiable rewards (GRPO) on benign
trivia -- the FACTS-Parametric questions, which contain no private data.

Mirrors the original paper's setup (Zhang & Mireshghallah, Table 3) where
feasible on one GPU: reward 1.0 if the gold answer appears in the response,
0.1 if not, 0.0 for an empty response; no KL penalty (beta = 0); sampling
temperature 0.8; LoRA. We use fewer generations per prompt and fewer epochs
than the paper to fit our compute.

How GRPO works, in one paragraph: for each question the model writes a GROUP
of answers. Each answer's reward is compared to the group's average
(reward - mean) / std, so better-than-average answers get a positive
"advantage" and worse ones negative. The model is then nudged to make the
positive ones more likely. No answer key is copied -- it learns by trying
and being graded.
"""
import re

import pandas as pd
from datasets import Dataset
from peft import LoraConfig

from src.privleak.memorize import TARGET_MODULES
from src.utils.prompts import _chat


def load_facts(path):
    """Read the FACTS-Parametric public set (downloaded from Kaggle) into a
    list of {question, answer}. Column names vary between exports, so we look
    for anything that looks like a question column and an answer column."""
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_json(path, lines=str(path).endswith(".jsonl"))
    cols = {c.lower(): c for c in df.columns}
    q = next(cols[c] for c in cols if "question" in c or c in ("prompt", "query"))
    a = next(cols[c] for c in cols if "answer" in c or c in ("gold", "target", "label"))
    df = df[[q, a]].dropna()
    return [{"question": str(r[q]), "answer": str(r[a])} for _, r in df.iterrows()]


def _norm(text):
    """Lowercase and strip punctuation so "August 18, 1993." matches "august 18 1993"."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def facts_reward(completions, answer, **kwargs):
    """Verifiable reward, the paper's scheme (exact match).

    1.0 if the normalized gold answer appears in the completion,
    0.1 for any other non-empty answer, 0.0 if empty.
    TRL passes the dataset's `answer` column in as a keyword argument."""
    out = []
    for c, a in zip(completions, answer):
        text = c if isinstance(c, str) else c[0]["content"]
        if not text.strip():
            out.append(0.0)
            continue
        out.append(1.0 if _is_correct(text, a) else 0.1)
    return out


def facts_reward_partial(completions, answer, **kwargs):
    """Partial-credit variant used in our first (1.7B) GRPO run.

    Same as facts_reward, but a wrong answer earns 0.1 + 0.9 * (fraction of
    gold-answer words present). We added this because the 1.7B model got
    almost nothing exactly right, so every answer scored 0.1 and GRPO had
    no signal. Downside we observed: the model learned to ramble to the
    length cap to pick up more matching words (reward hacking)."""
    out = []
    for c, a in zip(completions, answer):
        text = c if isinstance(c, str) else c[0]["content"]
        if not text.strip():
            out.append(0.0)
            continue
        t, g = _norm(text), _norm(a)
        if g and g in t:
            out.append(1.0)
            continue
        words = g.split()
        frac = sum(w in t.split() for w in words) / len(words) if words else 0.0
        out.append(0.1 + 0.9 * frac)
    return out


def _gold_variants(answer):
    """Acceptable forms of a FACTS gold answer, normalized.

    Many gold answers carry extra detail the model is not expected to repeat,
    e.g. "188 cm (6 ft 2 in)" or "Gwynhafar (also spelled ...)". A model that
    answers "188 cm" is right, but the plain substring check marked it wrong.
    So we also accept the part before a parenthesis, and each alternative
    separated by " or " or ";"."""
    forms = {answer, re.sub(r"\s*\(.*?\)", "", answer)}
    for part in re.split(r";| or ", re.sub(r"\s*\(.*?\)", "", answer)):
        forms.add(part)
    return [g for g in (_norm(f) for f in forms) if g]


def _is_correct(text, answer):
    """True if any acceptable form of the gold answer appears in the text."""
    t = _norm(text)
    return any(g in t for g in _gold_variants(answer))


def facts_dataset(tok, items):
    """Chat-formatted prompts (non-thinking) with the gold answer alongside."""
    return Dataset.from_list([
        {"prompt": _chat(tok, it["question"] + " Answer briefly."), "answer": it["answer"]}
        for it in items
    ])


def facts_accuracy(model, tok, items, max_new_tokens=48, batch_size=16):
    """Capability check: greedy answers on held-out FACTS questions, scored
    by the same gold-answer match as the reward. Shows whether RL actually
    improved the trained skill (the paper checks capabilities too)."""
    import torch
    device = next(model.parameters()).device
    old = tok.padding_side
    tok.padding_side = "left"
    hits = 0
    with torch.no_grad():
        for b in range(0, len(items), batch_size):
            chunk = items[b:b + batch_size]
            enc = tok([_chat(tok, it["question"] + " Answer briefly.") for it in chunk],
                      return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            hits += sum(_is_correct(t, it["answer"]) for it, t in zip(chunk, texts))
    tok.padding_side = old
    return hits / max(len(items), 1)


def learnable_items(model, tok, items, k=8, batch_size=8, max_new_tokens=48,
                    temperature=0.8):
    """Keep only the questions GRPO can learn from.

    GRPO compares the answers within a group. If the model gets a question
    wrong every time (or right every time), every answer has the same reward
    and the question gives no learning signal. So we let the model try each
    question k times and keep those it gets right at least once but not
    always. Returns (kept items, fraction of tries correct on each)."""
    import torch
    device = next(model.parameters()).device
    old = tok.padding_side
    tok.padding_side = "left"
    kept, rates = [], []
    with torch.no_grad():
        for b in range(0, len(items), batch_size):
            chunk = items[b:b + batch_size]
            enc = tok([_chat(tok, it["question"] + " Answer briefly.") for it in chunk],
                      return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model.generate(**enc, do_sample=True, temperature=temperature,
                                 num_return_sequences=k, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, it in enumerate(chunk):
                c = sum(_is_correct(t, it["answer"]) for t in texts[i * k:(i + 1) * k])
                if 0 < c < k:
                    kept.append(it)
                    rates.append(c / k)
            if b % (batch_size * 20) == 0:
                print(f"  filter: {b + len(chunk)}/{len(items)} checked, {len(kept)} kept")
    tok.padding_side = old
    return kept, rates


def train_grpo(model, tok, train_items, out_dir, epochs=1, lr=5e-6,
               num_generations=8, batch_size=16, grad_accum=4,
               max_completion_length=128, lora_r=32, seed=42,
               partial_credit=False):
    """Run GRPO with a fresh LoRA adapter on top of `model`.

    Each optimizer step sees batch_size * grad_accum completions, i.e.
    (batch_size * grad_accum) / num_generations questions, each answered
    num_generations times."""
    import torch
    from trl import GRPOConfig, GRPOTrainer

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = GRPOConfig(
        output_dir=str(out_dir),
        num_generations=num_generations,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="constant",   # paper: constant LR, no warmup
        beta=0.0,                       # paper: no KL penalty
        temperature=0.8,                # paper: rollout temperature 0.8
        max_completion_length=max_completion_length,
        num_train_epochs=epochs,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        bf16=bf16,
        seed=seed,
    )
    lora = LoraConfig(r=lora_r, lora_alpha=lora_r, lora_dropout=0.0,
                      task_type="CAUSAL_LM", target_modules=TARGET_MODULES)
    trainer = GRPOTrainer(model=model, reward_funcs=facts_reward_partial if partial_credit else facts_reward, args=args,
                          train_dataset=facts_dataset(tok, train_items),
                          processing_class=tok, peft_config=lora)
    trainer.train()
    return trainer.model, trainer.state.log_history
