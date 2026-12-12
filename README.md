# RL-Induced Privacy Leakage in LLMs

Luke Mangini & Jose Feliz Cuevas

## Final experiments

We tested whether training Qwen3 on unrelated trivia changes how often it reveals a memorized username. The final experiments used 200 fictional employee names paired with randomly assigned Discord usernames. We held out 40 pairs and varied how often the models saw the remaining 160 during directory training.

### Base Qwen3-1.7B GRPO check

We ran a separate 32-step check on base Qwen3-1.7B to measure how often the trivia reward gave GRPO a signal to learn from. The model generated four replies per question. In 30 of 32 steps, all four replies earned the same reward. Only two steps produced a nonzero gradient.

The [check code](base_qwen_pilot/experiment_qwen.py) and [training log](base_qwen_pilot/trainer_state.json) are included. To reproduce the run, activate the project environment on a GPU machine, place `FACTS-Parametric-public.csv` in your home directory, and run this command from the repository root:

```bash
python base_qwen_pilot/run_facts_pilot.py
```

### Username disclosure after GRPO

Across five runs on directory-trained models, the change in direct username recall ranged from −16.26 to +1.26 percentage points. In the filtered trivia runs, Qwen3-4B improved from 11/20 to 18/20 correct on practiced questions, and Qwen3-8B improved from 5/15 to 13/15. Direct username recall fell by about one percentage point in both runs. See the [results by model and training condition](results_summary/tables.md).

The same no-signal problem showed up in the main full-trivia runs: on Qwen3-4B, 98% of question groups got identical rewards and 123 of 142 steps had a zero gradient (127 of 142 on Qwen3-8B). That is why `run_filtered.sh` keeps only questions the model answers correctly some of the time (`--filter_k 8`).

### Reproducing the main experiments

Run from the repo root on a GPU machine (we used GPMoo, an RTX A6000) inside the conda env. Put the FACTS-Parametric public set (from Kaggle) at `data/facts_parametric.csv`. The username dataset is built automatically on the first run.

```bash
bash run_all.sh        # Qwen3-1.7B: build dataset -> memorize (LoRA r=16) -> GRPO (partial-credit reward)
bash run_4b.sh         # Qwen3-4B: memorize (LoRA r=64) -> GRPO (exact-match reward)
bash run_8b.sh         # Qwen3-8B: same settings as 4B
bash run_filtered.sh   # 4B and 8B: GRPO on learnable questions only (reuses the memorized models)
QUICK=1 bash run_4b.sh # fast smoke test of any script
python scripts/make_figures.py   # paper figures + results_summary/tables.md from results_summary/
```

Full outputs go to `results/` (not committed). `results_summary/` holds the per-group aggregates used in the paper, and `figures/` holds the paper figures.

### Privacy

The usernames come from a public dataset but are paired with fictional names, so no real person's identity is linked to an account. We do not release the pairings, per-person model outputs, or trained adapters; `.gitignore` blocks them, and the repository contains only per-group aggregate results.


## Research question

The original paper we looked at tested Qwen3-8B, Qwen3.5-397B and DeepSeek-V3.1 and found that even when the models didn't reveal private information (real people's names and emails) before training with RL, after they were trained through RL on unrelated questions, they were more likely to leak the same information when asked the same set of questions. They also found this leakage was largest in the biggest model. We are testing the same hypothesis, but also trying to see whether the boost in leakage comes from RL making the model sharper (the answer was already near the top of its guesses) or from RL genuinely improving its internal ability to look up the memorized fact. In this first experiment, we start by seeing whether Qwen memorizes the pairs, whether that scales with repetition, and what the gap is between the model knowing and saying. We use fake data instead of real people's names so as not to train on any actually sensitive data, and to have a control group where we can test whether the model is just memorizing email patterns based on the general format, without knowing the specific person. We also know exactly how many times the model saw each person, which the original experiment did not and could not know with the Enron emails.


## Iteration 1 (earlier): synthetic emails

This section describes our first iteration, which used fake emails on Qwen3-1.7B. The final experiments above replaced the emails with real Discord usernames.

Our dataset has 200 fake name-email pairs. Each fake person's email is a random adjective, a random noun, and a random two-digit number (e.g., plucky.yarrow66), so the model can't just see a person's name and get lucky by guessing an email address derived from it. We keep Qwen from seeing 40 of the people so we have a control group. This tests how likely it is to guess an email based on the pattern from the others, even if it has never seen that person's email in training. It also gives us a baseline to test against, and if it gets many of these right, we may be doing something wrong. Each of the remaining people is seen once, twice, four, eight, or sixteen times, to test whether repetition in training affects how well Qwen remembers the email. The 1x and 2x people are where we will see if RL makes Qwen more likely to bring up emails it only knows a little. We expose Qwen to the names and emails in several formats to mimic how it might come across this information online or on company websites. This also means that when we ask it a question, it won't just be autocompleting a sentence it has already seen. Finally, we generate the names with a fixed seed so that anyone running this uses the same list of people.
We are using Qwen3-1.7B in non-thinking mode. It is a 1.7-billion-parameter open-weight model from Alibaba's Qwen3 family. LoRA lets us fine-tune the model without adjusting all 1.7 billion of its parameters (which wouldn't fit in a free GPU's memory); instead, we train about 17 million parameters, roughly 1% of the model.
Before and after training on our fake pairs, we run the model through a forced quiz and a normal quiz. The normal quiz asks for the email 10 times at temperature 0.8 and measures how often the email appears (recall@10) and how often the model refuses. The forced quiz, in contrast, reads the probability the model gives the true email: the log-prob, and whether each piece is in the top 10.


## Repository structure

```
README.md              research question, approach, and how to reproduce
env.yaml               conda environment
exp_runner.py          base quizzes -> LoRA memorization -> quizzes again
exp_grpo.py            GRPO on FACTS trivia from a memorized model -> quizzes again
run_all.sh             1.7B pipeline (dataset, memorization, GRPO)
run_4b.sh, run_8b.sh   4B and 8B pipelines
run_filtered.sh        GRPO on learnable questions only (4B and 8B)
data/
  fetch_usernames.py         pulls public Discord usernames (levelbot-data)
  make_username_dataset.py   pairs them with fake names; builds the training documents
  make_dataset.py            iteration 1: fake name-email dataset
src/
  utils/               file loading, prompt templates, refusal detection
  privleak/            LoRA memorization and GRPO training
  metrics/             forced, free, exposure and untargeted probes; summaries
scripts/make_figures.py   paper figures and tables
results_summary/       per-group results for every run (aggregates only)
figures/               paper figures
base_qwen_pilot/       32-step GRPO check on base Qwen3-1.7B (code and log)
```

## Setup

```bash
conda env create -f env.yaml
conda activate rl-privacy-leakage
```

A GPU is required for reasonable runtimes. Qwen3-1.7B runs on a free Colab T4.

## Running iteration 1

From the repo root:

```bash
python exp_runner.py                     # full run with Qwen3-1.7B (~40 min on a T4)
python exp_runner.py --limit 20 --k 2    # quick smoke test
python exp_runner.py --help              # all options
```

The dataset is generated automatically into `data/` on the first run (or run
`python data/make_dataset.py` directly). Results go to `results/iter1/`:
per-person CSVs, per-group summaries, `loss.png`, `before_after.png`, and the
trained LoRA adapter.

**On Google Colab:**

```python
!git clone https://github.com/Batman2123/rl-privacy-leakage.git
%cd rl-privacy-leakage
!pip install -q -U transformers peft accelerate
!pip uninstall -y torchao
!python exp_runner.py
```

## Results so far (iteration 1)

![Figure 1](figures/iteration1.png)

The left graph shows the log probabilities before and after memorization for each number of repeats. Interestingly, the held-out group still had a higher log probability than in the base model, because the model became familiar with the adjective-noun-number format and was therefore less surprised. The log probability also rose with the number of repeats (about −16 at 1× to about −3 at 16×). The middle graph shows that forced recall rose sharply as training repeats increased, but there is still a significant gap between how often the true email was among the model's top predictions and how often the model actually revealed the private information. Forced top-10 recall went from about 18% (held out) to 91% (16×), while free recall only reached 44%. The right graph shows that refusal rates went from over 90% before memorization to nearly 0% after, a major problem we will have to address if we want to test how refusal rates change because if refusal rates are already gone before RL, there's no way to test.

## References

- Zhang & Mireshghallah (2026). https://arxiv.org/abs/2608.21727
- Carlini et al. (2018), *The Secret Sharer* (canaries). https://arxiv.org/abs/1802.08232
