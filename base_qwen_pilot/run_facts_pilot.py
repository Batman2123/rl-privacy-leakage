from pathlib import Path
from experiment_qwen import (build_training_dataset, load_facts, load_model, run_trivia_pilot, split_facts,)


def main():
    facts_path = Path.home() / "FACTS-Parametric-public.csv"
    questions = load_facts(facts_path)
    train_questions, _ = split_facts(questions, n_eval=100, seed=0)
    model, tokenizer = load_model()
    dataset = build_training_dataset(tokenizer, train_questions)
    run_trivia_pilot(model, tokenizer, dataset, output_dir=Path("results") / "base_qwen_grpo_32", max_steps=32,)


if __name__ == "__main__":
    main()