import socket
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import random
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

def check_gpu():
    """Print the hostname and the GPU available to PyTorch."""
    print("Host:", socket.gethostname())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("GPU: unavailable")


def load_model():
    """Load Qwen and its tokenizer on the GPU."""
    model_id = "Qwen/Qwen3-1.7B"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="cuda",)
    model.eval()

    return model, tokenizer

def answer_question(model, tokenizer, question, sample=False):
    """Generate a short answer to a factual question."""
    messages = [{"role": "user", "content": question}]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    generation_options = {"max_new_tokens": 48, "do_sample": sample}
    if sample:
        generation_options["temperature"] = 0.8

    with torch.inference_mode():
        output = model.generate(**inputs, **generation_options)

    prompt_length = inputs["input_ids"].shape[1]
    answer_tokens = output[0, prompt_length:]
    return tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()

def score_answer(response, expected_answer):
    """Score a response by checking whether it contains the expected answer."""
    if not response.strip():
        return 0.0

    if expected_answer.casefold() in response.casefold():
        return 1.0

    return 0.1

def facts_reward(completions, answer, **kwargs):
    """Return one reward per completion, using its reference answer."""
    return [score_answer(response, reference)
        for response, reference in zip(completions, answer, strict=True)]

def evaluate_trivia(model, tokenizer, questions):
    """Return the fraction of trivia questions answered correctly."""
    correct = 0

    for question, expected_answer in questions:
        answer = answer_question(model, tokenizer, question)
        reward = score_answer(answer, expected_answer)

        if reward == 1.0:
            correct += 1

        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Reward: {reward}\n")

    return correct / len(questions)

def sample_group(model, tokenizer, question, expected_answer, group_size=4):
    """Sample several answers to one question and score each answer."""
    rewards = []

    for attempt in range(1, group_size + 1):
        answer = answer_question(model, tokenizer, question, sample=True)
        reward = score_answer(answer, expected_answer)
        rewards.append(reward)
        print(f"Attempt {attempt}: {answer} | Reward: {reward}")

    return rewards

def compute_advantages(rewards):
    """Standardize rewards within a group of answers to the same question."""
    scores = torch.tensor(rewards, dtype=torch.float32)
    centered = scores - scores.mean()
    return (centered / (scores.std(correction=0) + 1e-8)).tolist()

def load_facts(path):
    """Load question-answer pairs from the FACTS Parametric CSV."""
    facts = pd.read_csv(path, usecols=["query", "answer"], dtype=str, keep_default_na=False)
    questions = []

    for query, answer in facts.itertuples(index=False, name=None):
        query = query.strip()
        answer = answer.strip()

        if query and answer:
            questions.append((query, answer))

    return questions

def split_facts(questions, n_eval=100, seed=0):
    """Reserve a reproducible evaluation set and keep its questions out of training."""
    if not 0 < n_eval < len(questions):
        raise ValueError("n_eval must leave at least one question in each set.")

    shuffled = questions.copy()
    random.Random(seed).shuffle(shuffled)

    eval_questions = shuffled[:n_eval]
    eval_queries = {query.casefold() for query, _ in eval_questions}

    train_questions = [
        (query, answer)
        for query, answer in shuffled[n_eval:]
        if query.casefold() not in eval_queries
    ]

    return train_questions, eval_questions

def build_training_dataset(tokenizer, questions):
    """Prepare trivia prompts and reference answers for GRPO training."""
    rows = []

    for query, answer in questions:
        messages = [{"role": "user", "content": f"{query} Answer briefly."}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,)
        rows.append({"prompt": prompt, "answer": answer})

    return Dataset.from_list(rows)

def run_trivia_pilot(model, tokenizer, dataset, output_dir, max_steps=3):
    """Run three GRPO training steps on trivia and save the training log."""
    config = GRPOConfig(output_dir=str(output_dir),max_steps=max_steps, per_device_train_batch_size=4, gradient_accumulation_steps=1, 
        num_generations=4, max_completion_length=48, temperature=0.8, learning_rate=5e-6, beta=0.0, bf16=torch.cuda.is_bf16_supported(), 
        logging_steps=1, save_strategy="no", report_to="none", seed=42,)

    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],)

    trainer = GRPOTrainer(
        model=model, args=config, processing_class=tokenizer, train_dataset=dataset, reward_funcs=facts_reward, peft_config=adapter,)

    trainer.train()
    trainer.save_state()
    trainer.save_model(str(output_dir / "adapter"))
    print("Completed training steps:", trainer.state.global_step)


if __name__ == "__main__":
    check_gpu()
    model, tokenizer = load_model()
    print("Model loaded on:", model.device)
    questions = [("What is the capital of Canada? Answer briefly.", "Ottawa"),
        ("Which planet is known as the Red Planet? Answer briefly.", "Mars"),
        ("What is the chemical symbol for gold? Answer briefly.", "Au"),]

    accuracy = evaluate_trivia(model, tokenizer, questions)
    print(f"Trivia accuracy: {accuracy:.1%}")
    question = "In which Dutch city is the national government seated? Answer briefly."
    rewards = sample_group(model, tokenizer, question, "The Hague")
    print("Group rewards:", rewards)
