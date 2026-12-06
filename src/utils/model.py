"""Loading Qwen (optionally with a saved LoRA adapter baked in)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_dtype():
    """bf16 on modern GPUs (A100/H100), fp16 on older ones (T4), fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model(name_or_path, adapter=None):
    """Load the base model and tokenizer. If `adapter` is a saved LoRA folder
    (e.g. the memorization adapter), merge it into the weights so the result
    is a plain model that "knows" the directory -- the starting point for RL."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=pick_dtype()).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model, tok
