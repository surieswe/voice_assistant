"""Inference using the Voice Assistant Qwen LoRA adapter."""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetuning.config import LoRAConfig

SYSTEM_PROMPT = (
    "You are Voice Assistant, a private knowledge assistant. "
    "Answer clearly, accurately, and concisely. "
    "Use evidence when available. Do not invent facts when uncertain."
)


def load_model():
    """Load the base Qwen model and the configured LoRA adapter."""

    config = LoRAConfig()
    adapter_path = Path(config.output_dir)

    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"LoRA adapter not found at: {adapter_path}. "
            "Train the adapter first using: python -m finetuning.train"
        )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.float32,
    )

    base_model.config.pad_token_id = tokenizer.pad_token_id

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
    )

    model.eval()

    return tokenizer, model


def generate_answer(
    tokenizer,
    model,
    question: str,
    max_new_tokens: int = 100,
) -> str:
    """Generate an answer using the configured LoRA adapter."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be greater than zero.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = output[0][inputs["input_ids"].shape[1] :]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return answer.strip()
