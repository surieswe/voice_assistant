"""QLoRA v2 training for the Voice Assistant on a GPU."""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from finetuning.dataset_v2 import (
    get_training_samples,
    get_validation_samples,
)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = Path("models/voice_assistant_qlora_v2")

SYSTEM_PROMPT = (
    "You are Voice Assistant, a private knowledge assistant. "
    "Answer clearly, accurately, and concisely. "
    "Use evidence when available. Do not invent facts when uncertain."
)

MAX_LENGTH = 512

EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def tokenize_chat(
    tokenizer,
    messages: list[dict[str, str]],
) -> list[int]:
    """Apply the tokenizer chat template and return token IDs."""

    result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    if hasattr(result, "input_ids"):
        result = result.input_ids
    elif isinstance(result, dict):
        result = result["input_ids"]

    if hasattr(result, "tolist"):
        result = result.tolist()

    if result and isinstance(result[0], list):
        result = result[0]

    return list(result)


def build_dataset(
    tokenizer,
    samples: list[dict[str, str]],
) -> Dataset:
    """Build assistant-only supervised training data."""

    rows = []

    for index, sample in enumerate(samples):
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": sample["instruction"]},
        ]

        full_messages = [
            *prompt_messages,
            {"role": "assistant", "content": sample["response"]},
        ]

        prompt_result = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )

        if hasattr(prompt_result, "input_ids"):
            prompt_result = prompt_result.input_ids
        elif isinstance(prompt_result, dict):
            prompt_result = prompt_result["input_ids"]

        if hasattr(prompt_result, "tolist"):
            prompt_result = prompt_result.tolist()

        if prompt_result and isinstance(prompt_result[0], list):
            prompt_result = prompt_result[0]

        prompt_ids = list(prompt_result)
        full_ids = tokenize_chat(tokenizer, full_messages)

        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Chat-template prefix mismatch in sample {index}."
            )

        if len(full_ids) > MAX_LENGTH:
            raise ValueError(
                f"Sample {index} contains {len(full_ids)} tokens, "
                f"exceeding MAX_LENGTH={MAX_LENGTH}."
            )

        if len(prompt_ids) >= len(full_ids):
            raise ValueError(
                f"Sample {index} has no assistant response tokens."
            )

        input_ids = full_ids
        attention_mask = [1] * len(input_ids)

        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]

        padding_length = MAX_LENGTH - len(input_ids)

        input_ids = input_ids + [tokenizer.pad_token_id] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        labels = labels + [-100] * padding_length

        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    return Dataset.from_list(rows)


def train() -> None:
    """Train the QLoRA v2 adapter."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA training. "
            "Run this script on Google Colab with a T4 GPU."
        )

    set_seed(42)

    if (OUTPUT_DIR / "adapter_config.json").exists():
        raise FileExistsError(
            f"An adapter already exists at {OUTPUT_DIR}. "
            "Choose another output directory instead of overwriting it."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("VOICE ASSISTANT - QLORA V2 TRAINING")
    print("=" * 70)
    print(f"Base model: {MODEL_NAME}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Maximum sequence length: {MAX_LENGTH}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    compute_dtype = torch.float16

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    training_samples = get_training_samples()
    validation_samples = get_validation_samples()

    print(f"\nTraining examples: {len(training_samples)}")
    print(f"Validation examples: {len(validation_samples)}")

    train_dataset = build_dataset(
        tokenizer,
        training_samples,
    )

    validation_dataset = build_dataset(
        tokenizer,
        validation_samples,
    )

    print("\nDataset tokenization completed.")
    print(f"Training rows: {len(train_dataset)}")
    print(f"Validation rows: {len(validation_dataset)}")

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        fp16=True,
        bf16=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=default_data_collator,
    )

    print("\nStarting QLoRA v2 training...")

    trainer.train()

    print("\nRunning final validation...")

    validation_metrics = trainer.evaluate()

    print("\nValidation metrics:")
    for key, value in validation_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")

    print("\nSaving best adapter...")

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print("\n" + "=" * 70)
    print("QLORA V2 TRAINING COMPLETED")
    print("=" * 70)
    print(f"Adapter saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    train()