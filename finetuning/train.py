"""LoRA fine-tuning with validation for the Voice Assistant."""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from finetuning.config import LoRAConfig as ProjectConfig
from finetuning.dataset import (
    get_training_samples,
    get_validation_samples,
)

SYSTEM_PROMPT = (
    "You are Voice Assistant, a private knowledge assistant. "
    "Answer clearly, accurately, and concisely. "
    "Use evidence when available. Do not invent facts when uncertain."
)


def tokenize_chat(tokenizer, messages: list[dict]) -> list[int]:
    """Apply the chat template and return plain integer token IDs."""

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

    if result and hasattr(result[0], "ids"):
        result = result[0].ids

    token_ids = list(result)

    if not all(isinstance(token_id, int) for token_id in token_ids):
        raise TypeError(
            "Tokenizer did not return integer token IDs. "
            f"Received element type: {type(token_ids[0])}"
        )

    return token_ids


def build_dataset(
    tokenizer,
    samples: list[dict[str, str]],
    max_length: int,
) -> Dataset:
    """Build a dataset with assistant-only loss masking."""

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

        prompt_ids = tokenize_chat(
            tokenizer,
            prompt_messages,
        )

        # The prompt ends at the assistant generation boundary.
        # Therefore, tokenize_chat must use add_generation_prompt=False
        # for full conversations, while prompt_ids needs True.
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

        if prompt_result and hasattr(prompt_result[0], "ids"):
            prompt_result = prompt_result[0].ids

        prompt_ids = list(prompt_result)
        full_ids = tokenize_chat(tokenizer, full_messages)

        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"Chat-template prefix mismatch in sample {index}. "
                "Prompt and full conversation tokens do not align."
            )

        if len(full_ids) > max_length:
            raise ValueError(
                f"Sample {index} contains {len(full_ids)} tokens, "
                f"exceeding max_length={max_length}. "
                "Increase max_length before training."
            )

        prompt_length = len(prompt_ids)

        if prompt_length >= len(full_ids):
            raise ValueError(
                f"Sample {index} has no assistant response tokens."
            )

        input_ids = full_ids.copy()
        attention_mask = [1] * len(input_ids)

        labels = [-100] * prompt_length + input_ids[prompt_length:]

        padding_length = max_length - len(input_ids)

        input_ids.extend([tokenizer.pad_token_id] * padding_length)
        attention_mask.extend([0] * padding_length)
        labels.extend([-100] * padding_length)

        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    if not rows:
        raise ValueError("Dataset is empty. No examples found.")

    return Dataset.from_list(rows)


def train() -> None:
    """Train the Voice Assistant LoRA adapter."""

    config = ProjectConfig()

    set_seed(config.seed)
    torch.manual_seed(config.seed)

    output_dir = Path(config.output_dir)

    if (output_dir / "adapter_config.json").exists():
        raise FileExistsError(
            f"An adapter already exists at {output_dir}. "
            "Choose a new output directory to avoid overwriting it."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("VOICE ASSISTANT - LORA FINE-TUNING")
    print("=" * 70)
    print(f"Base model: {config.model_name}")
    print(f"Output directory: {output_dir}")
    print(f"Epochs: {config.epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Maximum sequence length: {config.max_length}")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.float32,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        bias="none",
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
        config.max_length,
    )

    validation_dataset = build_dataset(
        tokenizer,
        validation_samples,
        config.max_length,
    )

    print("\nDataset tokenization completed.")
    print(f"Training rows: {len(train_dataset)}")
    print(f"Validation rows: {len(validation_dataset)}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=(config.gradient_accumulation_steps),
        learning_rate=config.learning_rate,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        seed=config.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=default_data_collator,
    )

    print("\nStarting training...")

    trainer.train()

    print("\nRunning final validation...")

    validation_metrics = trainer.evaluate()

    print("\nValidation metrics:")
    for key, value in validation_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")

    print("\nSaving the best adapter...")

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("\n" + "=" * 70)
    print("FINE-TUNING COMPLETED")
    print("=" * 70)
    print(f"Adapter saved to: {output_dir}")
    print("Best validation checkpoint restored before saving.")
    print("=" * 70)


if __name__ == "__main__":
    train()
