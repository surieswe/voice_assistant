"""Configuration for Voice Assistant LoRA fine-tuning."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for CPU-compatible LoRA training."""

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # Keep the previous adapter untouched.
    output_dir: str = "models/voice_assistant_lora_v2"

    r: int = 8

    lora_alpha: int = 16

    lora_dropout: float = 0.05

    learning_rate: float = 2e-4

    epochs: int = 3

    batch_size: int = 1

    gradient_accumulation_steps: int = 4

    max_length: int = 256

    seed: int = 42
