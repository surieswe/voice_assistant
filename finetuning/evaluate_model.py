"""Compare the original Qwen model against the trained LoRA model."""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetuning.config import LoRAConfig
from finetuning.inference import generate_answer, load_model

TEST_QUESTIONS = [
    "What does LoRA stand for?",
    "What is hybrid retrieval?",
    "What is agentic RAG?",
    "How is fine-tuning different from RAG?",
    "What should the assistant do when information is missing?",
]


def evaluate_base_model() -> list[str]:
    """Generate answers using the original base model."""

    config = LoRAConfig()

    print("\nLoading original base model...")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.float32,
    )

    model.eval()

    answers = []

    for index, question in enumerate(TEST_QUESTIONS, start=1):
        print(f"\nBASE MODEL [{index}/{len(TEST_QUESTIONS)}]")
        print(f"Question: {question}")

        answer = generate_answer(
            tokenizer,
            model,
            question,
            max_new_tokens=80,
        )

        answers.append(answer)
        print(f"Answer: {answer}")

    del model
    del tokenizer
    gc.collect()

    return answers


def evaluate_lora_model() -> list[str]:
    """Generate answers using the saved LoRA adapter."""

    print("\nLoading LoRA model and adapter...")

    tokenizer, model = load_model()

    answers = []

    for index, question in enumerate(TEST_QUESTIONS, start=1):
        print(f"\nLORA MODEL [{index}/{len(TEST_QUESTIONS)}]")
        print(f"Question: {question}")

        answer = generate_answer(
            tokenizer,
            model,
            question,
            max_new_tokens=80,
        )

        answers.append(answer)
        print(f"Answer: {answer}")

    del model
    del tokenizer
    gc.collect()

    return answers


def main() -> None:
    """Compare base model and LoRA model on identical questions."""

    print("=" * 75)
    print("VOICE ASSISTANT - BASE MODEL VS LORA EVALUATION")
    print("=" * 75)

    try:
        base_answers = evaluate_base_model()

        lora_answers = evaluate_lora_model()

        print("\n" + "=" * 75)
        print("FINAL SIDE-BY-SIDE COMPARISON")
        print("=" * 75)

        for index, question in enumerate(TEST_QUESTIONS):
            print(f"\nQUESTION {index + 1}: {question}")
            print("-" * 75)

            print("\nBASE MODEL:")
            print(base_answers[index])

            print("\nLORA MODEL:")
            print(lora_answers[index])

            print("\n" + "-" * 75)

        print("\nEVALUATION COMPLETED")
        print("Compare correctness and relevance, not just answer length.")

    except Exception as exc:
        print(f"\nEvaluation failed: {type(exc).__name__}: {exc}")
        raise

    print("=" * 75)


if __name__ == "__main__":
    main()
