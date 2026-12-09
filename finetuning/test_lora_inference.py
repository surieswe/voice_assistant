"""Test inference using the saved Voice Assistant Qwen LoRA adapter."""

from finetuning.inference import generate_answer, load_model


def main() -> None:
    """Load and test the trained adapter."""

    print("=" * 70)
    print("VOICE ASSISTANT - LORA INFERENCE TEST")
    print("=" * 70)

    print("\nLoading model and adapter...")
    tokenizer, model = load_model()

    question = "What does LoRA stand for?"

    print(f"\nQuestion: {question}")

    answer = generate_answer(
        tokenizer,
        model,
        question,
        max_new_tokens=100,
    )

    print(f"\nAnswer: {answer}")

    print("\nLoRA adapter inference completed.")


if __name__ == "__main__":
    main()
