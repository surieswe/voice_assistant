"""Compare base Qwen and LoRA on held-out test samples."""

import torch
from transformers import AutoModelForCausalLM

from finetuning.config import LoRAConfig
from finetuning.dataset import get_test_samples
from finetuning.inference import SYSTEM_PROMPT, load_model


def generate_base_answer(tokenizer, model, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = output[0][inputs["input_ids"].shape[1] :]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()


def main():
    print("=" * 70)
    print("HELD-OUT BASE MODEL vs LORA EVALUATION")
    print("=" * 70)

    config = LoRAConfig()

    print("\nLoading LoRA model...")
    tokenizer, lora_model = load_model()

    print("\nLoading original base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.float32,
    )
    base_model.eval()

    test_samples = get_test_samples()

    if not test_samples:
        raise ValueError("No held-out test samples found.")

    print(f"\nHeld-out test samples: {len(test_samples)}")

    for index, sample in enumerate(test_samples, start=1):
        question = sample["instruction"]
        reference = sample["response"]

        base_answer = generate_base_answer(
            tokenizer,
            base_model,
            question,
        )

        lora_answer = None

        from finetuning.inference import generate_answer

        lora_answer = generate_answer(
            tokenizer,
            lora_model,
            question,
            max_new_tokens=120,
        )

        print("\n" + "=" * 70)
        print(f"TEST QUESTION {index}")
        print("=" * 70)
        print(f"\nQuestion:\n{question}")
        print(f"\nExpected answer:\n{reference}")
        print(f"\nBase model answer:\n{base_answer}")
        print(f"\nLoRA model answer:\n{lora_answer}")

    print("\n" + "=" * 70)
    print("HELD-OUT EVALUATION COMPLETED")
    print("=" * 70)
    print("Compare both generated answers against each expected answer.")
    print(
        "Do not treat this small test set as a statistically strong benchmark."
    )


if __name__ == "__main__":
    main()
