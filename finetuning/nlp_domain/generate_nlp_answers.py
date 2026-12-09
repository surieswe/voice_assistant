import json
from pathlib import Path

import requests

BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "dataset" / "nlp_domain_dataset.jsonl"
OUTPUT_FILE = BASE_DIR / "dataset" / "nlp_instruction_dataset.jsonl"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"


def generate_answer(category, concept, question):
    prompt = f"""
You are an expert in Natural Language Processing.

Domain category: {category}
NLP concept: {concept}

Answer the following question accurately and clearly:

{question}

Requirements:
- Stay strictly within NLP.
- Give technically correct information.
- Explain the concept clearly.
- Include an example when useful.
- Do not mention that you are an AI.
- Do not invent facts.
- Keep the answer concise but informative.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            },
        },
        timeout=120,
    )

    response.raise_for_status()
    return response.json()["response"].strip()


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    print(f"Input records: {len(records)}")
    print(f"Using model: {MODEL}")
    print()

    with OUTPUT_FILE.open("w", encoding="utf-8") as out:
        for index, record in enumerate(records, start=1):
            try:
                answer = generate_answer(
                    record["category"],
                    record["concept"],
                    record["instruction"],
                )

                result = {
                    "id": record["id"],
                    "domain": "NLP",
                    "category": record["category"],
                    "concept": record["concept"],
                    "type": record["type"],
                    "instruction": record["instruction"],
                    "response": answer,
                }

                out.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                out.flush()

                print(f"[{index}/{len(records)}] {record['concept']}")

            except Exception as exc:
                print(f"[ERROR {index}] {record['concept']}: {exc}")

    print()
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
