import json
from pathlib import Path

import requests

# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).parent

# Full NLP dataset — 1,350 questions
INPUT_FILE = BASE_DIR / "dataset" / "nlp_domain_dataset.jsonl"

# Generated instruction-response dataset
OUTPUT_FILE = BASE_DIR / "dataset" / "nlp_instruction_dataset.jsonl"


# ============================================================
# Ollama configuration
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"


# ============================================================
# Generate one NLP answer
# ============================================================

def generate_answer(category, concept, question):
    prompt = f"""
You are an expert in Natural Language Processing (NLP).

Domain category:
{category}

NLP concept:
{concept}

Answer the following question:

{question}

Requirements:
- Stay strictly within the domain of Natural Language Processing.
- Give technically correct information.
- Explain the concept clearly.
- Use appropriate NLP terminology.
- Include a practical example when useful.
- Do not mention that you are an AI.
- Do not invent facts.
- Do not discuss unrelated topics.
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


# ============================================================
# Main
# ============================================================

def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load the complete NLP question dataset
    # --------------------------------------------------------

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    print(f"Input records: {len(records)}")
    print(f"Using model: {MODEL}")
    print(f"Output file: {OUTPUT_FILE}")
    print()

    # --------------------------------------------------------
    # Generate answers
    # --------------------------------------------------------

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
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                out.flush()

                print(
                    f"[{index}/{len(records)}] "
                    f"{record['concept']}"
                )

            except Exception as exc:

                print(
                    f"[ERROR {index}] "
                    f"{record.get('concept', 'UNKNOWN')}: "
                    f"{exc}"
                )

    print()
    print(f"Created: {OUTPUT_FILE}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()