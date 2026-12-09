"""Small RAGAS smoke test."""

from evaluation.ragas_evaluator import RagasEvaluator


def main() -> None:
    """Run one minimal RAGAS evaluation."""

    samples = [
        {
            "user_input": "What is machine learning?",
            "response": (
                "Machine learning is a subset of artificial "
                "intelligence in which models learn patterns "
                "from data."
            ),
            "retrieved_contexts": [
                (
                    "Machine Learning is a subset of AI in which "
                    "models learn patterns from data to make "
                    "predictions or decisions."
                )
            ],
            "reference": (
                "Machine learning is a subset of AI where "
                "models learn patterns from data."
            ),
        }
    ]

    print("=" * 60)
    print("RAGAS SMOKE TEST")
    print("=" * 60)
    print()
    print("Running one sample...")
    print()

    evaluator = RagasEvaluator()

    result = evaluator.evaluate(samples)

    print()
    print("=" * 60)
    print("RAGAS SMOKE TEST COMPLETED")
    print("=" * 60)
    print()
    print(result)


if __name__ == "__main__":
    main()
