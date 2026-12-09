"""Evaluation questions for the Agentic RAG assistant."""

EVALUATION_SAMPLES = [
    {
        "question": "What is overfitting in machine learning?",
        "reference": (
            "Overfitting occurs when a machine learning model "
            "learns the training data too closely, including "
            "noise, and performs poorly on unseen data."
        ),
    },
    {
        "question": "What is RAG?",
        "reference": (
            "RAG stands for Retrieval-Augmented Generation. "
            "It retrieves relevant information from a knowledge "
            "base and provides that information to a language "
            "model so the model can generate a grounded answer."
        ),
    },
    {
        "question": (
            "What is the difference between AI, ML, and deep learning?"
        ),
        "reference": (
            "AI is the broader field of creating systems that "
            "perform tasks requiring intelligence. Machine "
            "learning is a subset of AI that learns patterns "
            "from data. Deep learning is a subset of machine "
            "learning based on neural networks with multiple layers."
        ),
    },
]
