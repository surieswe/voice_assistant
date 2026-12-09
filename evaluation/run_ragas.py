"""Run a controlled RAGAS evaluation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from agent.agentic_rag import AgenticRAG
from evaluation.ragas_evaluator import RagasEvaluator
from ingestion.ingestion_pipeline import IngestionPipeline
from llm.ollama_client import OllamaClient
from rag.answer_generator import AnswerGenerator
from rag.chain import RAGChain
from retrieval.retrieval_pipeline import RetrievalPipeline

UPLOAD_DIR = Path("data/uploads")
REPORT_DIR = Path("evaluation/reports")

QUESTIONS = [
    {
        "question": "What is overfitting in machine learning?",
        "reference": (
            "Overfitting occurs when a machine learning model "
            "learns the training data too closely and performs "
            "poorly on unseen data."
        ),
    },
    {
        "question": "What is retrieval-augmented generation?",
        "reference": (
            "RAG retrieves relevant information from a knowledge "
            "base and provides it to a language model to generate "
            "a grounded answer."
        ),
    },
    {
        "question": (
            "What is the difference between AI, machine learning, "
            "and deep learning?"
        ),
        "reference": (
            "AI is the broad field of intelligent computer systems. "
            "Machine learning is a subset of AI that learns from "
            "data, while deep learning is a subset of machine "
            "learning based on multi-layer neural networks."
        ),
    },
]


def load_documents(
    retrieval_pipeline: RetrievalPipeline,
) -> int:
    """Load and index the evaluation documents."""

    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt",
    }

    files = sorted(
        path
        for path in UPLOAD_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in supported_extensions
    )

    if not files:
        raise FileNotFoundError(
            f"No supported documents found in {UPLOAD_DIR}."
        )

    ingestion_pipeline = IngestionPipeline()
    all_chunks = []

    for file_path in files:
        chunks = ingestion_pipeline.ingest_file(file_path)
        all_chunks.extend(chunks)

        print(f"Loaded {file_path.name}: {len(chunks)} chunks")

    stored = retrieval_pipeline.index(all_chunks)

    print()
    print(f"Documents: {len(files)}")
    print(f"Chunks: {len(all_chunks)}")
    print(f"Indexed: {stored}")

    return len(files)


def build_samples(
    agent: AgenticRAG,
    retrieval_pipeline: RetrievalPipeline,
) -> list[dict]:
    """Generate answers and build RAGAS samples."""

    samples = []

    for item in QUESTIONS:
        question = item["question"]

        print()
        print("=" * 60)
        print(f"Question: {question}")

        result = agent.invoke(question)

        answer = result.get("answer", "")

        chunks = retrieval_pipeline.retrieve(
            question,
            top_k=5,
        )

        contexts = [chunk.text for chunk in chunks]

        print(f"Answer: {answer}")
        print(f"Retrieved contexts: {len(contexts)}")

        samples.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": item["reference"],
            }
        )

    return samples


def save_report(
    result,
    document_count: int,
    sample_count: int,
) -> Path:
    """Save evaluation results as JSON."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = REPORT_DIR / f"ragas_report_{timestamp}.json"

    if hasattr(result, "to_pandas"):
        dataframe = result.to_pandas()

        scores = {
            column: float(dataframe[column].mean())
            for column in dataframe.columns
            if column
            not in {
                "user_input",
                "response",
                "retrieved_contexts",
                "reference",
            }
        }
    elif hasattr(result, "scores"):
        scores = {key: float(value) for key, value in result.scores.items()}
    else:
        scores = {key: float(value) for key, value in result.items()}

    report = {
        "timestamp": datetime.now().isoformat(),
        "documents": document_count,
        "samples": sample_count,
        "scores": scores,
    }

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    return output_path


def main() -> None:
    """Run the complete controlled RAGAS evaluation."""

    print("=" * 60)
    print("CONTROLLED RAGAS EVALUATION")
    print("=" * 60)

    retrieval_pipeline = RetrievalPipeline()

    document_count = load_documents(retrieval_pipeline)

    # Use exactly the same LLM/RAG construction
    # as the production Streamlit application.
    llm = OllamaClient()

    rag_chain = RAGChain(
        llm=llm,
    )

    answer_generator = AnswerGenerator(
        chain=rag_chain,
    )

    agent = AgenticRAG(
        retrieval_pipeline=retrieval_pipeline,
        answer_generator=answer_generator,
        llm=llm,
    )

    samples = build_samples(
        agent,
        retrieval_pipeline,
    )

    print()
    print("=" * 60)
    print("Running RAGAS evaluation...")
    print("=" * 60)

    evaluator = RagasEvaluator()

    result = evaluator.evaluate(samples)

    print()
    print("=" * 60)
    print("RAGAS RESULTS")
    print("=" * 60)

    print(result)

    report_path = save_report(
        result,
        document_count=document_count,
        sample_count=len(samples),
    )

    print()
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
