"""RAGAS evaluation utilities for Voice Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.outputs import Generation, LLMResult
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import BaseRagasLLM
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    LLMContextPrecisionWithoutReference,
)
from ragas.run_config import RunConfig

from embeddings.embedding_model import EmbeddingModel
from llm.ollama_client import OllamaClient

REPORT_DIRECTORY = Path("evaluation/reports")
CURRENT_REPORT_PATH = REPORT_DIRECTORY / "current_ragas_report.json"


class LocalRagasEmbeddings(BaseRagasEmbeddings):
    """Adapt the project's embedding model to RAGAS."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else EmbeddingModel()
        )

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        return self.embedding_model.embed_text(text)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Embed multiple documents."""
        return self.embedding_model.embed_texts(texts)

    async def aembed_query(
        self,
        text: str,
    ) -> list[float]:
        """Async query embedding."""
        return self.embed_query(text)

    async def aembed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Async document embeddings."""
        return self.embed_documents(texts)


class OllamaRagasLLM(BaseRagasLLM):
    """Adapt the local Ollama client to RAGAS."""

    def __init__(
        self,
        client: OllamaClient | None = None,
    ) -> None:
        super().__init__()

        self.client = client or OllamaClient(
            model_name="qwen2.5:3b",
            timeout=300.0,
        )

    def generate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        """Generate evaluation text with Ollama."""
        del n, temperature, stop, callbacks

        response = self.client.generate(
            system_prompt=(
                "You are a careful RAG evaluation assistant. "
                "Evaluate the supplied question, answer, "
                "and retrieved context objectively."
            ),
            user_prompt=prompt.to_string(),
        )

        return LLMResult(generations=[[Generation(text=response)]])

    async def agenerate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        """Async text generation."""
        import asyncio

        return await asyncio.to_thread(
            self.generate_text,
            prompt,
            n,
            temperature,
            stop,
            callbacks,
        )

    def is_finished(
        self,
        response: LLMResult,
    ) -> bool:
        """Return whether the generation completed."""
        return bool(response.generations)


class RagasEvaluator:
    """Run RAGAS evaluation for Voice Assistant."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.ragas_llm = OllamaRagasLLM()
        self.ragas_embeddings = LocalRagasEmbeddings(
            embedding_model=embedding_model,
        )

    def evaluate_live(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> dict[str, float]:
        """Evaluate one real user interaction.

        Context recall is intentionally excluded because a
        live user question does not provide a ground-truth
        reference answer.
        """

        from ragas import EvaluationDataset, evaluate

        sample = {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
        }

        dataset = EvaluationDataset.from_list(
            [sample],
        )

        result = evaluate(
            dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                LLMContextPrecisionWithoutReference(
                    name="context_precision",
                ),
            ],
            llm=self.ragas_llm,
            embeddings=self.ragas_embeddings,
            run_config=RunConfig(
                timeout=300,
                max_retries=1,
                max_workers=1,
            ),
        )

        return self._extract_scores(result)

    def evaluate(
        self,
        samples: list[dict[str, Any]],
    ) -> Any:
        """Evaluate a dataset of RAG samples including context recall."""
        from ragas import EvaluationDataset, evaluate

        dataset = EvaluationDataset.from_list(samples)

        return evaluate(
            dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                ContextPrecision(),
                ContextRecall(),
            ],
            llm=self.ragas_llm,
            embeddings=self.ragas_embeddings,
            run_config=RunConfig(
                timeout=300,
                max_retries=1,
                max_workers=1,
            ),
        )

    @staticmethod
    def _extract_scores(
        result: Any,
    ) -> dict[str, float]:
        """Extract numeric scores from a RAGAS result."""

        if hasattr(result, "to_pandas"):
            dataframe = result.to_pandas()

            scores: dict[str, float] = {}

            for column in dataframe.columns:
                if column in {
                    "user_input",
                    "response",
                    "retrieved_contexts",
                }:
                    continue

                value = dataframe[column].mean()

                if value is not None:
                    try:
                        metric_name = (
                            "context_precision"
                            if column
                            == "llm_context_precision_without_reference"
                            else column
                        )
                        scores[metric_name] = float(value)
                    except (TypeError, ValueError):
                        continue

            return scores

        if hasattr(result, "scores"):
            return {key: float(value) for key, value in result.scores.items()}

        if isinstance(result, dict):
            return {
                key: float(value)
                for key, value in result.items()
                if isinstance(value, (int, float))
            }

        return {}

    @staticmethod
    def clear_current_report() -> None:
        """Delete the current evaluation."""

        if CURRENT_REPORT_PATH.exists():
            CURRENT_REPORT_PATH.unlink()

    @staticmethod
    def save_current_report(
        report: dict[str, Any],
    ) -> Path:
        """Save only the current evaluation report."""

        REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )

        CURRENT_REPORT_PATH.write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=True,
            ),
            encoding="utf-8",
        )

        return CURRENT_REPORT_PATH

    @staticmethod
    def load_current_report() -> dict[str, Any] | None:
        """Load only the current evaluation report."""

        if not CURRENT_REPORT_PATH.exists():
            return None

        try:
            with CURRENT_REPORT_PATH.open(
                "r",
                encoding="utf-8",
            ) as file:
                report = json.load(file)
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(report, dict):
            return None

        return report
