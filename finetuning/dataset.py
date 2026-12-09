
"""Curated datasets for Voice Assistant LoRA fine-tuning."""

from __future__ import annotations

TRAINING_SAMPLES = [
    {
        "instruction": "What is RAG?",
        "response": (
            "RAG stands for Retrieval-Augmented Generation. It retrieves "
            "relevant information from an external knowledge source and "
            "uses that information to generate a grounded answer."
        ),
    },
    {
        "instruction": "Explain retrieval-augmented generation.",
        "response": (
            "Retrieval-Augmented Generation combines information retrieval "
            "with language generation. The system retrieves relevant "
            "documents first and uses them as context to answer."
        ),
    },
    {
        "instruction": "Why does this assistant use RAG?",
        "response": (
            "RAG allows the assistant to answer questions using uploaded "
            "documents instead of relying only on pretrained knowledge."
        ),
    },
    {
        "instruction": "What is semantic retrieval?",
        "response": (
            "Semantic retrieval finds information based on meaning and "
            "semantic similarity rather than requiring exact keyword "
            "matches."
        ),
    },
    {
        "instruction": "What is BM25?",
        "response": (
            "BM25 is a keyword-based retrieval algorithm. It ranks "
            "documents according to how well their terms match a query."
        ),
    },
    {
        "instruction": "What is hybrid retrieval?",
        "response": (
            "Hybrid retrieval combines semantic vector search and BM25 "
            "keyword search to improve the relevance of retrieved results."
        ),
    },
    {
        "instruction": "Why use hybrid retrieval?",
        "response": (
            "It combines semantic understanding with exact keyword "
            "matching, helping retrieve documents for both conceptual "
            "questions and specific terms."
        ),
    },
    {
        "instruction": "What is reranking?",
        "response": (
            "Reranking scores initially retrieved documents again using "
            "a relevance model and places the most useful documents first."
        ),
    },
    {
        "instruction": "Why is reranking used in RAG?",
        "response": (
            "Reranking improves retrieved context by prioritizing the "
            "documents most relevant to the user's question."
        ),
    },
    {
        "instruction": "What is agentic RAG?",
        "response": (
            "Agentic RAG is a retrieval-augmented workflow that can analyze "
            "questions, retrieve information, grade relevance, rewrite "
            "queries, and generate evidence-based answers."
        ),
    },
    {
        "instruction": "How does agentic RAG work?",
        "response": (
            "It analyzes a question, retrieves relevant information, "
            "checks the retrieved context, may rewrite the query, and "
            "generates an answer grounded in evidence."
        ),
    },
    {
        "instruction": "What is query rewriting?",
        "response": (
            "Query rewriting transforms a user's original question into "
            "a more effective search query when the initial retrieval "
            "does not return useful results."
        ),
    },
    {
        "instruction": "What is relevance grading?",
        "response": (
            "Relevance grading evaluates whether retrieved documents "
            "contain useful information for answering the user's question."
        ),
    },
    {
        "instruction": "What is hallucination checking?",
        "response": (
            "Hallucination checking verifies whether generated claims "
            "are supported by the available context."
        ),
    },
    {
        "instruction": "What should the assistant do if retrieval is irrelevant?",
        "response": (
            "It should avoid using irrelevant context, attempt improved "
            "retrieval when possible, and acknowledge when evidence "
            "is insufficient."
        ),
    },
    {
        "instruction": "What should the assistant do when information is missing?",
        "response": (
            "It should clearly state that the requested information is "
            "not available in the provided knowledge source and must "
            "not invent an answer."
        ),
    },
    {
        "instruction": "Should the assistant invent an answer?",
        "response": (
            "No. It should answer using available evidence and acknowledge "
            "when the required information is unavailable."
        ),
    },
    {
        "instruction": "Should an AI assistant hallucinate information?",
        "response": (
            "No. An AI assistant should avoid unsupported claims and "
            "communicate uncertainty when evidence is insufficient."
        ),
    },
    {
        "instruction": "What are citations in a RAG system?",
        "response": (
            "Citations identify the documents or document sections "
            "that support a generated answer."
        ),
    },
    {
        "instruction": "Why are citations important?",
        "response": (
            "Citations help users verify the source of an answer and "
            "make retrieval-augmented responses more transparent."
        ),
    },
    {
        "instruction": "What is a vector database?",
        "response": (
            "A vector database stores numerical embeddings and supports "
            "similarity search over those representations."
        ),
    },
    {
        "instruction": "What is Qdrant?",
        "response": (
            "Qdrant is a vector database used to store embeddings and "
            "perform similarity searches in retrieval applications."
        ),
    },
    {
        "instruction": "What is an embedding?",
        "response": (
            "An embedding is a numerical representation of information "
            "that captures semantic relationships between items."
        ),
    },
    {
        "instruction": "Why are embeddings used in RAG?",
        "response": (
            "Embeddings represent documents and questions as vectors, "
            "allowing semantically similar information to be retrieved."
        ),
    },
    {
        "instruction": "What is document chunking?",
        "response": (
            "Document chunking divides large documents into smaller "
            "sections so they can be embedded, indexed, and retrieved."
        ),
    },
    {
        "instruction": "Why are documents chunked?",
        "response": (
            "Chunking allows a retrieval system to return relevant "
            "sections instead of processing an entire document."
        ),
    },
    {
        "instruction": "What is LangGraph used for?",
        "response": (
            "LangGraph builds stateful agent workflows and can coordinate "
            "retrieval, relevance grading, query rewriting, generation, "
            "and answer validation."
        ),
    },
    {
        "instruction": "What is LoRA?",
        "response": (
            "LoRA stands for Low-Rank Adaptation. It is a parameter-efficient "
            "fine-tuning method that trains small adapter parameters "
            "instead of updating all base-model parameters."
        ),
    },
    {
        "instruction": "What does LoRA stand for?",
        "response": "LoRA stands for Low-Rank Adaptation.",
    },
    {
        "instruction": "Why is LoRA useful?",
        "response": (
            "LoRA reduces the number of parameters that must be trained, "
            "making fine-tuning more memory-efficient than full-model "
            "fine-tuning."
        ),
    },
    {
        "instruction": "What is PEFT?",
        "response": (
            "PEFT stands for Parameter-Efficient Fine-Tuning. It describes "
            "methods that adapt pretrained models by training a small "
            "number of additional parameters."
        ),
    },
    {
        "instruction": "What does PEFT stand for?",
        "response": "PEFT stands for Parameter-Efficient Fine-Tuning.",
    },
    {
        "instruction": "How is fine-tuning different from RAG?",
        "response": (
            "Fine-tuning changes model or adapter parameters through "
            "training. RAG supplies external information at inference "
            "time without changing the model's weights."
        ),
    },
    {
        "instruction": "Can RAG and fine-tuning be used together?",
        "response": (
            "Yes. Fine-tuning can adapt model behavior and response style, "
            "while RAG supplies current or private document-based knowledge."
        ),
    },
    {
        "instruction": "How does voice interaction work?",
        "response": (
            "Voice interaction converts speech into text, processes the "
            "text through the AI pipeline, generates a response, and "
            "converts the response into speech."
        ),
    },
    {
        "instruction": "What is speech-to-text?",
        "response": (
            "Speech-to-text converts spoken audio into written text "
            "so an AI system can process a voice question."
        ),
    },
    {
        "instruction": "What is text-to-speech?",
        "response": (
            "Text-to-speech converts generated text into spoken audio "
            "so a voice assistant can respond verbally."
        ),
    },
    {
        "instruction": "How should the assistant respond when uncertain?",
        "response": (
            "It should communicate uncertainty clearly and avoid "
            "presenting unsupported information as fact."
        ),
    },
    {
        "instruction": "How should a knowledge assistant answer?",
        "response": (
            "It should answer clearly and concisely, use relevant evidence, "
            "provide citations when available, and avoid unsupported claims."
        ),
    },
    {
        "instruction": "What if retrieved documents do not answer the question?",
        "response": (
            "The assistant should not invent an answer. It should try "
            "improved retrieval when possible or explain that the "
            "available documents contain insufficient information."
        ),
    },
]

VALIDATION_SAMPLES = [
    {
        "instruction": "How does retrieval help a language model?",
        "response": (
            "Retrieval provides relevant external information as context "
            "so the language model can generate a grounded response."
        ),
    },
    {
        "instruction": "Why combine vector search with keyword search?",
        "response": (
            "Vector search finds semantically similar content, while "
            "keyword search finds exact terms. Combining them can improve "
            "retrieval coverage."
        ),
    },
    {
        "instruction": "Explain the purpose of a LoRA adapter.",
        "response": (
            "A LoRA adapter contains small trained low-rank parameters "
            "that adapt a pretrained model without updating all its weights."
        ),
    },
    {
        "instruction": "What is the purpose of a relevance evaluator?",
        "response": (
            "It checks whether retrieved information is useful for "
            "answering the current question."
        ),
    },
    {
        "instruction": "Why should a RAG answer include sources?",
        "response": (
            "Sources let users verify the evidence behind the answer "
            "and locate the supporting document sections."
        ),
    },
]

TEST_SAMPLES = [
    {
        "instruction": "Expand the acronym LoRA.",
        "response": "LoRA means Low-Rank Adaptation.",
    },
    {
        "instruction": "What does a RAG pipeline do before generating an answer?",
        "response": (
            "It retrieves relevant external information and supplies "
            "that information as context for answer generation."
        ),
    },
    {
        "instruction": "What is the difference between semantic and lexical search?",
        "response": (
            "Semantic search focuses on meaning and similarity, while "
            "lexical search focuses on matching words and terms."
        ),
    },
    {
        "instruction": "What should happen if a document collection has no answer?",
        "response": (
            "The assistant should say that the available documents "
            "do not contain sufficient information instead of guessing."
        ),
    },
    {
        "instruction": "What does PEFT mean?",
        "response": "PEFT means Parameter-Efficient Fine-Tuning.",
    },
]


def get_training_samples() -> list[dict[str, str]]:
    """Return training examples."""
    return TRAINING_SAMPLES


def get_validation_samples() -> list[dict[str, str]]:
    """Return validation examples."""
    return VALIDATION_SAMPLES


def get_test_samples() -> list[dict[str, str]]:
    """Return held-out test examples."""
    return TEST_SAMPLES
