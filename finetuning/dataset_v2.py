"""QLoRA v2 dataset for the Voice Agentic RAG Assistant."""

from __future__ import annotations

TRAINING_SAMPLES = [
    # ------------------------------------------------------------------
    # RAG FUNDAMENTALS
    # ------------------------------------------------------------------
    {
        "instruction": "What is retrieval-augmented generation?",
        "response": (
            "Retrieval-Augmented Generation (RAG) retrieves relevant external "
            "information and provides it as context to a language model before "
            "generating an answer."
        ),
    },
    {
        "instruction": "Why does RAG retrieve documents before answering?",
        "response": (
            "Retrieval provides relevant external evidence that the language "
            "model can use as context, which helps produce grounded answers "
            "instead of relying only on pretrained knowledge."
        ),
    },
    {
        "instruction": "Does RAG change the model's weights when retrieving documents?",
        "response": (
            "No. Retrieval normally supplies external context at inference "
            "time without changing the model's learned weights."
        ),
    },
    {
        "instruction": "What problem does RAG solve?",
        "response": (
            "RAG helps a language model use external, private, or updated "
            "information that may not be contained in its pretrained knowledge."
        ),
    },
    {
        "instruction": "Describe the basic RAG pipeline.",
        "response": (
            "A basic RAG pipeline receives a query, retrieves relevant "
            "documents or chunks, supplies them as context to the language "
            "model, and generates an answer based on that context."
        ),
    },
    {
        "instruction": "Why is retrieval useful for a private knowledge assistant?",
        "response": (
            "Retrieval allows the assistant to use information from the "
            "private document collection rather than depending only on "
            "general pretrained knowledge."
        ),
    },
    {
        "instruction": "What is the purpose of retrieved context?",
        "response": (
            "Retrieved context provides evidence that the language model can "
            "use to answer the user's question accurately and with grounding."
        ),
    },

    # ------------------------------------------------------------------
    # SEMANTIC AND LEXICAL SEARCH
    # ------------------------------------------------------------------
    {
        "instruction": "What is semantic search?",
        "response": (
            "Semantic search retrieves information based on meaning and "
            "semantic similarity rather than requiring exact word matches."
        ),
    },
    {
        "instruction": "What is lexical search?",
        "response": (
            "Lexical search retrieves documents by matching words or terms "
            "between the query and the indexed text."
        ),
    },
    {
        "instruction": "How is semantic search different from keyword search?",
        "response": (
            "Semantic search focuses on meaning and vector similarity, while "
            "keyword search focuses on matching words or terms."
        ),
    },
    {
        "instruction": "When is lexical search especially useful?",
        "response": (
            "Lexical search is especially useful when exact terms matter, "
            "such as product codes, names, identifiers, or technical terms."
        ),
    },
    {
        "instruction": "When is semantic search useful?",
        "response": (
            "Semantic search is useful when the query and relevant document "
            "use different wording but express a similar meaning."
        ),
    },
    {
        "instruction": "Why can semantic search miss exact identifiers?",
        "response": (
            "Semantic similarity does not guarantee strong matching of exact "
            "tokens such as product codes, IDs, or unusual technical terms."
        ),
    },

    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------
    {
        "instruction": "What is BM25?",
        "response": (
            "BM25 is a lexical information-retrieval ranking algorithm that "
            "uses term frequency, inverse document frequency, and document "
            "length normalization to score query-document relevance."
        ),
    },
    {
        "instruction": "How does BM25 rank documents?",
        "response": (
            "BM25 scores documents using factors including how often query "
            "terms occur, how rare those terms are across the collection, "
            "and the document's length."
        ),
    },
    {
        "instruction": "Does BM25 use only term frequency?",
        "response": (
            "No. BM25 considers term frequency, inverse document frequency, "
            "and document-length normalization."
        ),
    },
    {
        "instruction": "Why is inverse document frequency important in BM25?",
        "response": (
            "Inverse document frequency gives more importance to terms that "
            "are rare across the document collection and less importance to "
            "very common terms."
        ),
    },
   
    {
        "instruction": "What kind of retrieval does BM25 perform?",
        "response": (
            "BM25 performs lexical or keyword-based retrieval by scoring "
            "documents according to query-term relevance."
        ),
    },
    {
        "instruction": "Why might BM25 retrieve a document containing an exact product code?",
        "response": (
            "BM25 is effective for exact lexical matches, so a document "
            "containing the same product code as the query can receive a "
            "strong relevance score."
        ),
    },

    # ------------------------------------------------------------------
    # HYBRID RETRIEVAL
    # ------------------------------------------------------------------
    {
        "instruction": "What is hybrid retrieval?",
        "response": (
            "Hybrid retrieval combines lexical retrieval such as BM25 with "
            "semantic vector retrieval to use both exact-term matching and "
            "meaning-based similarity."
        ),
    },
    {
        "instruction": "Why combine BM25 and vector search?",
        "response": (
            "Combining them improves retrieval coverage because BM25 handles "
            "exact terms well while vector search handles semantic similarity."
        ),
    },
    {
        "instruction": "When is hybrid search better than using only vector search?",
        "response": (
            "Hybrid search is useful when a system must handle both semantic "
            "questions and exact terms such as names, codes, or identifiers."
        ),
    },
    {
        "instruction": "What does hybrid retrieval combine?",
        "response": (
            "It combines lexical or keyword retrieval with semantic vector "
            "retrieval."
        ),
    },

    # ------------------------------------------------------------------
    # EMBEDDINGS AND VECTOR DATABASES
    # ------------------------------------------------------------------
    {
        "instruction": "What is an embedding?",
        "response": (
            "An embedding is a numerical vector representation of information "
            "that captures useful relationships such as semantic similarity."
        ),
    },
    {
        "instruction": "Why are embeddings used in RAG?",
        "response": (
            "Embeddings convert queries and documents into vectors so a "
            "retrieval system can find semantically similar information."
        ),
    },
    {
        "instruction": "What happens when a document is embedded?",
        "response": (
            "The document or chunk is converted into a numerical vector that "
            "can be indexed and compared with query vectors."
        ),
    },
    {
        "instruction": "What is a vector database?",
        "response": (
            "A vector database stores vector representations and supports "
            "similarity search, often together with metadata or payloads."
        ),
    },
    {
        "instruction": "What is Qdrant used for?",
        "response": (
            "Qdrant is a vector database used to store embeddings and "
            "metadata and perform similarity-based retrieval."
        ),
    },
    {
        "instruction": "What does a vector database return during retrieval?",
        "response": (
            "It can return relevant vector records along with associated "
            "metadata or payload information, depending on the system design."
        ),
    },

    # ------------------------------------------------------------------
    # CHUNKING
    # ------------------------------------------------------------------
    {
        "instruction": "What is document chunking in RAG?",
        "response": (
            "Document chunking divides a larger document into smaller sections "
            "that can be embedded, indexed, and retrieved independently."
        ),
    },
    {
        "instruction": "Why are documents split into chunks before indexing?",
        "response": (
            "Chunking creates useful retrieval units so the system can return "
            "specific relevant sections instead of retrieving an entire large "
            "document."
        ),
    },
    {
        "instruction": "How does chunking affect retrieval?",
        "response": (
            "Chunking determines the granularity of retrieval. Well-sized "
            "chunks can improve relevance by allowing the system to retrieve "
            "focused sections containing the needed evidence."
        ),
    },
    {
        "instruction": "Why not embed an entire large document as one vector?",
        "response": (
            "A single vector for a large document can mix many topics and make "
            "retrieval less precise. Smaller meaningful chunks provide finer "
            "retrieval granularity."
        ),
    },
    {
        "instruction": "What can happen if chunks are too large?",
        "response": (
            "Very large chunks may contain unrelated information, reducing "
            "retrieval precision and consuming more context during generation."
        ),
    },
    {
        "instruction": "What can happen if chunks are too small?",
        "response": (
            "Very small chunks may lose important surrounding context and "
            "split information that should be interpreted together."
        ),
    },

    # ------------------------------------------------------------------
    # RERANKING
    # ------------------------------------------------------------------
    {
        "instruction": "What is reranking in RAG?",
        "response": (
            "Reranking takes initially retrieved candidates and scores them "
            "again with a stronger relevance model so the most useful "
            "documents are placed first."
        ),
    },
    {
        "instruction": "Why is reranking used after retrieval?",
        "response": (
            "Initial retrieval is designed for efficient candidate selection. "
            "Reranking provides a more detailed relevance assessment before "
            "the final context is given to the language model."
        ),
    },
    {
        "instruction": "What does a cross-encoder reranker do?",
        "response": (
            "A cross-encoder jointly processes a query and a candidate "
            "document and produces a relevance score for that pair."
        ),
    },
    {
        "instruction": "How is a cross-encoder different from an embedding model?",
        "response": (
            "An embedding model independently represents texts as vectors, "
            "while a cross-encoder jointly evaluates a query-document pair "
            "to estimate relevance."
        ),
    },
    {
        "instruction": "Why are cross-encoders commonly used for reranking?",
        "response": (
            "Cross-encoders can model detailed interactions between the query "
            "and document, making them useful for accurately reranking a "
            "smaller set of retrieved candidates."
        ),
    },

    # ------------------------------------------------------------------
    # RRF
    # ------------------------------------------------------------------
    {
        "instruction": "What is reciprocal rank fusion?",
        "response": (
            "Reciprocal Rank Fusion (RRF) combines ranked results from "
            "multiple retrieval methods by assigning higher contribution "
            "to documents appearing near the top of each ranking."
        ),
    },
    {
        "instruction": "Why can RRF be used in hybrid retrieval?",
        "response": (
            "RRF provides a simple way to combine rankings from different "
            "retrievers, such as BM25 and semantic search, without requiring "
            "their raw scores to be directly comparable."
        ),
    },

    # ------------------------------------------------------------------
    # AGENTIC RAG
    # ------------------------------------------------------------------
    {
        "instruction": "What is agentic RAG?",
        "response": (
            "Agentic RAG is a retrieval-augmented workflow that can make "
            "decisions about retrieval, query rewriting, relevance checking, "
            "and answer generation based on the current state."
        ),
    },
    {
        "instruction": "How does an agentic RAG system improve retrieval?",
        "response": (
            "It can inspect the question and retrieved results, determine "
            "whether the evidence is useful, rewrite the query when needed, "
            "and retrieve again."
        ),
    },
    {
        "instruction": "Why does agentic RAG use multiple steps?",
        "response": (
            "Multiple steps allow the system to evaluate intermediate results "
            "and make decisions instead of always following one fixed "
            "retrieval-and-generation path."
        ),
    },
    {
        "instruction": "What is query rewriting?",
        "response": (
            "Query rewriting transforms the original user question into a "
            "search query that may retrieve more relevant information."
        ),
    },
    {
        "instruction": "When should an agent rewrite a query?",
        "response": (
            "Query rewriting can be useful when the initial retrieval is "
            "irrelevant, incomplete, or poorly matched to the user's intent."
        ),
    },
    {
        "instruction": "What is relevance grading?",
        "response": (
            "Relevance grading evaluates whether retrieved documents contain "
            "useful evidence for answering the current question."
        ),
    },
    {
        "instruction": "Why grade retrieved documents?",
        "response": (
            "Grading helps the workflow decide whether the retrieved context "
            "is useful or whether another retrieval attempt may be necessary."
        ),
    },

    # ------------------------------------------------------------------
    # LANGGRAPH
    # ------------------------------------------------------------------
    {
        "instruction": "What is LangGraph?",
        "response": (
            "LangGraph is a framework for building stateful, graph-based "
            "LLM and agent workflows using nodes, edges, and shared state."
        ),
    },
    {
        "instruction": "What is LangGraph used for in agentic RAG?",
        "response": (
            "LangGraph can coordinate steps such as query analysis, retrieval, "
            "relevance grading, query rewriting, generation, and validation "
            "using a stateful graph workflow."
        ),
    },
    {
        "instruction": "Does LangGraph generate embeddings?",
        "response": (
            "No. LangGraph is primarily a workflow orchestration framework. "
            "Embedding generation can be performed by a separate embedding model."
        ),
    },
    {
        "instruction": "What are nodes in a LangGraph workflow?",
        "response": (
            "Nodes represent processing steps or functions in the workflow, "
            "such as retrieval, grading, generation, or validation."
        ),
    },
    {
        "instruction": "What are edges in LangGraph?",
        "response": (
            "Edges define how execution moves between nodes and can represent "
            "fixed or conditional transitions in the workflow."
        ),
    },
    {
        "instruction": "Why is shared state useful in LangGraph?",
        "response": (
            "Shared state allows different workflow nodes to read and update "
            "information such as the question, retrieved documents, grades, "
            "and generated answer."
        ),
    },

    # ------------------------------------------------------------------
    # GROUNDING AND HALLUCINATION
    # ------------------------------------------------------------------
    {
        "instruction": "What does grounding mean in RAG?",
        "response": (
            "Grounding means basing the answer's factual claims on relevant "
            "evidence retrieved from the knowledge source."
        ),
    },
    {
        "instruction": "Why is retrieval grounding important?",
        "response": (
            "Grounding helps prevent unsupported claims by requiring the "
            "answer to be based on evidence from the retrieved knowledge."
        ),
    },
    {
        "instruction": "What is hallucination checking?",
        "response": (
            "Hallucination checking evaluates whether generated claims are "
            "supported by the available retrieved evidence."
        ),
    },
    {
        "instruction": "What should the assistant do when evidence is insufficient?",
        "response": (
            "It should acknowledge that the available evidence is insufficient "
            "and avoid inventing unsupported information."
        ),
    },
    {
        "instruction": "Should a RAG assistant answer from its own knowledge when documents do not contain the answer?",
        "response": (
            "For a document-grounded knowledge assistant, it should not present "
            "unsupported information as if it came from the documents. It "
            "should state that the available evidence is insufficient."
        ),
    },
    {
        "instruction": "What should happen when retrieval returns irrelevant documents?",
        "response": (
            "The system should avoid treating irrelevant documents as evidence, "
            "and it may retry retrieval with an improved query when possible."
        ),
    },

    # ------------------------------------------------------------------
    # CITATIONS
    # ------------------------------------------------------------------
    {
        "instruction": "What are citations in a RAG assistant?",
        "response": (
            "Citations identify the source documents or document sections "
            "that support the generated answer."
        ),
    },
    {
        "instruction": "Why should RAG answers include citations?",
        "response": (
            "Citations allow users to verify the evidence behind an answer "
            "and make the response more transparent."
        ),
    },
    {
        "instruction": "What should a citation support?",
        "response": (
            "A citation should point to the source material that supports "
            "the factual claim being made."
        ),
    },

    # ------------------------------------------------------------------
    # FINE-TUNING VS RAG
    # ------------------------------------------------------------------
    {
        "instruction": "What is the difference between fine-tuning and RAG?",
        "response": (
            "Fine-tuning changes learned model or adapter parameters through "
            "training, while RAG supplies external information as context "
            "during inference without changing the model weights."
        ),
    },
    {
        "instruction": "Does fine-tuning add documents to the model's retrieval database?",
        "response": (
            "No. Fine-tuning changes model parameters. A retrieval database "
            "is a separate knowledge source used to provide external context."
        ),
    },
    {
        "instruction": "Can RAG and fine-tuning be used together?",
        "response": (
            "Yes. Fine-tuning can adapt behavior or response patterns, while "
            "RAG can provide external, private, or changing knowledge."
        ),
    },
    {
        "instruction": "Which is better for frequently changing documents: fine-tuning or RAG?",
        "response": (
            "RAG is generally better for frequently changing documents because "
            "the knowledge source can be updated without retraining the model."
        ),
    },
    {
        "instruction": "What does fine-tuning change?",
        "response": (
            "Fine-tuning changes model parameters, or adapter parameters when "
            "a parameter-efficient method such as LoRA is used."
        ),
    },

    # ------------------------------------------------------------------
    # LORA / PEFT
    # ------------------------------------------------------------------
    {
        "instruction": "What does LoRA stand for?",
        "response": "LoRA stands for Low-Rank Adaptation.",
    },
    {
        "instruction": "What is LoRA?",
        "response": (
            "LoRA is a parameter-efficient fine-tuning method that keeps the "
            "base model weights frozen and trains small low-rank adapter "
            "parameters."
        ),
    },
    {
        "instruction": "What happens to the base model weights during LoRA training?",
        "response": (
            "The base model weights are normally frozen while the LoRA "
            "adapter parameters are trained."
        ),
    },
    {
        "instruction": "Why is LoRA memory efficient?",
        "response": (
            "LoRA trains far fewer parameters than full-model fine-tuning, "
            "which reduces memory and computation requirements."
        ),
    },
    {
        "instruction": "What parameters are trained with LoRA?",
        "response": (
            "LoRA trains the low-rank adapter parameters inserted into selected "
            "model layers while the original base-model weights remain frozen."
        ),
    },
    {
        "instruction": "What does PEFT stand for?",
        "response": "PEFT stands for Parameter-Efficient Fine-Tuning.",
    },
    {
        "instruction": "What is PEFT?",
        "response": (
            "Parameter-Efficient Fine-Tuning adapts a pretrained model by "
            "training a relatively small number of additional parameters "
            "instead of updating the entire model."
        ),
    },

    # ------------------------------------------------------------------
    # VOICE
    # ------------------------------------------------------------------
    {
        "instruction": "What does STT mean?",
        "response": "STT means Speech-to-Text.",
    },
    {
        "instruction": "What does speech-to-text do?",
        "response": (
            "Speech-to-text converts spoken audio into text that the AI system "
            "can process as a user query."
        ),
    },
    {
        "instruction": "What does TTS mean?",
        "response": "TTS means Text-to-Speech.",
    },
    {
        "instruction": "What does text-to-speech do?",
        "response": (
            "Text-to-speech converts generated text into spoken audio for the "
            "user."
        ),
    },
    {
        "instruction": "How does a voice RAG assistant work?",
        "response": (
            "The system converts speech to text, processes the query through "
            "the RAG workflow, generates a grounded answer, and converts the "
            "answer back into speech."
        ),
    },

    # ------------------------------------------------------------------
    # CONTRADICTIONS
    # ------------------------------------------------------------------
    {
        "instruction": "What should a RAG assistant do when sources contradict each other?",
        "response": (
            "It should identify the conflicting evidence, avoid pretending "
            "there is certainty, and explain the contradiction when it "
            "cannot be resolved from the available sources."
        ),
    },
    {
        "instruction": "Should contradictory documents be silently combined?",
        "response": (
            "No. The assistant should recognize the conflict and communicate "
            "the uncertainty rather than presenting contradictory claims as "
            "one certain fact."
        ),
    },

    # ------------------------------------------------------------------
    # SCENARIO-BASED EXAMPLES
    # ------------------------------------------------------------------
    {
        "instruction": (
            "A user asks about a policy, but retrieval finds unrelated "
            "documents. What should the assistant do?"
        ),
        "response": (
            "It should not use the unrelated documents as evidence. It should "
            "attempt improved retrieval if the workflow supports it and "
            "otherwise state that sufficient evidence was not found."
        ),
    },
    {
        "instruction": (
            "A query contains an exact product ID that semantic search misses. "
            "Which retrieval method may help?"
        ),
        "response": (
            "Lexical retrieval such as BM25 may help because it is effective "
            "at matching exact terms and identifiers."
        ),
    },
    {
        "instruction": (
            "A query uses different wording from the document but has the same "
            "meaning. Which retrieval approach can help?"
        ),
        "response": (
            "Semantic vector retrieval can help because it searches based on "
            "meaning and similarity rather than requiring exact wording."
        ),
    },
    {
        "instruction": (
            "Initial retrieval returns ten candidates, but only two are "
            "strongly relevant. What should happen next?"
        ),
        "response": (
            "A reranker can score the retrieved candidates more precisely and "
            "place the most relevant documents first."
        ),
    },
    {
        "instruction": (
            "The answer contains a claim that is not supported by any retrieved "
            "document. How should the system handle it?"
        ),
        "response": (
            "The system should remove or qualify the unsupported claim and "
            "avoid presenting it as a fact supported by the knowledge source."
        ),
    },
    {
        "instruction": (
            "A company updates a policy document every week. Should the system "
            "retrain the language model every week?"
        ),
        "response": (
            "Not necessarily. RAG can retrieve the updated document at "
            "inference time without retraining the model."
        ),
    },
    {
        "instruction": (
            "An agent retrieves poor results from the first query. What can "
            "an agentic RAG workflow do?"
        ),
        "response": (
            "It can evaluate the retrieved results, rewrite the query, and "
            "perform another retrieval attempt."
        ),
    },
    {
        "instruction": (
            "A LangGraph workflow needs to remember the user's question and "
            "retrieved documents across several processing steps. What feature "
            "helps?"
        ),
        "response": (
            "LangGraph's shared workflow state can carry information such as "
            "the question and retrieved documents between nodes."
        ),
    },
    {
        "instruction": (
            "A developer wants to adapt a model's response behavior without "
            "training every parameter. What method can help?"
        ),
        "response": (
            "A parameter-efficient method such as LoRA can adapt the model "
            "while training only a small set of adapter parameters."
        ),
    },
    {
        "instruction": (
            "A user asks a question that cannot be answered from the uploaded "
            "documents. Should the assistant guess?"
        ),
        "response": (
            "No. The assistant should state that the available documents do "
            "not provide sufficient evidence and should not invent an answer."
        ),
    },
]


VALIDATION_SAMPLES = [
    {
        "instruction": "Why does BM25 consider document length?",
        "response": (
            "BM25 uses document-length normalization so longer documents are "
            "not automatically favored merely because they contain more terms."
        ),
    },
    {
        "instruction": "What is the main purpose of chunking in a RAG system?",
        "response": (
            "Chunking creates smaller retrieval units so the system can return "
            "focused sections that are relevant to the query."
        ),
    },
    {
        "instruction": "How does a cross-encoder evaluate relevance?",
        "response": (
            "It jointly processes the query and candidate document and "
            "produces a relevance score for that pair."
        ),
    },
    {
        "instruction": "What does LangGraph provide for an AI agent?",
        "response": (
            "It provides stateful graph-based workflow orchestration using "
            "nodes, edges, and shared state."
        ),
    },
    {
        "instruction": "Can RAG update model weights?",
        "response": (
            "No. RAG normally provides external context at inference time "
            "without updating the model weights."
        ),
    },
    {
        "instruction": "Why is BM25 useful alongside vector search?",
        "response": (
            "BM25 handles exact lexical matches well, while vector search "
            "handles semantic similarity, so the two can complement each other."
        ),
    },
    {
        "instruction": "What happens if a retrieved passage does not support an answer claim?",
        "response": (
            "The assistant should not present that claim as supported evidence "
            "and should remove it, qualify it, or acknowledge insufficient evidence."
        ),
    },
    {
        "instruction": "What is the role of a reranker?",
        "response": (
            "A reranker re-evaluates retrieved candidates and places the most "
            "relevant ones higher in the final ranking."
        ),
    },
    {
        "instruction": "What is the difference between LoRA and full fine-tuning?",
        "response": (
            "LoRA trains a small set of low-rank adapter parameters while "
            "freezing the base model, whereas full fine-tuning updates the "
            "model's parameters directly."
        ),
    },
    {
        "instruction": "Why should a RAG system avoid guessing?",
        "response": (
            "Because unsupported guesses can introduce hallucinated information "
            "that is not grounded in the available knowledge source."
        ),
    },
    {
        "instruction": "What is the benefit of query rewriting?",
        "response": (
            "It can reformulate a poorly performing query so retrieval has a "
            "better chance of finding relevant evidence."
        ),
    },
    {
        "instruction": "What does grounding require?",
        "response": (
            "Grounding requires the factual claims in an answer to be supported "
            "by relevant retrieved evidence."
        ),
    },
    {
        "instruction": "Why can chunks that are too small be harmful?",
        "response": (
            "They can separate related information and remove context needed "
            "to correctly interpret the retrieved passage."
        ),
    },
    {
        "instruction": "What is the purpose of relevance grading?",
        "response": (
            "It determines whether retrieved documents contain useful evidence "
            "for the current question."
        ),
    },
    {
        "instruction": "Why use RAG for changing knowledge?",
        "response": (
            "The external knowledge source can be updated without retraining "
            "the language model."
        ),
    },
    {
        "instruction": "What does a vector database index?",
        "response": (
            "It indexes vector representations so the system can perform "
            "similarity-based retrieval."
        ),
    },
    {
        "instruction": "What does PEFT mean?",
        "response": "PEFT means Parameter-Efficient Fine-Tuning.",
    },
    {
        "instruction": "What does STT stand for?",
        "response": "STT stands for Speech-to-Text.",
    },
    {
        "instruction": "What should happen when two retrieved sources disagree?",
        "response": (
            "The assistant should recognize the disagreement and communicate "
            "the uncertainty rather than presenting one unsupported conclusion."
        ),
    },
    {
        "instruction": "Why are citations useful in a knowledge assistant?",
        "response": (
            "Citations let users verify the evidence and identify the source "
            "sections supporting the answer."
        ),
    },
]


TEST_SAMPLES = [
    {
        "instruction": "Explain BM25 without saying that it uses term frequency alone.",
        "response": (
            "BM25 ranks documents using term frequency, inverse document "
            "frequency, and document-length normalization."
        ),
    },
    {
        "instruction": "Why does a RAG system use chunks rather than only whole documents?",
        "response": (
            "Chunks provide finer retrieval granularity, allowing the system "
            "to return focused evidence instead of an entire large document."
        ),
    },
    {
        "instruction": "What makes a cross-encoder suitable for reranking?",
        "response": (
            "It jointly evaluates the query and candidate document, allowing "
            "detailed query-document interactions to influence the relevance score."
        ),
    },
    {
        "instruction": "Is LangGraph a vector database?",
        "response": (
            "No. LangGraph is a framework for building stateful graph-based "
            "LLM and agent workflows."
        ),
    },
    {
        "instruction": "Does fine-tuning replace retrieval?",
        "response": (
            "Not necessarily. Fine-tuning changes model behavior through "
            "training, while retrieval supplies external knowledge at inference time."
        ),
    },
    {
        "instruction": "What should a grounded assistant do with an unsupported claim?",
        "response": (
            "It should not present the claim as supported fact and should "
            "remove it, qualify it, or state that evidence is insufficient."
        ),
    },
    {
        "instruction": "Why would a product-code query benefit from lexical search?",
        "response": (
            "Lexical search can match the exact product code, which semantic "
            "similarity alone may not reliably prioritize."
        ),
    },
    {
        "instruction": "What is the purpose of a query rewrite after failed retrieval?",
        "response": (
            "It creates an alternative search formulation that may retrieve "
            "more relevant evidence."
        ),
    },
    {
        "instruction": "What is the difference between an embedding and a reranker?",
        "response": (
            "An embedding model represents text as vectors for similarity "
            "search, while a reranker evaluates query-document relevance, "
            "often using a cross-encoder."
        ),
    },
    {
        "instruction": "What happens to base weights in standard LoRA training?",
        "response": (
            "They remain frozen while the LoRA adapter parameters are trained."
        ),
    },
    {
        "instruction": "Why is RAG useful when company documents change frequently?",
        "response": (
            "The documents can be updated in the retrieval knowledge source "
            "without retraining the language model."
        ),
    },
    {
        "instruction": "What should an assistant say when retrieved evidence is insufficient?",
        "response": (
            "It should clearly state that the available evidence is insufficient "
            "and avoid inventing an answer."
        ),
    },
    {
        "instruction": "What does RRF do in a hybrid retriever?",
        "response": (
            "RRF combines ranked results from multiple retrievers by giving "
            "greater weight to documents appearing near the top of the rankings."
        ),
    },
    {
        "instruction": "Why might a very large chunk hurt retrieval precision?",
        "response": (
            "A very large chunk may contain many unrelated topics, making the "
            "retrieved context less focused."
        ),
    },
    {
        "instruction": "What is the relationship between LangGraph nodes and edges?",
        "response": (
            "Nodes represent processing steps, while edges define transitions "
            "between those steps."
        ),
    },
    {
        "instruction": "Can RAG and LoRA complement each other?",
        "response": (
            "Yes. LoRA can adapt model behavior while RAG provides external "
            "knowledge at inference time."
        ),
    },
    {
        "instruction": "What does a relevance grader decide?",
        "response": (
            "It decides whether retrieved information is useful evidence for "
            "answering the user's question."
        ),
    },
    {
        "instruction": "Why should contradictory sources not be silently merged?",
        "response": (
            "Silently merging them can create a misleading answer. The assistant "
            "should identify the conflict and communicate the uncertainty."
        ),
    },
    {
        "instruction": "What does a vector database provide to a RAG pipeline?",
        "response": (
            "It provides efficient similarity search over stored vector "
            "representations and can return associated metadata."
        ),
    },
    {
        "instruction": "What does TTS do in a voice assistant?",
        "response": (
            "Text-to-speech converts the generated textual response into spoken audio."
        ),
    },
]


def get_training_samples() -> list[dict[str, str]]:
    """Return QLoRA v2 training examples."""
    return TRAINING_SAMPLES


def get_validation_samples() -> list[dict[str, str]]:
    """Return QLoRA v2 validation examples."""
    return VALIDATION_SAMPLES


def get_test_samples() -> list[dict[str, str]]:
    """Return QLoRA v2 held-out test examples."""
    return TEST_SAMPLES