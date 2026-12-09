Voice Assistant – Voice-Enabled Agentic RAG Knowledge Assistant



An intelligent, voice-enabled knowledge assistant that allows users to upload documents and ask questions using text or voice. It combines Agentic Retrieval-Augmented Generation (RAG), NLP, and Large Language Models (LLMs) to generate context-aware answers with document citations. Overview Voice Assistant is an AI-powered application designed to make document-based information retrieval easier and more interactive. Users can upload PDF, DOCX, and TXT documents, ask questions, and receive answers based on the uploaded content. The system uses an agentic retrieval pipeline to improve retrieval quality, evaluate answer relevance, and reduce hallucinations.



Key Features



• Document Upload: Supports PDF, DOCX, and TXT files. • Agentic RAG: Uses an intelligent retrieval and answer-generation workflow. • Hybrid Search: Combines vector search and BM25 keyword retrieval. • Re-ranking: Uses a cross-encoder to improve document relevance. • Voice Interaction: Supports speech-to-text and text-to-speech. • LLM Integration: Uses locally hosted LLMs through Ollama. • QLoRA Fine-Tuning: Uses parameter-efficient fine-tuning to adapt a language model to NLP-related tasks. • Source Citations: Provides document-based references for generated answers. • Hallucination Detection: Checks whether generated answers are supported by retrieved context. • Knowledge Quality Evaluation: Evaluates retrieval and answer quality using RAGAS. • Docker Deployment: Supports containerized application deployment.



Technology Stack



Category Technologies Programming Language Python Frontend Streamlit LLM Qwen 2.5 LLM Runtime Ollama RAG Framework LangGraph Vector Database Qdrant Embeddings Sentence Transformers Keyword Retrieval BM25 Re-ranking Cross-Encoder Fine-Tuning QLoRA, LoRA, PEFT Speech-to-Text Faster-Whisper Text-to-Speech Piper TTS Evaluation RAGAS Deployment Docker



System Architecture



The application follows an agentic RAG architecture.

1. Document Processing: Uploaded documents are extracted, divided into chunks, and prepared for indexing.
2. Embedding Generation: Sentence Transformers converts document chunks into vector embeddings.
3. Vector Storage: Embeddings are stored in Qdrant.
4. Query Analysis: LangGraph analyzes the user's question.
5. Hybrid Retrieval: Combines semantic vector search and BM25 keyword search.
6. Relevance Grading: Evaluates retrieved document chunks.
7. Query Rewriting: Improves the search query when relevant information is insufficient.
8. Context Building: Combines relevant retrieved information.
9. Answer Generation: The LLM generates an answer using the retrieved context.
10. Quality Checks: Hallucination and answer-quality checks validate the response.
11. Citation Generation: Provides references to the source documents.

Fine-Tuning The project includes NLP domain-specific model fine-tuning using QLoRA. • Base Model: Qwen2.5-3B-Instruct • Fine-Tuning Method: QLoRA • Quantization: 4-bit • Training Framework: Hugging Face Transformers and PEFT • Training Dataset: Custom NLP instruction dataset • Training Environment: Google Colab with NVIDIA T4 GPU QLoRA reduces GPU memory requirements by quantizing the base model and training a small set of additional adapter parameters instead of updating all model parameters.



Project Structure



Voice_agentic_rag/ │ ├── app.py ├── frontend/ ├── core/ ├── retrieval/ ├── agents/ ├── evaluation/ ├── finetuning/ │ └── nlp_domain/ ├── tests/ ├── requirements.txt ├── Dockerfile ├── docker-compose.yml └── README.md Note: Update this structure to match the actual folders and filenames in your repository.



Installation and Setup

1. Clone the Repository git clone [https://github.com/surieswe/voice_assistant.git](https://github.com/surieswe/voice_assistant.git) cd voice_assistant
2. Create a Virtual Environment python -m venv .venv Activate it on Windows PowerShell: .venv\Scripts\Activate.ps1
3. Install Dependencies pip install -r requirements.txt
4. Start Ollama Install Ollama and download the required model: ollama pull qwen2.5:7b Make sure Ollama is running locally.
5. Start Qdrant Start the Qdrant vector database using Docker: docker run -d --name voice-agentic-rag-qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
6. Run the Application streamlit run app.py

Open the application in your browser: [http://localhost:8501](http://localhost:8501) Docker Deployment The project supports Docker-based deployment. Build and start the application: docker compose up --build -d Check running containers: docker ps Access the application: [http://localhost:8501](http://localhost:8501) Ensure the Docker application is configured to connect to the host Ollama service when running locally in containers.



Evaluation



The application uses RAGAS to evaluate knowledge retrieval and answer generation quality. Evaluation focuses on: • Faithfulness • Answer Relevancy • Context Precision • Context Recall The evaluation interface helps assess the quality of responses generated from uploaded documents.



Use Cases



• Document-based question answering • NLP learning and knowledge assistance • Research paper analysis • Technical documentation search • Voice-based knowledge retrieval • Private document knowledge management




