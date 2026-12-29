# Climate RAG Assistant

A locally deployed Retrieval-Augmented Generation (RAG) application for querying climate and energy reports using natural language.

## Project Overview

Users can upload PDF reports, index their content, and ask questions through a conversational interface.

The system retrieves relevant document passages and generates answers grounded in the retrieved context.

![Uploading Captura de pantalla 2026-12-29 a la(s) 3.56.07 p. m..png…]()


## Architecture

- Streamlit: Frontend
- FastAPI: Backend and RAG orchestration
- PostgreSQL + pgvector: Vector storage and semantic search
- Ollama: Local LLM inference
- BGE-M3: Embedding model
- Qwen 2.5:3b: Generation model
- PyMuPDF: PDF text extraction

## RAG Pipeline

### Document ingestion

1. Upload PDF.
2. Extract text page by page.
3. Clean and split text into chunks.
4. Generate embeddings using BGE-M3.
5. Store chunks and embeddings in PostgreSQL.

### Question answering

1. Receive user question.
2. Generate query embedding.
3. Retrieve relevant chunks using pgvector.
4. Pass retrieved context to Qwen.
5. Generate an answer with document references.

## Getting Started

### Prerequisites

- Docker Desktop
- Ollama installed locally
- Python 3.12+

### Install models

```bash
ollama pull bge-m3
ollama pull qwen2.5:3b

```

### Configure environment

```bash
cp .env.example .env
```

### Start application

```bash
docker compose up -d --build
```

### Access

- Frontend: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Current Limitations

- Fixed-size text chunking.
- No advanced reranking.
- Retrieval quality depends on embedding similarity.
- Ollama runs locally on the host machine.
- Not yet configured for public production deployment.

## Future Improvements

- Hybrid search.
- Reranking.
- Document management.
- Retrieval evaluation.
- Citation validation.
- Public deployment.
