# Enterprise RAG Document Chatbot

This repository is a compact Python reference implementation derived from the supplied project report for the **Enterprise Document Intelligence & Retrieval-Augmented Generation (RAG) Q&A Chatbot**. The report describes a production architecture using Python, LangChain/LangGraph, Pinecone, OpenAI GPT-4o, FastAPI and AWS. 

## What this demo implements

- FastAPI chat endpoint
- Department-aware retrieval
- Local TF-IDF semantic-style retrieval as a dependency-light substitute for Pinecone/BM25
- Context assembly
- Optional OpenAI GPT-4o generation
- Source citation formatting
- Citation identifier validation and zero-relevance abstention
- Health endpoint

The supplied report describes additional production components such as OCR, SharePoint/S3 ingestion, Pinecone metadata filtering, BM25 + vector RRF, cross-encoder reranking, LangGraph orchestration, RAGAS evaluation, RBAC, Docker/AWS deployment and observability. Those are intentionally represented as extension points rather than pretending this small demo is the complete production system.

## Architecture

```text
User
  |
  v
FastAPI
  |
  v
Access-aware Retriever
  |
  +--> Local TF-IDF demo
  |      (production: BM25 + Pinecone + RRF)
  |
  v
Context
  |
  v
OpenAI GPT-4o (optional)
  |
  v
Citation / Grounding Guardrail
  |
  v
Response
```

## Project structure

```text
Project1_RAG_Document_Chatbot/
├── app.py
└── README.md
```

## Requirements

Python 3.10+ recommended.

```bash
pip install fastapi uvicorn pydantic scikit-learn openai
```

## Run

```bash
python app.py
```

API:

```text
POST http://localhost:8000/api/v1/chat
```

Example:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What is the remote work policy?","department":"hr"}'
```

Swagger UI:

```text
http://localhost:8000/docs
```

## Optional OpenAI generation

Set:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o"
```

Without an API key, the project uses a deterministic local response so that the retrieval flow can still be demonstrated.

## Mapping to the supplied report

The report specifies structural/recursive chunking, `text-embedding-3-large`, Pinecone, hybrid BM25 + vector retrieval with RRF, cross-encoder reranking, LangChain/LangGraph, GPT-4o, guardrails, FastAPI, RBAC and RAGAS evaluation. The demo keeps the core RAG idea executable in one Python file while avoiding fake cloud credentials or inaccessible enterprise systems.

## Reproducible evaluation

Run `python evaluation.py` after installing the dependencies above. The benchmark uses the four bundled synthetic documents and reports retrieval Precision@3, Recall@3, MRR and latency, plus citation and department-filter checks. It does not measure generation faithfulness or prove production RBAC (department is caller-supplied), prompt-injection immunity, Pinecone or AWS deployment.

## Suggested production extensions

1. Replace `InMemoryRetriever` with Pinecone + BM25/RRF.
2. Add PDF/DOCX extraction and Tesseract OCR.
3. Add metadata and RBAC filters before retrieval.
4. Add cross-encoder reranking.
5. Add LangGraph query classification/clarification/retrieval/synthesis.
6. Add RAGAS evaluation and regression tests.
7. Add Redis caching, Docker and AWS deployment.
