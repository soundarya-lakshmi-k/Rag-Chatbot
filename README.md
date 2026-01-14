# RAG Chatbot — Agentic AI eBook

This repository implements a Retrieval-Augmented Generation (RAG) chatbot that answers questions strictly grounded in the provided knowledge base: the Agentic AI eBook (https://konverge.ai/pdf/Ebook-Agentic-AI.pdf).

Features
- Ingests the PDF, chunks text, generates embeddings, and stores them in Pinecone (or local FAISS fallback).
- RAG pipeline: retrieve top chunks and generate an answer constrained to those chunks.
- FastAPI endpoint `/chat` returning answer, retrieved contexts, and confidence score.

Requirements
- Python 3.9+
- OpenAI API key (for embeddings + LLM): `OPENAI_API_KEY`
- (Optional) Pinecone credentials to use Pinecone as vector DB: `PINECONE_API_KEY`, `PINECONE_ENV`, `PINECONE_INDEX`

Quick setup
1. Create a virtualenv and install requirements:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Set environment variables:

```bash
set OPENAI_API_KEY=sk-...
# Optional: use Pinecone
set PINECONE_API_KEY=...
set PINECONE_ENV=us-west1-gcp
set PINECONE_INDEX=agentic-ai
```

3. Ingest the PDF (downloads and indexes):

```bash
python ingest.py --url https://konverge.ai/pdf/Ebook-Agentic-AI.pdf
```

4. Run the API server:

```bash
uvicorn app:app --reload --port 8000
```

5. Example query (POST to `http://localhost:8000/chat`):

```json
{ "query": "What is the definition of agentic AI?", "top_k": 4 }
```

Deliverables in this repo
- `ingest.py` — PDF ingestion, chunking, embeddings, index storage
- `app.py` — FastAPI RAG chat API
- `utils.py` — helper utilities (chunking, embedding, vector-store adapters)
- `sample_queries.txt` — 6 example queries

Short architecture
- Ingestion: extract PDF text → chunk → embeddings → upsert vectors into Pinecone (or FAISS fallback).
- Runtime: receive user query → embed query → retrieve nearest chunks → call LLM with system/instruction forcing grounding in chunks → return answer + contexts + confidence (based on similarity scores).

Notes
- This project uses OpenAI for embeddings and LLM responses. If Pinecone credentials are not provided, it will use a local FAISS index at `data/faiss_index`.
