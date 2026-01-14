import os
import json
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

from utils import get_embeddings, load_faiss, query_faiss

# Load environment variables
load_dotenv()

try:
    import pinecone
    _HAS_PINECONE = True
except Exception:
    _HAS_PINECONE = False

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class ChatRequest(BaseModel):
    query: str
    top_k: int = 4


@app.get("/")
async def root():
    return FileResponse("index.html", media_type="text/html")


@app.post("/chat")
async def chat(req: ChatRequest):
    if not os.getenv("OPENAI_API_KEY"):
        return {"error": "OPENAI_API_KEY not set"}

    query = req.query
    top_k = req.top_k

    # Get embedding for query
    q_emb = get_embeddings([query])[0]

    contexts = []
    scores = []

    # Try Pinecone if configured
    pinecone_index = os.getenv("PINECONE_INDEX")
    if _HAS_PINECONE and os.getenv("PINECONE_API_KEY") and pinecone_index:
        pinecone.init(api_key=os.getenv("PINECONE_API_KEY"), environment=os.getenv("PINECONE_ENV"))
        idx = pinecone.Index(pinecone_index)
        resp = idx.query(queries=[q_emb], top_k=top_k, include_metadata=True)
        matches = resp["results"][0]["matches"]
        for m in matches:
            contexts.append(m["metadata"]["text"])
            scores.append(float(m.get("score", 0.0)))
    else:
        # FAISS fallback
        try:
            index, ids, metas = load_faiss(path_base="data/faiss_index")
            faiss_matches = query_faiss(index, ids, metas, q_emb, top_k=top_k)
            for m in faiss_matches:
                contexts.append(m["metadata"]["text"])
                scores.append(float(m.get("score", 0.0)))
        except Exception as e:
            return {"error": "No vector store configured or failed to load FAISS: " + str(e)}

    # Build prompt enforcing grounding
    system = (
        "You are an assistant that must answer questions strictly using the provided context chunks. "
        "If the answer cannot be found in the context, respond with: 'I don't know based on the provided document.' "
        "Do not hallucinate or use external knowledge."
    )

    joined_contexts = "\n\n---\n\n".join([f"(chunk {i}): {c}" for i, c in enumerate(contexts)])

    user_msg = (
        f"Context:\n{joined_contexts}\n\nQuestion: {query}\n\nAnswer concisely and cite the chunk numbers when referencing specific context."
    )

    # Call LLM
    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
        max_tokens=512,
        temperature=0.0,
    )
    answer = resp.choices[0].message.content.strip()

    # Compute confidence as normalized average score
    conf = 0.0
    if scores:
        # scores from pinecone may be similarity (0-1) or from faiss we made 1/(1+dist)
        avg = sum(scores) / len(scores)
        conf = max(0.0, min(1.0, avg))

    return {"answer": answer, "contexts": contexts, "confidence": conf}
