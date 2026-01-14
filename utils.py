import os
import json
import pickle
import requests
from typing import List

from PyPDF2 import PdfReader
from openai import OpenAI

try:
    import pinecone
    _HAS_PINECONE = True
except Exception:
    _HAS_PINECONE = False

try:
    import faiss
    import numpy as np
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False


def download_pdf(url: str, dest: str):
    r = requests.get(url, stream=True)
    r.raise_for_status()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)


def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            texts.append(t)
    return "\n".join(texts)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    text = text.replace("\r", "")
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def get_embeddings(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model=model, input=texts)
    return [r.embedding for r in resp.data]


def init_pinecone(index_name: str, dimension: int):
    api_key = os.getenv("PINECONE_API_KEY")
    env = os.getenv("PINECONE_ENV")
    if not api_key or not env:
        raise RuntimeError("PINECONE_API_KEY or PINECONE_ENV not set")
    pinecone.init(api_key=api_key, environment=env)
    if index_name not in pinecone.list_indexes():
        pinecone.create_index(index_name, dimension=dimension)
    return pinecone.Index(index_name)


def upsert_pinecone(index, ids: List[str], vectors: List[List[float]], metas: List[dict]):
    to_upsert = [(ids[i], vectors[i], metas[i]) for i in range(len(ids))]
    batch_size = 100
    for i in range(0, len(to_upsert), batch_size):
        batch = to_upsert[i : i + batch_size]
        index.upsert(vectors=batch)


def query_pinecone(index, query_vector: List[float], top_k: int = 5):
    resp = index.query(queries=[query_vector], top_k=top_k, include_metadata=True)
    matches = resp["results"][0]["matches"]
    return [dict(id=m["id"], score=m["score"], metadata=m.get("metadata")) for m in matches]


def build_faiss_index(vectors: List[List[float]]):
    if not _HAS_FAISS:
        raise RuntimeError("faiss is not installed")
    arr = np.array(vectors).astype("float32")
    d = arr.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(arr)
    return index


def save_faiss(index, ids: List[str], metas: List[dict], path_base: str = "data/faiss_index"):
    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    faiss.write_index(index, path_base + ".index")
    with open(path_base + ".meta.pkl", "wb") as f:
        pickle.dump({"ids": ids, "metas": metas}, f)


def load_faiss(path_base: str = "data/faiss_index"):
    if not _HAS_FAISS:
        raise RuntimeError("faiss is not installed")
    index = faiss.read_index(path_base + ".index")
    with open(path_base + ".meta.pkl", "rb") as f:
        mm = pickle.load(f)
    return index, mm["ids"], mm["metas"]


def query_faiss(index, ids: List[str], metas: List[dict], query_vector: List[float], top_k: int = 5):
    vec = np.array(query_vector).astype("float32")[None, :]
    D, I = index.search(vec, top_k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        score = float(1.0 / (1.0 + dist))
        results.append({"id": ids[idx], "score": score, "metadata": metas[idx]})
    return results
