import os
import argparse
import json
from utils import (
    download_pdf,
    extract_text_from_pdf,
    chunk_text,
    get_embeddings,
    init_pinecone,
    upsert_pinecone,
    build_faiss_index,
    save_faiss,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="PDF URL to download", default="https://konverge.ai/pdf/Ebook-Agentic-AI.pdf")
    parser.add_argument("--file", help="Local PDF file to use instead of downloading", default=None)
    parser.add_argument("--index", help="Pinecone index name (if using Pinecone)", default=os.getenv("PINECONE_INDEX", "agentic-ai"))
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    pdf_path = args.file or "data/ebook.pdf"
    if args.file is None:
        print("Downloading PDF...")
        download_pdf(args.url, pdf_path)

    print("Extracting text...")
    text = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(text)} characters")

    print("Chunking text...")
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    print(f"Created {len(chunks)} chunks")

    print("Generating embeddings (OpenAI)...")
    embeddings = get_embeddings(chunks)

    ids = [f"chunk-{i}" for i in range(len(chunks))]
    metas = [{"text": chunks[i], "source": "Agentic AI eBook", "index": i} for i in range(len(chunks))]

    # Try Pinecone first
    try:
        print("Trying to upsert to Pinecone (if configured)...")
        idx = init_pinecone(args.index, dimension=len(embeddings[0]))
        upsert_pinecone(idx, ids, embeddings, metas)
        storage = "pinecone"
    except Exception as e:
        print("Pinecone not configured or failed, using FAISS fallback:", e)
        idx = build_faiss_index(embeddings)
        save_faiss(idx, ids, metas, path_base="data/faiss_index")
        storage = "faiss"

    # Save chunk mapping
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "metas": metas}, f, ensure_ascii=False, indent=2)

    print("Ingestion complete. Storage:", storage)


if __name__ == "__main__":
    main()
