"""Build and open the Chroma vector stores (one collection per chunking strategy).

Chunks are also written to ``data/processed/chunks_<strategy>.jsonl``; the BM25
keyword index in the retrieval step is built from those files, so vector and
keyword search always see exactly the same chunks.
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from clinical_rag.config import Settings, collection_name, get_settings


def chunks_path(strategy: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.processed_dir / f"chunks_{strategy}.jsonl"


def save_chunks(chunks: list[Document], strategy: str, settings: Settings | None = None) -> Path:
    path = chunks_path(strategy, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps({"page_content": c.page_content, "metadata": c.metadata}, ensure_ascii=False) + "\n")
    return path


def load_chunks(strategy: str, settings: Settings | None = None) -> list[Document]:
    path = chunks_path(strategy, settings)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m clinical_rag.ingestion.build_index` first")
    with path.open(encoding="utf-8") as fh:
        return [Document(**json.loads(line)) for line in fh if line.strip()]


def open_vectorstore(strategy: str, embeddings: Embeddings, settings: Settings | None = None) -> Chroma:
    settings = settings or get_settings()
    return Chroma(
        collection_name=collection_name(strategy),
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_vectorstore(
    chunks: list[Document], strategy: str, embeddings: Embeddings, settings: Settings | None = None
) -> Chroma:
    """(Re)create the collection for ``strategy`` from ``chunks``."""
    store = open_vectorstore(strategy, embeddings, settings)
    store.delete_collection()  # rebuilds are idempotent
    store = open_vectorstore(strategy, embeddings, settings)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return store
