"""Embedding model factory.

DeepInfra serves an OpenAI-compatible embeddings endpoint, so LangChain's
``OpenAIEmbeddings`` works with ``base_url`` pointed at DeepInfra. Two settings
matter for non-OpenAI models:

* ``check_embedding_ctx_length=False`` - otherwise LangChain tokenises with
  tiktoken and sends token IDs, which only OpenAI models understand.
* ``tiktoken_enabled=False`` for the same reason.

``provider="fake"`` returns deterministic hash-based vectors, so the pipeline
and tests run without an API key or network.
"""
from __future__ import annotations

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from clinical_rag.config import Settings, get_settings


def get_embeddings(provider: str = "deepinfra", settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    if provider == "fake":
        return DeterministicFakeEmbedding(size=384)
    if provider != "deepinfra":
        raise ValueError(f"Unknown embeddings provider {provider!r}")
    if not settings.deepinfra_api_key:
        raise RuntimeError(
            "DEEPINFRA_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or pass --fake-embeddings for an offline dry run."
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.deepinfra_api_key,
        base_url=settings.deepinfra_base_url,
        check_embedding_ctx_length=False,
        tiktoken_enabled=False,
        chunk_size=64,  # texts per request
    )
