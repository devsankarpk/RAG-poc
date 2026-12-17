from clinical_rag.ingestion.chunking import chunk_documents
from clinical_rag.ingestion.embeddings import get_embeddings
from clinical_rag.ingestion.index import build_vectorstore, load_chunks, save_chunks


def test_build_and_query_chroma_offline(corpus, settings):
    emb = get_embeddings("fake")
    chunks = chunk_documents(corpus, "section", settings=settings)
    save_chunks(chunks, "section", settings)
    assert len(load_chunks("section", settings)) == len(chunks)

    store = build_vectorstore(chunks, "section", emb, settings)
    assert store._collection.count() == len(chunks)
    # Rebuilding must replace, not duplicate.
    store = build_vectorstore(chunks, "section", emb, settings)
    assert store._collection.count() == len(chunks)

    hits = store.similarity_search("vancomycin renal dosing", k=3, filter={"doc_id": "CGH-RD-2024"})
    assert hits and all(h.metadata["doc_id"] == "CGH-RD-2024" for h in hits)
