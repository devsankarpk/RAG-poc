"""CLI: parse the documents, chunk them with each strategy, embed, and store in Chroma.

Examples
--------
    python -m clinical_rag.ingestion.build_index                 # all strategies, DeepInfra embeddings
    python -m clinical_rag.ingestion.build_index -s section      # one strategy
    python -m clinical_rag.ingestion.build_index --fake-embeddings   # offline dry run
"""
from __future__ import annotations

import argparse
import statistics
import time

from clinical_rag.config import CHUNK_STRATEGIES, collection_name, get_settings
from clinical_rag.ingestion.chunking import chunk_documents
from clinical_rag.ingestion.embeddings import get_embeddings
from clinical_rag.ingestion.index import build_vectorstore, save_chunks
from clinical_rag.ingestion.loader import load_corpus


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--strategy", choices=[*CHUNK_STRATEGIES, "all"], default="all")
    parser.add_argument("--fake-embeddings", action="store_true", help="use offline hash embeddings (no API key)")
    parser.add_argument("--chunks-only", action="store_true", help="write chunk JSONL files but skip Chroma")
    args = parser.parse_args(argv)

    settings = get_settings()
    docs = load_corpus(settings.raw_dir)
    print(f"Loaded {len(docs)} documents from {settings.raw_dir}:")
    for d in docs:
        n_tables = sum(b.kind == "table" for b in d.blocks)
        print(f"  - {d.doc_id:<14} {d.title}  ({len(d.blocks)} blocks, {n_tables} tables, updated {d.last_updated})")

    embeddings = get_embeddings("fake" if args.fake_embeddings else "deepinfra", settings)
    strategies = CHUNK_STRATEGIES if args.strategy == "all" else (args.strategy,)

    print()
    print(f"{'strategy':<10} {'chunks':>6} {'mean chars':>10} {'max chars':>9}  collection")
    for strategy in strategies:
        t0 = time.time()
        chunks = chunk_documents(docs, strategy, embeddings=embeddings, settings=settings)
        save_chunks(chunks, strategy, settings)
        if not args.chunks_only:
            build_vectorstore(chunks, strategy, embeddings, settings)
        sizes = [len(c.page_content) for c in chunks]
        print(
            f"{strategy:<10} {len(chunks):>6} {statistics.mean(sizes):>10.0f} {max(sizes):>9}  "
            f"{collection_name(strategy)}  ({time.time() - t0:.1f}s)"
        )
    print(f"\nChunks written to {settings.processed_dir}; Chroma at {settings.chroma_dir}")


if __name__ == "__main__":
    main()
