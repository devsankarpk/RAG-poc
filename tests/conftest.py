from pathlib import Path

import pytest

from clinical_rag.config import Settings
from clinical_rag.ingestion.loader import load_corpus

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="session")
def corpus():
    return load_corpus(RAW)


@pytest.fixture()
def settings(tmp_path):
    return Settings(processed_dir=tmp_path / "processed", chroma_dir=tmp_path / "chroma")


def by_id(corpus, doc_id):
    return next(d for d in corpus if d.doc_id == doc_id)
