import pytest

from clinical_rag.config import CHUNK_STRATEGIES
from clinical_rag.ingestion.chunking import chunk_documents, semantic_breakpoints
from clinical_rag.ingestion.embeddings import get_embeddings

REQUIRED_META = {"doc_id", "doc_title", "version", "section", "subsection", "section_path", "chunk_id", "chunk_strategy"}


@pytest.fixture(scope="module")
def fake_embeddings():
    return get_embeddings("fake")


@pytest.mark.parametrize("strategy", CHUNK_STRATEGIES)
def test_every_chunk_has_citation_metadata(corpus, fake_embeddings, strategy):
    chunks = chunk_documents(corpus, strategy, embeddings=fake_embeddings)
    assert chunks
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    for c in chunks:
        assert REQUIRED_META <= c.metadata.keys()
        assert c.metadata["chunk_strategy"] == strategy
        assert c.page_content.strip()


@pytest.mark.parametrize("strategy", CHUNK_STRATEGIES)
def test_chunks_respect_size_cap(corpus, fake_embeddings, settings, strategy):
    chunks = chunk_documents(corpus, strategy, embeddings=fake_embeddings, settings=settings)
    cap = settings.fixed_chunk_size if strategy == "fixed" else settings.section_max_chars
    # +100 allows for the context line prepended to section/semantic chunks.
    assert max(len(c.page_content) for c in chunks) <= cap + 100


def test_section_chunks_keep_table_header_with_rows(corpus):
    chunks = chunk_documents(corpus, "section")
    vanco = [c for c in chunks if c.metadata["section_path"] == "Antibiotics > Vancomycin"]
    table_chunk = next(c for c in vanco if "q48h" in c.page_content and "|" in c.page_content)
    assert "| CrCl (mL/min) | Loading Dose | Maintenance Dose | Monitoring |" in table_chunk.page_content
    assert table_chunk.page_content.startswith("[CGH-RD-2024 | Renal Dosing Guide | Antibiotics > Vancomycin]")


def test_interaction_rows_are_indexed_individually(corpus):
    chunks = chunk_documents(corpus, "section")
    rows = [c for c in chunks if c.metadata["content_type"] == "table_row"]
    metformin = [c for c in rows if "Drug A: Metformin; Drug B: Contrast dye" in c.page_content]
    assert len(metformin) == 1
    assert "Hold metformin day of and 48h after contrast" in metformin[0].page_content
    assert metformin[0].metadata["doc_id"] == "CGH-DI-2024"


def test_semantic_never_breaks_after_lead_in_line(fake_embeddings):
    units = ["Intro text one", "Penicillin allergy (severe):", "Levofloxacin 750mg IV/PO daily", "Other", "More"]
    breaks = semantic_breakpoints(units, fake_embeddings, percentile=0)
    assert 2 not in breaks  # would separate the lead-in from its drug


def test_fixed_chunks_get_section_from_offset(corpus):
    chunks = chunk_documents(corpus, "fixed")
    hit = next(c for c in chunks if "Round to nearest 250mg" in c.page_content)
    assert hit.metadata["doc_id"] == "CGH-RD-2024"
    assert hit.metadata["section"] == "Antibiotics"
