# Clinical Knowledge Base (RAG) — prototype

A retrieval-augmented generation system over City General Hospital's clinical
guidelines, drug-interaction database, renal dosing guide and imaging criteria,
for point-of-care decision support. The full brief is in
[`docs/problem-statement.docx`](docs/problem-statement.docx).

> **Prototype only.** Not for clinical use. Answers must always be checked
> against the cited source document.

## Plan

| Step | Scope | Status |
|---|---|---|
| 1 | Ingestion: parse .docx (text + tables + metadata), 3 chunking strategies, DeepInfra embeddings, Chroma | **done** |
| 2 | Retrieval & generation: hybrid search (vector + BM25, RRF), reranking, drug-synonym expansion, cited answers | next |
| 3 | Evaluation: gold Q&A set, accuracy / citation / exact-dose metrics, chunking comparison | planned |
| 4 | Streamlit web UI with patient-context fields and clickable citations | planned |

## Stack and deviations from the brief

| Brief asks for | This prototype uses | Why |
|---|---|---|
| OpenAI `text-embedding-3-large` | DeepInfra `Qwen/Qwen3-Embedding-8B` (configurable) | DeepInfra serves an OpenAI-compatible API; open embedding model with strong retrieval benchmarks |
| Pinecone / Weaviate / pgvector | Chroma (local, persistent) | Zero-infrastructure for a prototype; swap via LangChain's vector-store interface |
| GPT-4o | DeepInfra-hosted LLM (step 2) | Same OpenAI-compatible client |
| Cohere Rerank / cross-encoder | Cross-encoder reranker (step 2) | Allowed by the brief |

Framework: Python 3.10+, LangChain.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # then put your DEEPINFRA_API_KEY in .env
```

## Build the index (step 1)

```bash
python -m clinical_rag.ingestion.build_index              # all 3 strategies
python -m clinical_rag.ingestion.build_index -s section   # just one
python -m clinical_rag.ingestion.build_index --fake-embeddings   # offline, no API key
```

This writes:

* `chroma_db/` — one Chroma collection per strategy: `cgh_fixed`, `cgh_semantic`, `cgh_section`
* `data/processed/chunks_<strategy>.jsonl` — the same chunks, for the BM25 index in step 2

Run the tests (offline, no key needed):

```bash
pytest
```

## How ingestion works

**Parsing** (`src/clinical_rag/ingestion/loader.py`). Each .docx is walked in body
order, so tables stay under the heading they belong to. Every block records its
section path (e.g. `Antibiotics > Vancomycin`). Document ID and version come from
the `Document: … Last Updated: …` line under each title. Tables keep their header
row, and dosing text is not rewritten in any way, so "15-20 mg/kg IV q48h" stays
exactly as written.

**Chunking** (`src/clinical_rag/ingestion/chunking.py`), three strategies to compare in step 3:

| Strategy | How it splits | Notes |
|---|---|---|
| `fixed` | 800-char recursive splits, 120 overlap, over the whole document | Baseline. Can cut a dosing table away from its header. |
| `semantic` | Embeds each line with its neighbours, breaks where cosine distance jumps (top 10%), within each guideline | Never breaks after a lead-in line like "Penicillin allergy (severe):". |
| `section` | One chunk per sub-section; tables split into row groups that repeat the header; each drug-interaction row also indexed on its own | Built for citations and exact drug-pair lookups. |

Every chunk carries `doc_id`, `doc_title`, `version`, `section`, `subsection`,
`section_path` and `chunk_id`, which the answer generator will use to cite
"guideline, section and version" as the brief requires. Section and semantic chunks
also start with a context line, e.g.
`[CGH-RD-2024 | Renal Dosing Guide | Antibiotics > Vancomycin]`, so both BM25
and the embedding model see where the text came from.

Current chunk counts: fixed 95, semantic ~100 (depends on the embedding model), section 186 (105 section chunks + 81 single interaction/table rows).

## Repository layout

```
data/raw/                  source .docx documents
docs/                      problem statement
src/clinical_rag/
  config.py                settings (.env), collection names
  ingestion/
    loader.py              .docx -> structured blocks + metadata
    chunking.py            fixed / semantic / section chunkers
    embeddings.py          DeepInfra (OpenAI-compatible) or offline fake embeddings
    index.py               Chroma build/open, chunk JSONL files
    build_index.py         CLI
tests/                     offline tests
```
