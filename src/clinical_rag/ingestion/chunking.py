"""Three chunking strategies, so they can be compared in evaluation.

* ``fixed``    - baseline: recursive character splitting of the whole document
                 (800 chars, 120 overlap). Ignores structure.
* ``semantic`` - embedding-driven: splits where the cosine distance between
                 neighbouring lines jumps (the SemanticChunker idea, but
                 line-preserving). Run per Heading 2 section so that a chunk
                 never spans two guidelines.
* ``section``  - structure-aware: one chunk per Heading 3 (or Heading 2)
                 section. Tables are split into row groups that repeat the
                 header, so a dosing row is never separated from its column
                 names. Long sections are split on paragraph boundaries.

Every chunk carries the same metadata (document, section, version), which the
answer generator uses for citations. ``section`` and ``semantic`` chunks also
start with a short context line ("[CGH-RD-2024 | Renal Dosing Guide |
Antibiotics > Vancomycin]") so both BM25 and the embedding see where the text
came from.
"""
from __future__ import annotations

import bisect
from collections.abc import Iterable
from itertools import groupby

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from clinical_rag.config import CHUNK_STRATEGIES, Settings, get_settings
from clinical_rag.ingestion.loader import Block, ParsedDocument, row_to_text, table_to_markdown


def _context_line(doc: ParsedDocument, section_path: str) -> str:
    parts = [doc.doc_id, doc.title.split(" — ")[0]]
    if section_path:
        parts.append(section_path)
    return "[" + " | ".join(parts) + "]"


def _make_chunk(
    doc: ParsedDocument,
    text: str,
    *,
    strategy: str,
    section: str,
    subsection: str,
    content_type: str,
    with_context: bool = True,
) -> Document:
    section_path = " > ".join(p for p in (section, subsection) if p)
    body = f"{_context_line(doc, section_path)}\n{text}" if with_context else text
    meta = doc.base_metadata() | {
        "section": section,
        "subsection": subsection,
        "section_path": section_path,
        "content_type": content_type,
        "chunk_strategy": strategy,
    }
    return Document(page_content=body.strip(), metadata=meta)


def _assign_ids(chunks: list[Document]) -> list[Document]:
    counters: dict[tuple[str, str], int] = {}
    for c in chunks:
        key = (c.metadata["chunk_strategy"], c.metadata["doc_id"])
        counters[key] = counters.get(key, -1) + 1
        c.metadata["chunk_index"] = counters[key]
        c.metadata["chunk_id"] = f"{key[0]}-{key[1]}-{counters[key]:04d}"
    return chunks


# --------------------------------------------------------------------------- fixed


def chunk_fixed(docs: Iterable[ParsedDocument], settings: Settings | None = None) -> list[Document]:
    settings = settings or get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.fixed_chunk_size,
        chunk_overlap=settings.fixed_chunk_overlap,
        add_start_index=True,
    )
    chunks: list[Document] = []
    for doc in docs:
        text, offsets, sections = _markdown_with_offsets(doc)
        for piece in splitter.create_documents([text]):
            start = piece.metadata["start_index"]
            # Section of a fixed chunk = heading in force where the chunk starts.
            idx = bisect.bisect_right(offsets, start) - 1
            section, subsection = sections[idx] if idx >= 0 else ("", "")
            chunks.append(
                _make_chunk(
                    doc,
                    piece.page_content,
                    strategy="fixed",
                    section=section,
                    subsection=subsection,
                    content_type="mixed",
                    with_context=False,
                )
            )
    return _assign_ids(chunks)


def _markdown_with_offsets(doc: ParsedDocument) -> tuple[str, list[int], list[tuple[str, str]]]:
    parts: list[str] = []
    offsets: list[int] = []
    sections: list[tuple[str, str]] = []
    pos = 0
    for b in doc.blocks:
        piece = f"{'#' * b.level} {b.text}" if b.kind == "heading" else b.text
        offsets.append(pos)
        sections.append((b.section, b.subsection))
        parts.append(piece)
        pos += len(piece) + 2  # "\n\n" separator
    return "\n\n".join(parts), offsets, sections


# --------------------------------------------------------------------------- section


def _section_groups(doc: ParsedDocument) -> list[tuple[str, str, list[Block]]]:
    """Group non-heading blocks by (section, subsection), in document order."""
    groups = []
    body = [b for b in doc.blocks if b.kind != "heading"]
    for (section, subsection), blocks in groupby(body, key=lambda b: (b.section, b.subsection)):
        groups.append((section, subsection, list(blocks)))
    return groups


def _split_table(block: Block, max_chars: int) -> list[str]:
    """Split a table into row groups that each repeat the header."""
    pieces: list[str] = []
    current: list[list[str]] = []
    for row in block.table_rows:
        candidate = table_to_markdown(block.table_header, current + [row])
        if current and len(candidate) > max_chars:
            pieces.append(table_to_markdown(block.table_header, current))
            current = [row]
        else:
            current.append(row)
    if current:
        pieces.append(table_to_markdown(block.table_header, current))
    return pieces


def chunk_section(docs: Iterable[ParsedDocument], settings: Settings | None = None) -> list[Document]:
    settings = settings or get_settings()
    max_chars = settings.section_max_chars
    chunks: list[Document] = []

    for doc in docs:
        for section, subsection, blocks in _section_groups(doc):
            buffer: list[str] = []
            buffer_types: set[str] = set()

            def flush() -> None:
                if buffer:
                    ctype = "table" if buffer_types == {"table"} else "text" if buffer_types == {"paragraph"} else "mixed"
                    chunks.append(
                        _make_chunk(
                            doc,
                            "\n".join(buffer),
                            strategy="section",
                            section=section,
                            subsection=subsection,
                            content_type=ctype,
                        )
                    )
                    buffer.clear()
                    buffer_types.clear()

            for b in blocks:
                pieces = _split_table(b, max_chars) if b.kind == "table" else [b.text]
                for piece in pieces:
                    size = sum(len(x) + 1 for x in buffer)
                    if buffer and size + len(piece) > max_chars:
                        flush()
                    if b.kind == "table" and buffer:
                        piece = "\n" + piece + "\n"
                    buffer.append(piece)
                    buffer_types.add(b.kind)
            flush()

        # Drug-interaction style tables: also index each row on its own, so an
        # exact pair lookup ("warfarin + amiodarone") lands on a precise chunk.
        for b in doc.blocks:
            if b.kind == "table" and len(b.table_header) >= 4 and len(b.table_rows) > 3:
                for row in b.table_rows:
                    chunks.append(
                        _make_chunk(
                            doc,
                            row_to_text(b.table_header, row),
                            strategy="section",
                            section=b.section,
                            subsection=b.subsection,
                            content_type="table_row",
                        )
                    )
    return _assign_ids(chunks)


# --------------------------------------------------------------------------- semantic


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return 1.0 - dot / (na * nb) if na and nb else 1.0


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def semantic_breakpoints(
    units: list[str], embeddings: Embeddings, percentile: float = 90.0, window: int = 1
) -> list[int]:
    """Indices ``i`` where a new chunk should start before ``units[i]``.

    Same idea as LangChain's ``SemanticChunker`` (embed each unit together with
    its neighbours, break where the cosine distance to the next one is in the top
    ``100 - percentile``%), but it keeps line structure intact, which matters for
    dosing lists and decision trees.
    """
    if len(units) < 3:
        return []
    windows = [" ".join(units[max(0, i - window) : i + window + 1]) for i in range(len(units))]
    vectors = embeddings.embed_documents(windows)
    distances = [_cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)]
    threshold = _percentile(distances, percentile)
    breaks = []
    for i, d in enumerate(distances):
        # Never split right after a lead-in line such as "Penicillin allergy (severe):".
        if d > threshold and not units[i].rstrip().endswith(":"):
            breaks.append(i + 1)
    return breaks


def chunk_semantic(
    docs: Iterable[ParsedDocument],
    embeddings: Embeddings,
    settings: Settings | None = None,
    percentile: float = 90.0,
    min_chars: int = 200,
) -> list[Document]:
    """Embedding-driven chunking, run within each Heading 2 section.

    Units are lines; a table contributes one unit per row ("Column: value; ...").
    A sub-heading is attached to the line that follows it, so it can never end a
    chunk. Chunks are capped at ``section_max_chars`` and chunks shorter than
    ``min_chars`` are merged into the next one.
    """
    settings = settings or get_settings()
    max_chars = settings.section_max_chars
    chunks: list[Document] = []

    for doc in docs:
        for section, group in groupby((b for b in doc.blocks if b.kind != "heading"), key=lambda b: b.section):
            units: list[str] = []
            unit_subsections: list[str] = []
            last_sub = None
            for b in group:
                lines = (
                    [row_to_text(b.table_header, r) for r in b.table_rows] if b.kind == "table" else [b.text]
                )
                for i, line in enumerate(lines):
                    if i == 0 and b.subsection and b.subsection != last_sub:
                        line = f"### {b.subsection}\n{line}"
                        last_sub = b.subsection
                    units.append(line)
                    unit_subsections.append(b.subsection)
            if not units:
                continue

            breaks = set(semantic_breakpoints(units, embeddings, percentile))
            spans: list[list[int]] = [[]]
            for i, unit in enumerate(units):
                size = sum(len(units[j]) + 1 for j in spans[-1])
                if spans[-1] and (i in breaks or size + len(unit) > max_chars):
                    spans.append([])
                spans[-1].append(i)

            merged: list[list[int]] = []
            for span in spans:
                if merged and sum(len(units[j]) + 1 for j in merged[-1]) < min_chars and (
                    sum(len(units[j]) + 1 for j in merged[-1] + span) <= max_chars
                ):
                    merged[-1].extend(span)
                else:
                    merged.append(span)

            for span in merged:
                covered = list(dict.fromkeys(unit_subsections[j] for j in span if unit_subsections[j]))
                chunks.append(
                    _make_chunk(
                        doc,
                        "\n".join(units[j] for j in span),
                        strategy="semantic",
                        section=section,
                        subsection=unit_subsections[span[0]],
                        content_type="mixed",
                    )
                )
                chunks[-1].metadata["subsections_covered"] = "; ".join(covered)
    return _assign_ids(chunks)


# --------------------------------------------------------------------------- dispatch


def chunk_documents(
    docs: list[ParsedDocument],
    strategy: str,
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r}; expected one of {CHUNK_STRATEGIES}")
    if strategy == "fixed":
        return chunk_fixed(docs, settings)
    if strategy == "section":
        return chunk_section(docs, settings)
    if embeddings is None:
        raise ValueError("Semantic chunking needs an embeddings model")
    return chunk_semantic(docs, embeddings, settings)
