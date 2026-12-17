"""Parse the hospital's .docx clinical documents into structured blocks.

Each document is walked in body order so that paragraphs and tables keep their
position under the right heading. Every block records its section path
(e.g. "Antibiotics > Vancomycin"), which later becomes the citation target.

Document-level metadata (document ID, last-updated date, owner) is read from the
"Document: ... Last Updated: ..." line that follows the title in every file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

_HEADING_RE = re.compile(r"^Heading (\d)$")
_DOC_ID_RE = re.compile(r"Document:\s*(\S+)")
_UPDATED_RE = re.compile(r"Last Updated:\s*([A-Z][a-z]+ \d{4})")
_SOURCE_RE = re.compile(r"Source:\s*(.+?)(?=\s+(?:Maintained by|Last Updated|Review Committee):|$)")
_OWNER_RE = re.compile(r"(?:Maintained by|Review Committee):\s*(.+?)(?=\s+(?:Last Updated|Source|Review Committee):|$)")


@dataclass
class Block:
    """A heading, paragraph or table in document order."""

    kind: str  # "heading" | "paragraph" | "table"
    text: str  # plain text (paragraph/heading) or markdown (table)
    level: int = 0  # heading level (1-3); 0 for non-headings
    section: str = ""  # nearest Heading 2
    subsection: str = ""  # nearest Heading 3 under that Heading 2
    table_header: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)

    @property
    def section_path(self) -> str:
        return " > ".join(p for p in (self.section, self.subsection) if p)


@dataclass
class ParsedDocument:
    source_file: str
    title: str
    doc_id: str
    last_updated: str
    source: str
    owner: str
    blocks: list[Block]

    @property
    def version(self) -> str:
        """Human-readable version label used in citations."""
        return f"{self.doc_id} ({self.last_updated})" if self.last_updated else self.doc_id

    def base_metadata(self) -> dict[str, str]:
        return {
            "source_file": self.source_file,
            "doc_title": self.title,
            "doc_id": self.doc_id,
            "last_updated": self.last_updated,
            "version": self.version,
        }

    def to_markdown(self) -> str:
        """Whole document as markdown (used by the fixed-size baseline chunker)."""
        return "\n\n".join(b.text if b.kind != "heading" else f"{'#' * b.level} {b.text}" for b in self.blocks)


def _clean(text: str) -> str:
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def _cell_text(cell) -> str:
    return _clean(" ".join(p.text for p in cell.paragraphs))


def table_to_markdown(header: list[str], rows: list[list[str]]) -> str:
    def esc(s: str) -> str:
        return s.replace("|", "\\|")

    lines = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def row_to_text(header: list[str], row: list[str]) -> str:
    """Serialise one table row as 'Column: value' pairs, so it stands alone as a chunk."""
    return "; ".join(f"{h}: {v}" for h, v in zip(header, row) if v)


def _parse_table(table: Table) -> tuple[list[str], list[list[str]]]:
    rows = [[_cell_text(c) for c in r.cells] for r in table.rows]
    if not rows:
        return [], []
    return rows[0], [r for r in rows[1:] if any(r)]


def load_docx(path: str | Path) -> ParsedDocument:
    path = Path(path)
    document = docx.Document(str(path))

    title = ""
    meta_line = ""
    section = subsection = ""
    blocks: list[Block] = []

    for el in document.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(el, document)
            # Keep leading spaces in decision trees ("  ├─ ...") but drop empty lines.
            raw = para.text.rstrip()
            if not raw.strip():
                continue
            text = raw if raw.lstrip().startswith(("├", "└", "│")) else _clean(raw)
            style = para.style.name if para.style is not None else ""
            m = _HEADING_RE.match(style)
            if m:
                level = int(m.group(1))
                if level == 1:
                    title = title or text
                elif level == 2:
                    section, subsection = text, ""
                else:
                    subsection = text
                blocks.append(Block("heading", text, level, section, subsection))
                continue
            if not meta_line and "Document:" in text:
                meta_line = text
            blocks.append(Block("paragraph", text, 0, section, subsection))
        elif tag == "tbl":
            header, rows = _parse_table(Table(el, document))
            if not header:
                continue
            blocks.append(
                Block(
                    "table",
                    table_to_markdown(header, rows),
                    0,
                    section,
                    subsection,
                    table_header=header,
                    table_rows=rows,
                )
            )

    def _search(rx: re.Pattern[str]) -> str:
        m = rx.search(meta_line)
        return m.group(1).strip() if m else ""

    return ParsedDocument(
        source_file=path.name,
        title=title or path.stem,
        doc_id=_search(_DOC_ID_RE) or path.stem,
        last_updated=_search(_UPDATED_RE),
        source=_search(_SOURCE_RE),
        owner=_search(_OWNER_RE),
        blocks=blocks,
    )


def load_corpus(raw_dir: str | Path) -> list[ParsedDocument]:
    files = sorted(Path(raw_dir).glob("*.docx"))
    if not files:
        raise FileNotFoundError(f"No .docx files found in {raw_dir}")
    return [load_docx(f) for f in files if not f.name.startswith("~$")]
