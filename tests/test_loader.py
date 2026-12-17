from conftest import by_id


def test_all_documents_load_with_metadata(corpus):
    ids = {d.doc_id for d in corpus}
    assert ids == {"CGH-CTG-2024", "CGH-DI-2024", "CGH-RD-2024", "CGH-IMG-2024"}
    for d in corpus:
        assert d.last_updated == "January 2024"
        assert d.version == f"{d.doc_id} (January 2024)"


def test_tables_are_parsed_with_headers(corpus):
    di = by_id(corpus, "CGH-DI-2024")
    tables = [b for b in di.blocks if b.kind == "table"]
    assert len(tables) == 7
    assert tables[0].table_header == ["Drug A", "Drug B", "Severity", "Interaction", "Clinical Action"]
    assert tables[0].section == "Anticoagulant Interactions"


def test_blocks_know_their_section_path(corpus):
    rd = by_id(corpus, "CGH-RD-2024")
    vanco = next(b for b in rd.blocks if b.kind == "table" and b.subsection == "Vancomycin")
    assert vanco.section_path == "Antibiotics > Vancomycin"
    # Exact dosing text must survive parsing untouched.
    assert any("15-20 mg/kg IV q48h" in cell for row in vanco.table_rows for cell in row)


def test_decision_tree_indentation_is_kept(corpus):
    img = by_id(corpus, "CGH-IMG-2024")
    assert any(b.text.startswith("  ├─") for b in img.blocks if b.kind == "paragraph")
