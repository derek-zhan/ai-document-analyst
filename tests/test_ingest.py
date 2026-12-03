"""Tests for Day 6 ingestion. Each test builds its own small files in a temporary folder
(pytest's tmp_path), so they never depend on the real corpus changing."""

import json
from pathlib import Path

from fpdf import FPDF

from app.ingest import (
    Chunk,
    Page,
    chunk_page,
    clean_text,
    document_titles,
    load_corpus,
    load_csv_file,
    run_ingestion,
)


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with one page per string; an empty string makes a blank page (like a scan)."""
    pdf = FPDF()
    for text in pages:
        pdf.add_page()
        if text:
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 6, text)
    pdf.output(str(path))
    return path


# --- Step 1: pages and CSV rows ------------------------------------------------

def test_text_file_becomes_one_page_named_by_file(tmp_path):
    (tmp_path / "note.md").write_text("# Title\nBody text.", encoding="utf-8")
    pages, _ = load_corpus(tmp_path)
    assert [(p.source, p.page) for p in pages] == [("note.md", 1)]  # file name, not full path


def test_csv_rows_carry_their_column_names(tmp_path):
    path = tmp_path / "assets.csv"
    path.write_text("asset_id,next_due\nA-1,2026-01-01\nA-2,2027-01-01\n", encoding="utf-8")
    rows = load_csv_file(path)
    assert [r.page for r in rows] == [1, 2]
    assert rows[1].text == "asset_id: A-2 | next_due: 2027-01-01"


def test_corpus_order_is_sorted(tmp_path):
    for name in ["b.txt", "a.txt", "c.txt"]:
        (tmp_path / name).write_text(f"content of {name}", encoding="utf-8")
    pages, _ = load_corpus(tmp_path)
    assert [p.source for p in pages] == ["a.txt", "b.txt", "c.txt"]


# --- Step 2: PDFs --------------------------------------------------------------

def test_pdf_keeps_real_page_numbers(tmp_path):
    make_pdf(tmp_path / "manual.pdf", ["First page text", "Second page text"])
    pages, _ = load_corpus(tmp_path)
    assert [(p.page, p.text) for p in pages] == [(1, "First page text"), (2, "Second page text")]


# --- Step 3: cleaning ----------------------------------------------------------

def test_clean_removes_banner_but_keeps_title():
    raw = "CAL-200 Manual  |  SYNTHETIC DEMO DOCUMENT - fictional company and data\nBody"
    assert clean_text(raw) == "CAL-200 Manual\nBody"


def test_clean_removes_page_footer_and_table_padding():
    raw = "| Weight        | 1.6 kg     |\nPage 1 of 2"
    assert clean_text(raw) == "| Weight | 1.6 kg |"


def test_clean_keeps_identical_rows():
    # Two identical readings are real data, not noise: cleaning must not merge them.
    row = "| 100.0 | 100.02 | +0.02 | Pass |"
    assert clean_text(f"{row}\n{row}") == f"{row}\n{row}"


# --- Step 4: chunking ----------------------------------------------------------

def table_page(rows: int = 30) -> Page:
    lines = [f"| E-{100 + i} | Error number {i} meaning | Action for error {i} |" for i in range(rows)]
    return Page(source="manual.pdf", page=4, text="\n".join(lines))


def test_chunks_respect_max_size():
    assert all(len(c.text) <= 300 for c in chunk_page(table_page(), max_chars=300, overlap_chars=80))


def test_chunks_never_split_a_line():
    page = table_page()
    original_lines = set(page.text.splitlines())
    for chunk in chunk_page(page, max_chars=300, overlap_chars=80):
        assert set(chunk.text.splitlines()) <= original_lines


def test_consecutive_chunks_overlap():
    chunks = chunk_page(table_page(), max_chars=300, overlap_chars=80)
    assert len(chunks) > 1
    for first, second in zip(chunks, chunks[1:]):
        assert second.text.splitlines()[0] == first.text.splitlines()[-1]


def test_long_line_is_split_on_spaces():
    page = Page(source="x.txt", page=1, text=" ".join(["word"] * 200))  # one 999-char line
    chunks = chunk_page(page, max_chars=100, overlap_chars=0)
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(token == "word" for c in chunks for token in c.text.split())


def test_chunk_ids_are_deterministic():
    first = [c.id for c in chunk_page(table_page(), max_chars=300)]
    second = [c.id for c in chunk_page(table_page(), max_chars=300)]
    assert first == second
    assert first[0] == "manual.pdf#p4#c0"


# --- Step 5: contextual headers --------------------------------------------------

def test_embedding_text_adds_context_but_text_stays_original():
    chunk = Chunk(source="manual.pdf", page=4, index=1, text="| E-106 | fault |", title="CAL-200 Manual")
    assert chunk.embedding_text == "[CAL-200 Manual | manual.pdf | page 4]\n| E-106 | fault |"
    assert chunk.text == "| E-106 | fault |"


def test_titles_come_from_first_line_or_csv_name():
    pages = [
        Page(source="sop.md", page=1, text="# SOP-022 Handling\nBody"),
        Page(source="assets.csv", page=1, text="asset_id: A-1"),
    ]
    assert document_titles(pages) == {"sop.md": "SOP-022 Handling", "assets.csv": "assets.csv"}


# --- Step 6: ingestion report and output -----------------------------------------

def test_report_flags_blank_pdf_pages_as_partial(tmp_path):
    make_pdf(tmp_path / "half-scanned.pdf", ["Real text on page one", ""])
    pages, reports = load_corpus(tmp_path)
    assert [p.page for p in pages] == [1]
    assert reports[0].status == "partial"
    assert reports[0].empty_pages == [2]


def test_report_flags_fully_blank_pdf_as_failed(tmp_path):
    make_pdf(tmp_path / "scanned.pdf", ["", ""])
    pages, reports = load_corpus(tmp_path)
    assert pages == []
    assert reports[0].status == "failed"
    assert "OCR" in reports[0].error


def test_corrupt_file_fails_without_stopping_the_run(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "good.txt").write_text("Still ingested.", encoding="utf-8")
    pages, reports = load_corpus(tmp_path)
    assert [p.source for p in pages] == ["good.txt"]
    assert {r.source: r.status for r in reports} == {"broken.pdf": "failed", "good.txt": "ok"}


def test_unsupported_and_hidden_files(tmp_path):
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / ".DS_Store").write_bytes(b"")
    _, reports = load_corpus(tmp_path)
    assert [(r.source, r.status) for r in reports] == [("image.png", "skipped")]


def test_run_ingestion_writes_jsonl_and_report(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "note.md").write_text("# Note\nSome content here.", encoding="utf-8")
    chunks, _ = run_ingestion(corpus, tmp_path / "out")

    lines = (tmp_path / "out" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert len(lines) == len(chunks) == 1
    assert record["id"] == "note.md#p1#c0"
    assert record["title"] == "Note"
    report = json.loads((tmp_path / "out" / "ingestion_report.json").read_text(encoding="utf-8"))
    assert report[0]["status"] == "ok"
