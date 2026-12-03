"""Document ingestion: turn files of any format into Page records that remember their source.

Day 6, built step by step:
  Step 1  Page model + text-file and CSV loaders
  Step 2  PDF loader (one Page per PDF page)
  Step 3  Cleaning
  Step 4  Chunking with overlap
  Step 5  Contextual headers + chunk-size comparison
  Step 6  Ingestion report + save chunks to JSONL   <- you are here

Run:  python -m app.ingest   (writes data/processed/chunks.jsonl and ingestion_report.json)
"""

import csv
import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pypdf import PdfReader

# File types we treat as plain text. Each becomes ONE Page (page number 1).
TEXT_SUFFIXES = {".txt", ".md"}


class Page(BaseModel):
    """One page of one document: the unit everything after ingestion works with."""

    source: str  # file name, e.g. "sop-022-out-of-tolerance.md" (used later for citations)
    page: int    # 1-based page number; text files only have page 1
    text: str


def load_text_file(path: Path) -> list[Page]:
    """Load a .txt/.md/.csv file as a single Page."""
    text = path.read_text(encoding="utf-8")
    return [Page(source=path.name, page=1, text=text)]


def load_csv_file(path: Path) -> list[Page]:
    """Load a CSV as one Page per data row, with every value labelled by its column name.

    A raw row like "A-3002,THM-050,...,2026-01-15,2026-07-15" is meaningless once it is
    separated from the header row. "last_calibration: 2026-01-15 | next_due: 2026-07-15"
    still makes sense on its own, which is what retrieval needs.
    For CSVs, `page` holds the row number (1 = first data row) so citations can point at it.
    """
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Page(
            source=path.name,
            page=row_number,
            text=" | ".join(f"{column}: {value}" for column, value in row.items() if value),
        )
        for row_number, row in enumerate(rows, start=1)
    ]


def load_pdf_file(path: Path) -> list[Page]:
    """Load a PDF as one Page per PDF page, keeping the real page number for citations."""
    reader = PdfReader(path)
    # enumerate(..., start=1): people cite "page 1", not "page 0".
    # Pages with no text are KEPT here (text=""): load_corpus records them in the
    # ingestion report and then drops them, so nothing disappears without a trace.
    return [
        Page(source=path.name, page=page_number, text=pdf_page.extract_text() or "")
        for page_number, pdf_page in enumerate(reader.pages, start=1)
    ]


# --- Step 3: cleaning --------------------------------------------------------
# Each rule targets one KNOWN kind of noise in this corpus. Cleaning is deliberately
# conservative: a rule that deletes a fact is worse than a little leftover noise.

# The banner repeated on every synthetic page, e.g. "  |  SYNTHETIC DEMO DOCUMENT - ...".
# Removing only the banner keeps the document title that precedes it in PDF headers.
BANNER = re.compile(r"\s*\|?\s*\*?SYNTHETIC DEMO DOCUMENT - fictional compan(?:y|ies) and data\*?")
# PDF footers like "Page 1 of 2": the page number is already stored in Page.page.
FOOTER = re.compile(r"^Page \d+ of \d+$", re.MULTILINE)
# Runs of spaces/tabs (table padding) -> one space.
SPACES = re.compile(r"[ \t]+")
# 3+ line breaks -> one blank line.
BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = BANNER.sub("", text)
    text = FOOTER.sub("", text)
    text = SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = BLANK_LINES.sub("\n\n", text)
    return text.strip()


# --- Step 6: loading the corpus with an ingestion report ------------------------

LOADERS = {".txt": load_text_file, ".md": load_text_file, ".csv": load_csv_file, ".pdf": load_pdf_file}


class FileReport(BaseModel):
    """What happened to one file. Saved with every run, so missing content is visible."""

    source: str
    status: Literal["ok", "partial", "failed", "skipped"]
    pages_total: int = 0
    empty_pages: list[int] = []  # pages with no text after cleaning (scanned? blank?)
    error: str | None = None


def load_corpus(directory: Path) -> tuple[list[Page], list[FileReport]]:
    """Load every supported file in a directory, in a stable (sorted) order, cleaned.

    One bad file never stops the run: it is recorded as failed and the rest continue.
    """
    pages: list[Page] = []
    reports: list[FileReport] = []
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue  # hidden files such as .DS_Store
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            reports.append(FileReport(source=path.name, status="skipped", error="unsupported file type"))
            continue
        try:
            raw_pages = loader(path)
        except Exception as exc:  # corrupt PDF, bad encoding, ...: record it and move on
            reports.append(FileReport(source=path.name, status="failed", error=f"{type(exc).__name__}: {exc}"))
            continue

        # model_copy(update=...) returns a new Page; the raw loaders stay simple and testable.
        cleaned = [page.model_copy(update={"text": clean_text(page.text)}) for page in raw_pages]
        with_text = [page for page in cleaned if page.text]
        empty = [page.page for page in cleaned if not page.text]
        if not with_text:
            status = "failed"  # e.g. a fully scanned PDF: nothing is searchable
        elif empty:
            status = "partial"
        else:
            status = "ok"
        reports.append(FileReport(
            source=path.name,
            status=status,
            pages_total=len(cleaned),
            empty_pages=empty,
            error="no extractable text (scanned? needs OCR)" if status == "failed" else None,
        ))
        pages.extend(with_text)
    return pages, reports


# --- Step 4: chunking with overlap ---------------------------------------------

class Chunk(BaseModel):
    """A piece of one page: the unit we will embed, search and cite."""

    source: str
    page: int
    index: int  # position of this chunk within its page (0, 1, 2, ...)
    text: str
    title: str = ""  # document title, so the chunk still says what it belongs to

    @property
    def embedding_text(self) -> str:
        """What we will embed on Day 7: a contextual header + the chunk text.
        A chunk like "| E-106 | Temperature compensation fault |" says nothing about
        which device it describes; the header supplies that."""
        return f"[{self.title} | {self.source} | page {self.page}]\n{self.text}"

    @property
    def id(self) -> str:
        # Deterministic ID: the same corpus always produces the same IDs. Evaluations
        # (Day 10) can then say "the right answer is in chunk X" and stay valid across runs.
        return f"{self.source}#p{self.page}#c{self.index}"


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """Rare case: one line longer than a whole chunk. Split it on spaces, never mid-word."""
    pieces, current = [], ""
    for word in line.split(" "):
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def chunk_page(page: Page, max_chars: int = 500, overlap_chars: int = 100) -> list[Chunk]:
    """Pack whole lines into chunks of up to max_chars; each new chunk starts by repeating
    the last lines (up to overlap_chars) of the previous one.

    Cutting only between lines means a table row or bullet point is never split in half.
    """
    lines: list[str] = []
    for line in page.text.splitlines():
        lines.extend(_split_long_line(line, max_chars) if len(line) > max_chars else [line])

    chunks_text: list[str] = []
    current: list[str] = []
    for line in lines:
        candidate_length = len("\n".join(current + [line]))
        if current and candidate_length > max_chars:
            chunks_text.append("\n".join(current))
            # Overlap: carry trailing lines of the finished chunk into the next one.
            carry: list[str] = []
            for previous in reversed(current):
                if len("\n".join([previous] + carry)) > overlap_chars:
                    break
                carry.insert(0, previous)
            # Never let the carried lines plus the new line exceed the limit.
            if len("\n".join(carry + [line])) > max_chars:
                carry = []
            current = carry
        current.append(line)
    if current:
        chunks_text.append("\n".join(current))

    return [
        Chunk(source=page.source, page=page.page, index=i, text=text)
        for i, text in enumerate(chunks_text)
        if text.strip()
    ]


def document_titles(pages: list[Page]) -> dict[str, str]:
    """Title of each document: the first line of its first page (Markdown '#' removed).
    CSV rows have no title line, so they use the file name."""
    titles: dict[str, str] = {}
    for page in pages:
        if page.source in titles:
            continue
        first_line = page.text.splitlines()[0] if page.text else ""
        titles[page.source] = page.source if page.source.endswith(".csv") else first_line.lstrip("# ").strip()
    return titles


def chunk_pages(pages: list[Page], max_chars: int = 500, overlap_chars: int = 100) -> list[Chunk]:
    titles = document_titles(pages)
    return [
        chunk.model_copy(update={"title": titles[page.source]})
        for page in pages
        for chunk in chunk_page(page, max_chars, overlap_chars)
    ]


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Write one JSON object per line (JSONL): easy to stream, diff and load into a database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps({"id": chunk.id, **chunk.model_dump()}, ensure_ascii=False) + "\n")


def run_ingestion(
    corpus_dir: Path, output_dir: Path, max_chars: int = 500, overlap_chars: int = 100
) -> tuple[list[Chunk], list[FileReport]]:
    """The whole pipeline: load -> clean -> chunk -> save chunks + report."""
    pages, reports = load_corpus(corpus_dir)
    chunks = chunk_pages(pages, max_chars, overlap_chars)
    save_chunks(chunks, output_dir / "chunks.jsonl")
    (output_dir / "ingestion_report.json").write_text(
        json.dumps([r.model_dump() for r in reports], indent=2), encoding="utf-8"
    )
    return chunks, reports


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    chunks, reports = run_ingestion(root / "data" / "corpus", root / "data" / "processed")

    for r in reports:
        detail = r.error or (f"empty pages {r.empty_pages}" if r.empty_pages else "")
        print(f"  {r.status:8} {r.source:45} {r.pages_total:3} pages  {detail}")
    counts = {status: sum(r.status == status for r in reports) for status in ("ok", "partial", "failed", "skipped")}
    print(f"\n{len(reports)} files: {counts} -> {len(chunks)} chunks saved to data/processed/chunks.jsonl")

    # A non-zero exit code lets scripts and CI notice failures without reading the output.
    if counts["failed"]:
        sys.exit(1)
