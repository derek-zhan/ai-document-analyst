"""
Render the synthetic PDF documents for the RAG corpus.

    python -m scripts.build_corpus

Reads   data/pdf_sources/*.md   (simple Markdown; a line "=== PAGE ===" starts a new page)
Writes  data/corpus/*.pdf       (real multi-page PDFs, so ingestion must track page numbers)

The other corpus files (.md, .txt, .csv) are written directly in data/corpus/.
Re-run this script whenever you edit a file in data/pdf_sources/.
"""

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "data" / "pdf_sources"
OUTPUT_DIR = ROOT / "data" / "corpus"

PAGE_BREAK = "=== PAGE ==="
BANNER = "SYNTHETIC DEMO DOCUMENT - fictional company and data"
MARGIN_MM = 15


class CorpusPDF(FPDF):
    def __init__(self, title: str):
        super().__init__(format="A4")
        self.doc_title = title
        self.set_margins(MARGIN_MM, MARGIN_MM, MARGIN_MM)
        self.set_auto_page_break(auto=True, margin=MARGIN_MM)
        self.set_title(title)
        self.set_author("Orbis Metrology Labs (fictional)")

    def header(self):
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 5, f"{self.doc_title}  |  {BANNER}", new_x="LMARGIN", new_y="NEXT")
        self.ln(3)
        self.set_text_color(0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C")
        self.set_text_color(0)


def table_font_size(lines: list[str], width_mm: float) -> float:
    """Pick a Courier size small enough that the longest table row fits on one line."""
    longest = max((len(line) for line in lines if line.startswith("|")), default=0)
    if longest == 0:
        return 8
    # Courier glyphs are 0.6 em wide; 1 pt = 0.3528 mm.
    return min(8.0, width_mm / (longest * 0.6 * 0.3528))


def render(source: Path) -> Path:
    lines = source.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    pdf = CorpusPDF(title)
    width = pdf.w - 2 * MARGIN_MM
    mono_size = table_font_size(lines, width)
    pdf.add_page()

    for raw in lines:
        line = raw.replace("**", "").rstrip()
        if line == PAGE_BREAK:
            pdf.add_page()
        elif line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 8, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 7, line[3:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("### "):
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(0, 6, line[4:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("|"):
            if set(line) <= set("|-: "):
                continue  # Markdown table separator row
            pdf.set_font("Courier", "", mono_size)
            pdf.cell(0, mono_size * 0.5, line, new_x="LMARGIN", new_y="NEXT")
        elif not line:
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")

    output = OUTPUT_DIR / f"{source.stem}.pdf"
    pdf.output(str(output))
    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for source in sorted(SOURCE_DIR.glob("*.md")):
        output = render(source)
        print(f"{source.name} -> {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
