"""Build the three one-page reflection PDFs from the Markdown files beside this script.

Run from the repository root: python reflections/build_reflections.py
Requires reportlab. Edit the Markdown source, then rebuild and check the PDF.
Each PDF is also copied to submission/individual/ so the upload folder always matches.
"""
from io import BytesIO
from pathlib import Path
import re
import shutil
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate


class OnePageCanvas(Canvas):
    """Reject an overlong reflection before replacing its existing PDF."""

    def showPage(self):
        if self.getPageNumber() > 1:
            raise ValueError("Reflection exceeds one page. Shorten the Markdown text and rebuild.")
        super().showPage()


def build(source: Path) -> Path:
    styles = {
        "body": ParagraphStyle(
            "Body", fontName="Times-Roman", fontSize=12, leading=14,
            textColor=colors.black, spaceAfter=7,
        ),
        "title": ParagraphStyle(
            "Title", fontName="Times-Bold", fontSize=14, leading=16,
            textColor=colors.black, spaceAfter=6, keepWithNext=True,
        ),
        "heading": ParagraphStyle(
            "Heading", fontName="Times-Bold", fontSize=12, leading=14,
            textColor=colors.black, spaceBefore=6, spaceAfter=3, keepWithNext=True,
        ),
    }
    story = []
    for block in re.split(r"\n\s*\n", source.read_text(encoding="utf-8").strip()):
        if block.startswith("## "):
            kind, text = "heading", block[3:]
        elif block.startswith("# "):
            kind, text = "title", block[2:]
        else:
            kind, text = "body", block
        story.append(Paragraph(escape(" ".join(text.split())), styles[kind]))

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        title="ENSF 519 Individual Reflection", author="",
    )
    document.build(story, canvasmaker=OnePageCanvas)
    target = source.with_suffix(".pdf")
    target.write_bytes(output.getvalue())
    return target


if __name__ == "__main__":
    sources = sorted(Path(__file__).resolve().parent.glob("*_Reflection.md"))
    if not sources:
        raise SystemExit("No reflection Markdown files found.")
    upload_dir = Path(__file__).resolve().parent.parent / "submission" / "individual"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for source in sources:
        pdf = build(source)
        shutil.copy2(pdf, upload_dir / pdf.name)  # keep the upload copy in sync with the build
        print(f"Wrote {pdf} and copied it to {upload_dir}")
