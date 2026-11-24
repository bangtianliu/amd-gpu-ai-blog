"""Build export/<name>.docx and export/<name>.pdf from the article's README.md.

Needs pypandoc_binary, weasyprint and python-docx (plus matplotlib for the figures):
    python export/build.py
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import docx
import pypandoc
import weasyprint
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

ARTICLE = Path(__file__).resolve().parent.parent
NAME = "muse-spark-mi355x-tokenspeed"

CSS = """
@page { size: Letter; margin: 0.7in 0.8in; @bottom-center { content: counter(page); font-size: 9pt; color: #777; } }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 10pt; }
header { display: none; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; page-break-after: avoid; }
img { display: block; max-width: 100%; max-height: 3.45in; width: auto; margin: 0 auto; }
figure { margin: 10pt 0; }
blockquote { margin: 0 0 12pt; padding: 6pt 10pt; border-left: 3pt solid #c33; background: #fbeeee; font-size: 9.5pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 8pt 0; }
th, td { border: 0.5pt solid #bbb; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #f0efec; }
tr, img, pre, table { page-break-inside: avoid; }
body { max-width: none; padding: 0; margin: 0; }
pre { font-size: 7.5pt; background: #f6f6f4; padding: 6pt; white-space: pre-wrap; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.9em; white-space: nowrap; }
pre code { white-space: pre-wrap; }
a { color: #1a5fb4; text-decoration: none; }
"""


def finish_docx(path):
    """Set the page explicitly and give the tables visible borders: pandoc's
    default table style has none, and its section has no page size."""
    document = docx.Document(path)
    for section in document.sections:
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(1)
    for table in document.tables:
        properties = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            for key, value in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "999999")):
                border.set(qn(f"w:{key}"), value)
            borders.append(border)
        properties.append(borders)
    document.save(path)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # PNG copies of the figures: Word does not take SVG reliably.
        subprocess.run([sys.executable, str(ARTICLE / "figures" / "render.py"), "--preview-dir", str(tmp)], check=True)
        text = (ARTICLE / "README.md").read_text()
        text = re.sub(r"\(figures/([\w-]+)\.svg\)", lambda m: f"({tmp / (m.group(1) + '.png')})", text)
        # A collapsible block has no meaning on paper: keep its content.
        text = re.sub(r"\s*<details>\s*<summary>.*?</summary>", "", text, flags=re.S).replace("</details>", "")
        # Repository-relative links point at files the reader does not have.
        text = re.sub(r"\[`?([\w./-]+)`?\]\((?:data|PUBLISH-PLAN)[\w./-]*\)", r"`\1`", text)
        source = tmp / "article.md"
        source.write_text(text)
        out = ARTICLE / "export"
        pypandoc.convert_file(str(source), "docx", format="gfm", outputfile=str(out / f"{NAME}.docx"))
        finish_docx(out / f"{NAME}.docx")
        html = pypandoc.convert_file(str(source), "html5", format="gfm", extra_args=["--standalone", "--metadata", "title= "])
        html = html.replace("</head>", f"<style>{CSS}</style></head>").replace('<h1 class="title"> </h1>', "")
        weasyprint.HTML(string=html, base_url=str(tmp)).write_pdf(str(out / f"{NAME}.pdf"))
    for path in sorted(out.glob(f"{NAME}.*")):
        print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
