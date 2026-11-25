"""Build export/<name>.docx and export/<name>.pdf from the article's README.md.

Needs pypandoc_binary, weasyprint, python-docx and font-roboto (plus matplotlib
for the figures):
    python export/build.py
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import docx
import font_roboto
import pypandoc
import weasyprint
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ARTICLE = Path(__file__).resolve().parent.parent
NAME = "muse-spark-mi355x-tokenspeed"
FONTS = Path(font_roboto.__file__).parent / "files"
# Figures are exported as 300-dpi PNG: sharp in print, and their text does not
# depend on the fonts of the reader's machine.
FIGURE_DPI = 300
# Fonts the Word file names; they ship with Word.
WORD_FONT = "Calibri"
WORD_MONO = "Consolas"

CSS = f"""
@font-face {{ font-family: Body; src: url("file://{FONTS}/Roboto-Regular.ttf"); }}
@font-face {{ font-family: Body; font-weight: bold; src: url("file://{FONTS}/Roboto-Bold.ttf"); }}
@font-face {{ font-family: Body; font-style: italic; src: url("file://{FONTS}/Roboto-Italic.ttf"); }}
@font-face {{ font-family: Body; font-weight: bold; font-style: italic; src: url("file://{FONTS}/Roboto-BoldItalic.ttf"); }}
@page {{ size: Letter; margin: 0.75in 0.9in; @bottom-center {{ content: counter(page); font: 9pt Body; color: #777; }} }}
body {{ font-family: Body, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; max-width: none; margin: 0; padding: 0; }}
header {{ display: none; }}
h1 {{ font-size: 20pt; line-height: 1.2; margin: 0 0 10pt; }}
h2 {{ font-size: 14pt; margin: 18pt 0 6pt; page-break-after: avoid; }}
h3 {{ font-size: 11.5pt; margin: 14pt 0 4pt; page-break-after: avoid; }}
p {{ margin: 0 0 8pt; orphans: 2; widows: 2; }}
ul {{ margin: 0 0 8pt; padding-left: 18pt; }}
li {{ margin-bottom: 3pt; }}
img {{ display: block; width: 100%; margin: 6pt auto 4pt; }}
p:has(> img) {{ page-break-after: avoid; }}
img.hero {{ width: auto; max-width: 100%; max-height: 3.45in; }}
blockquote {{ margin: 0 0 12pt; padding: 6pt 10pt; border-left: 3pt solid #c33; background: #fbeeee; font-size: 9.5pt; }}
blockquote p {{ margin: 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 8pt 0; }}
th, td {{ border: 0.5pt solid #bbb; padding: 3pt 5pt; vertical-align: top; text-align: left; }}
th {{ background: #f0efec; }}
tr, img, pre, table {{ page-break-inside: avoid; }}
pre {{ font-size: 7.5pt; background: #f6f6f4; padding: 6pt; white-space: pre-wrap; }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 0.88em; white-space: nowrap; }}
pre code {{ white-space: pre-wrap; }}
a {{ color: #1a5fb4; text-decoration: none; }}
hr {{ border: 0; border-top: 0.5pt solid #999; margin: 14pt 0; }}
"""


def _shade(cell, fill):
    shading = OxmlElement("w:shd")
    for key, value in (("val", "clear"), ("color", "auto"), ("fill", fill)):
        shading.set(qn(f"w:{key}"), value)
    cell._tc.get_or_add_tcPr().append(shading)


def _set_font(style, name, size=None, color=None):
    style.font.name = name
    # Word reads the East Asian and complex-script names too.
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), name)
    # A theme font, where the template names one, would override the name.
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{key}"), None)
    if size:
        style.font.size = Pt(size)
    if color is not None:
        style.font.color.rgb = color


def finish_docx(path):
    """Restyle pandoc's Word output: its default styles give blue serif
    headings, borderless tables and no page setup."""
    document = docx.Document(path)
    for section in document.sections:
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(0.9)
    text_width = Inches(6.5)
    black = RGBColor(0x11, 0x11, 0x11)
    styles = document.styles
    sizes = {"Normal": 11, "Body Text": 11, "First Paragraph": 11, "Compact": 11, "Block Text": 10,
             "Title": 22, "Heading 1": 20, "Heading 2": 15, "Heading 3": 12}  # fmt: skip
    for name, size in sizes.items():
        if name in styles:
            _set_font(styles[name], WORD_FONT, size, black)
            styles[name].font.italic = False
            if name.startswith("Heading") or name == "Title":
                styles[name].font.bold = True
    for name in ("Source Code", "Verbatim Char"):
        if name in styles:
            _set_font(styles[name], WORD_MONO, 8)

    for paragraph in document.paragraphs:
        if paragraph.style.name == "Block Text":
            # The draft note: a shaded box with a red bar, as on the web page.
            properties = paragraph._p.get_or_add_pPr()
            edges = OxmlElement("w:pBdr")
            bar = OxmlElement("w:left")
            for key, value in (("val", "single"), ("sz", "24"), ("space", "8"), ("color", "CC3333")):
                bar.set(qn(f"w:{key}"), value)
            edges.append(bar)
            properties.append(edges)
            shading = OxmlElement("w:shd")
            for key, value in (("val", "clear"), ("color", "auto"), ("fill", "FBEEEE")):
                shading.set(qn(f"w:{key}"), value)
            properties.append(shading)
            paragraph.paragraph_format.left_indent = Inches(0.15)
            paragraph.paragraph_format.space_after = Pt(10)
        if paragraph.runs and any(run._r.xpath(".//w:drawing") for run in paragraph.runs):
            # A figure: full text width, centered, kept with its caption.
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            for shape_run in paragraph.runs:
                for inline in shape_run._r.xpath(".//wp:inline"):
                    extent = inline.xpath("./wp:extent")[0]
                    ratio = int(extent.get("cy")) / int(extent.get("cx"))
                    for node in [extent, *inline.xpath(".//a:xfrm/a:ext")]:
                        node.set("cx", str(int(text_width)))
                        node.set("cy", str(int(text_width * ratio)))

    # Column widths in inches, by column count: the benchmark table and the
    # measurement table.
    widths = {4: (0.6, 1.0, 2.45, 2.45), 3: (1.75, 4.05, 0.7)}
    for table in document.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        columns = widths.get(len(table.columns))
        if columns:
            for old in table._tbl.tblPr.xpath("./w:tblW"):
                table._tbl.tblPr.remove(old)
            total = OxmlElement("w:tblW")
            total.set(qn("w:w"), str(int(sum(columns) * 1440)))
            total.set(qn("w:type"), "dxa")
            table._tbl.tblPr.append(total)
            for grid, width in zip(table._tbl.tblGrid.xpath("./w:gridCol"), columns):
                grid.set(qn("w:w"), str(int(width * 1440)))
            for row in table.rows:
                for cell, width in zip(row.cells, columns):
                    cell.width = Inches(width)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            for key, value in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "999999")):
                border.set(qn(f"w:{key}"), value)
            borders.append(border)
        table._tbl.tblPr.append(borders)
        for index, row in enumerate(table.rows):
            # Rows stay whole across pages.
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                if index == 0:
                    _shade(cell, "F0EFEC")
                # Every run of the cell, linked text included.
                for run in cell._tc.xpath(".//w:r"):
                    properties = run.get_or_add_rPr()
                    for tag in ("w:sz", "w:szCs"):
                        size = OxmlElement(tag)
                        size.set(qn("w:val"), "18")
                        properties.append(size)
                    if index == 0:
                        properties.append(OxmlElement("w:b"))
    document.save(path)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        text = (ARTICLE / "README.md").read_text()
        svg_figure = r"\(figures/([\w-]+)\.svg\)"
        figures = list(dict.fromkeys(re.findall(svg_figure, text)))
        if figures:
            command = [
                sys.executable,
                str(ARTICLE / "figures" / "render.py"),
                "--preview-dir",
                str(tmp),
                "--preview-dpi",
                str(FIGURE_DPI),
            ]
            for figure in figures:
                command.extend(("--figure", figure))
            subprocess.run(command, check=True)
            text = re.sub(svg_figure, lambda match: f"({tmp / (match[1] + '.png')})", text)
        text = re.sub(
            r"\((figures/[\w/-]+\.png)\)",
            lambda match: f"({ARTICLE / match[1]})",
            text,
        )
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
        # Pandoc's own page styles would fight the ones below.
        html = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
        html = html.replace("</head>", f"<style>{CSS}</style></head>")
        # Figure 1 is sized to stay on the first page with its caption.
        html = html.replace("<img ", '<img class="hero" ', 1)
        weasyprint.HTML(string=html, base_url=str(tmp)).write_pdf(str(out / f"{NAME}.pdf"))
    for path in sorted(out.glob(f"{NAME}.*")):
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
