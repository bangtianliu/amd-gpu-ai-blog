"""Build export/tlx-fa-backward-mi350.docx from the article's README.md.

Reuses the Word styling of the Muse Spark export, so it needs the same packages
(pypandoc_binary, python-docx, weasyprint, font-roboto, matplotlib):
    python export/build.py
"""

import importlib.util
import re
import sys
import tempfile
from pathlib import Path

import docx
import matplotlib.pyplot as plt
import pypandoc
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ARTICLE = Path(__file__).resolve().parent.parent
NAME = "tlx-fa-backward-mi350"
STYLE = ARTICLE.parent / "muse-spark-mi355x-inferencex" / "export" / "build.py"
# Word 2016 and later draw the embedded SVG, so figures stay sharp at any zoom;
# older readers fall back to the 300-dpi PNG. Text is drawn as paths, so neither
# depends on the fonts of the reader's machine.
FIGURE_DPI = 300
SVG_EXT = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"
SVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def embed_svgs(path, svgs):
    """Attach each SVG to its picture as Word's svgBlip extension; the PNG stays the fallback."""
    doc = docx.Document(path)
    blips = doc.element.body.findall(".//" + qn("a:blip"))
    assert len(blips) == len(svgs), (len(blips), len(svgs))
    for i, (blip, svg) in enumerate(zip(blips, svgs), 1):
        part = Part(PackURI(f"/word/media/figure{i}.svg"), "image/svg+xml", svg.read_bytes(), doc.part.package)
        rid = doc.part.relate_to(part, RELATIONSHIP_TYPE.IMAGE)
        ext_list = OxmlElement("a:extLst")
        ext = OxmlElement("a:ext")
        ext.set("uri", SVG_EXT)
        svg_blip = ext.makeelement(f"{{{SVG_NS}}}svgBlip", nsmap={"asvg": SVG_NS})
        svg_blip.set(qn("r:embed"), rid)
        ext.append(svg_blip)
        ext_list.append(ext)
        blip.append(ext_list)
    doc.save(path)


def main():
    finish_docx = load("muse_export", STYLE).finish_docx
    sys.path.insert(0, str(ARTICLE / "figures"))  # render.py imports diagrams.py
    render = load("render", ARTICLE / "figures" / "render.py")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, build in render.FIGURES.items():
            fig = build()
            for suffix in ("png", "svg"):
                fig.savefig(tmp / f"{name}.{suffix}", dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)

        text = (ARTICLE / "README.md").read_text()
        order = re.findall(r"\(figures/([\w-]+)\.svg\)", text)
        text = re.sub(r"\(figures/([\w-]+)\.svg\)", lambda m: f"({tmp / m[1]}.png)", text)
        # Word has no collapsible block; show the configuration as a section.
        text = re.sub(r"\s*<details>\s*<summary>.*?</summary>", "", text, flags=re.S)
        text = text.replace("</details>", "")
        # Repository-relative links point at files a Word reader does not have.
        text = re.sub(r"\[`?([\w./-]+)`?\]\((?:data|bench|figures)/[\w./-]*\)", r"`\1`", text)
        source = tmp / "article.md"
        source.write_text(text)

        target = ARTICLE / "export" / f"{NAME}.docx"
        pypandoc.convert_file(str(source), "docx", format="gfm", outputfile=str(target))
        finish_docx(target)
        embed_svgs(target, [tmp / f"{name}.svg" for name in order])
    print(target)


if __name__ == "__main__":
    main()
