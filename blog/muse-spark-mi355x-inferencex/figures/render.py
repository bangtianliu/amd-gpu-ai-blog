"""Render the article's SVG figures; optionally save PNG review previews and
copies for Word.

Requires matplotlib (and Pillow for the JPEG copies). All computation is on
the CPU. Run from any directory:
    python path/to/figures/render.py --preview-dir previews
    python path/to/figures/render.py --word      # also writes figures/word/
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
# Resolution of the optional PNG copies; --preview-dpi overrides it.
PREVIEW_DPI = [110]
# --word also writes figures/word/<name>.svg, .png and .jpg for inserting
# into Word. The SVG has its text as outlines, so it is sharp at any size and
# does not need this script's font on the reader's machine; the PNG (lossless)
# and JPEG are 300-dpi fallbacks.
WORD = [False]
WORD_DPI = 300
# Figures are drawn this wide, in inches. An article places them about 6.5
# inches wide, so a 10.5-point label prints at about 7 points.
WIDTH = 9.5
DATA = ROOT.parent / "data"

# Text and chrome.
INK = "#0b0b0b"
MUTED = "#52514e"
LINE = "#d8d6cf"
SURFACE = "#fcfcfb"
# Series: TokenSpeed is slot 1 (blue), SGLang slot 2 (orange), everywhere.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
# Fills for schematic boxes.
PALE_BLUE = "#e3eefb"
PALE_ORANGE = "#fdeadf"
PALE_GREEN = "#dff3ea"
GREEN = "#1baf7a"
GRAY = "#f0efec"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": LINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "none",
        "svg.hashsalt": "muse-spark-mi355x-article",
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)


def canvas(title, subtitle, height=58):
    """Axes of 100 x ``height`` units on a WIDTH-inch figure, with a title and
    one or two subtitle lines."""
    fig, ax = plt.subplots(figsize=(WIDTH, height * WIDTH / 100))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 100), ylim=(0, height))
    ax.axis("off")
    label(ax, 3, height - 3.5, title, size=17, weight="bold")
    label(ax, 3, height - 8.5, subtitle, size=10.5, color=MUTED, va="top")
    return fig, ax


def label(ax, x, y, text, size=10.5, color=INK, weight="normal", ha="left", va="center", **kw):
    return ax.text(
        x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va=va,
        linespacing=1.35, **kw
    )  # fmt: skip


def box(ax, x, y, w, h, text="", fill=PALE_BLUE, edge=LINE, size=10.5, weight="normal"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=fill, edgecolor=edge, linewidth=1,
        )  # fmt: skip
    )
    if text:
        label(ax, x + w / 2, y + h / 2, text, size=size, ha="center", weight=weight)


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color,
            linewidth=1.3,
        )  # fmt: skip
    )


def save(fig, name, description, preview_dir):
    path = ROOT / f"{name}.svg"
    fig.savefig(path, format="svg", metadata={"Date": None})
    # Keep searchable SVG text and give the standalone asset an accessible name.
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(path)
    root = tree.getroot()
    root.set("role", "img")
    root.set("aria-labelledby", "figure-title figure-description")
    title = ET.Element(f"{{{ns}}}title", id="figure-title")
    title.text = name.replace("-", " ").capitalize()
    desc = ET.Element(f"{{{ns}}}desc", id="figure-description")
    desc.text = description
    root.insert(0, title)
    root.insert(1, desc)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{name}.png", dpi=PREVIEW_DPI[0])
    if WORD[0]:
        word = ROOT / "word"
        word.mkdir(exist_ok=True)
        with plt.rc_context({"svg.fonttype": "path"}):
            fig.savefig(word / f"{name}.svg", format="svg", metadata={"Date": None})
        fig.savefig(word / f"{name}.png", dpi=WORD_DPI)
        fig.savefig(word / f"{name}.jpg", dpi=WORD_DPI, pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


def _smooth(xs, ys, samples=200):
    """A shape-preserving curve through the points (Fritsch-Carlson monotone
    cubic), so the line never overshoots between two measurements."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [d[0]] + [0.0 if d[i - 1] * d[i] <= 0 else
                  3 * (h[i - 1] + h[i]) / ((2 * h[i] + h[i - 1]) / d[i - 1] + (h[i] + 2 * h[i - 1]) / d[i])
                  for i in range(1, n - 1)] + [d[-1]]  # fmt: skip
    out_x, out_y = [], []
    for i in range(n - 1):
        for j in range(samples + (i == n - 2)):
            t = j / samples
            x = xs[i] + t * h[i]
            y = ((2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i]
                 + (-2 * t**3 + 3 * t**2) * ys[i + 1] + (t**3 - t**2) * h[i] * m[i + 1])  # fmt: skip
            out_x.append(x)
            out_y.append(y)
    return out_x, out_y


def frontier(preview_dir):
    points = json.loads((DATA / "results.json").read_text())["points"]
    fig, ax = plt.subplots(figsize=(WIDTH, 6.6))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.83, bottom=0.17)
    fig.text(0.03, 0.945, "Muse Spark Open (MXFP4) on AMD Instinct MI355X: AgentX", fontsize=17, weight="bold")
    fig.text(0.03, 0.895, "Throughput per GPU against per-user speed, at matched GPU count and concurrency.\n"
             "Up and to the right is better.", fontsize=10.5, color=MUTED, va="top", linespacing=1.35)  # fmt: skip
    # The four-GPU points sit close together against the axis, so the main
    # axes label only the eight-GPU points and an inset magnifies the rest.
    inset = fig.add_axes([0.52, 0.52, 0.44, 0.29])
    series = (("sglang", ORANGE, "SGLang", "s"), ("tokenspeed", BLUE, "TokenSpeed", "o"))
    for key, color, name, marker in series:
        rows = sorted(points, key=lambda p: p[key][0])
        xs = [p[key][0] for p in rows]
        ys = [p[key][1] for p in rows]
        curve = _smooth(xs, ys)
        for axes, size in ((ax, 9), (inset, 8)):
            axes.plot(*curve, color=color, linewidth=2.6, zorder=2)
            axes.plot(xs, ys, linestyle="none", marker=marker, markersize=size, color=color,
                      markeredgecolor=SURFACE, markeredgewidth=1.8, label=name, zorder=3)  # fmt: skip
        ours = key == "tokenspeed"
        for p in rows:
            x, y = p[key]
            text = f"concurrency {p['concurrency']}\n{x:.0f} / {y / 1000:.1f}k"
            axes = ax if p["layout"] == "TP8" else inset
            # In the inset the upper two TokenSpeed labels would stack on each other.
            offset = (10, 14) if ours else (-10, -16)
            if ours and axes is inset:
                offset = {40: (2, 22), 36: (12, 2)}.get(p["concurrency"], (12, 10))
            axes.annotate(text, (x, y), xytext=offset, textcoords="offset points",
                          fontsize=10.5 if axes is ax else 9.5, color=INK if ours else MUTED,
                          ha="left" if ours else "right", va="center", linespacing=1.25)  # fmt: skip
    # Room on both sides for the labels; only real interactivity values get ticks.
    inset.set_xlim(10, 200)
    inset.set_xticks([50, 100, 150])
    inset.set_ylim(38500, 53500)
    inset.set_yticks([40000, 44000, 48000, 52000])
    inset.set_title("4 GPUs (magnified)", fontsize=10.5, loc="left", color=INK, pad=5)
    inset.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    inset.tick_params(labelsize=9, length=0)
    inset.grid(color=LINE, linewidth=0.6)
    inset.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        inset.spines[side].set_color(LINE)
    label(ax, 150, 46500, "4 GPUs", size=11, color=MUTED)
    label(ax, 345, 19500, "8 GPUs", size=11, color=MUTED)
    ax.set_xlabel("Interactivity (output tokens/s per user)", fontsize=11)
    ax.set_ylabel("Total token throughput per GPU (tokens/s)", fontsize=11)
    ax.set_xlim(0, 760)
    ax.set_ylim(0, 54000)
    ax.tick_params(labelsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.grid(color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=11.5, borderaxespad=1.2)
    fig.text(0.03, 0.075, "Source: SemiAnalysis InferenceX, AgentX: SemiAnalysis's own testing, not AMD internal measurements.\n"
             "Labels: interactivity / throughput. Interactivity is 1000 / p90 full-response inter-token latency in ms.\n"
             "PROVISIONAL: TokenSpeed values are stand-ins.", fontsize=9, color=MUTED, va="top", linespacing=1.35)  # fmt: skip
    save(fig, "frontier", "Throughput per GPU against interactivity for TokenSpeed and "
         "SGLang on MI355X, one curve per engine through six matched points.", preview_dir)  # fmt: skip


def serving_layouts(preview_dir):
    fig, ax = canvas(
        "Two ways to place Muse Spark on MI355X",
        "Eight GPUs hold a slice of every expert; four GPUs hold whole experts.",
        height=62,
    )
    # Latency path.
    label(ax, 3, 46, "Latency path: 8 GPUs", size=12.5, weight="bold")
    for g in range(8):
        x = 3 + g * 5.55
        box(ax, x, 28, 4.9, 15, fill=PALE_BLUE)
        label(ax, x + 2.45, 41, f"{g}", size=10.5, ha="center", color=MUTED)
        for e in range(4):
            box(ax, x + 0.5, 29.2 + e * 2.5, 3.9, 1.8, fill=BLUE, edge=BLUE)
    label(ax, 3, 25, "All 256 experts on every GPU, one eighth of\n"
          "each. Nothing is dispatched between GPUs for\nthe experts; partial outputs are summed.",
          color=MUTED, va="top")  # fmt: skip
    label(ax, 3, 11.5, "Decode: one launch per layer (1-2 requests)\n"
          "Running-request cap: 1-2 (8 at concurrency 28)\nPrefill: 8K chunks", va="top")  # fmt: skip
    # Throughput path.
    label(ax, 53, 46, "Throughput path: 4 GPUs", size=12.5, weight="bold")
    for g in range(4):
        x = 53 + g * 11.1
        box(ax, x, 28, 9.8, 15, fill=GRAY)
        label(ax, x + 4.9, 41, f"{g}", size=10.5, ha="center", color=MUTED)
        box(ax, x + 1, 29.2, 7.8, 9.3, fill=BLUE, edge=BLUE)
        label(ax, x + 4.9, 33.8, f"experts\n{g * 64}-{g * 64 + 63}", size=10.5, ha="center", color="white")
    label(ax, 53, 25, "64 whole experts per GPU. Each GPU runs the\n"
          "routes of its own experts, and the GPUs\ncombine their contributions.",
          color=MUTED, va="top")  # fmt: skip
    label(ax, 53, 11.5, "Decode: regular kernels, FP8 QKV at 33-128 rows\n"
          "Running-request cap: 13-80\nPrefill: 24K chunks, host KV store", va="top")  # fmt: skip
    ax.plot([50, 50], [2, 48], color=LINE, linewidth=1)
    save(fig, "serving-layouts", "Schematic of the eight-GPU latency layout with every "
         "expert sharded across GPUs and the four-GPU throughput layout with 64 whole "
         "experts per GPU.", preview_dir)  # fmt: skip


def fused_boundary(preview_dir):
    fig, ax = canvas(
        "Fusing communication into the kernels around it",
        "The pre-expert boundary of one layer on eight GPUs at 8-16 decode rows (schematic).\n"
        "Measured at 8 rows: 22.5 to 13.1 microseconds per layer.",
        height=64,
    )
    label(ax, 3, 47, "Before: four launches, two independent chains", size=12.5, weight="bold")
    box(ax, 3, 38, 19, 6, "router GEMM", fill=PALE_BLUE)
    arrow(ax, 22.4, 41, 26.6, 41)
    box(ax, 27, 38, 19, 6, "top-k", fill=PALE_BLUE)
    box(ax, 3, 30, 19, 6, "pre-expert GEMM", fill=PALE_BLUE)
    arrow(ax, 22.4, 33, 26.6, 33)
    box(ax, 27, 30, 50, 6, "all-gather + RMSNorm + MXFP4 quantize", fill=PALE_ORANGE)
    label(ax, 3, 24.5, "After: two launches", size=12.5, weight="bold")
    box(ax, 3, 5, 22, 17, fill=PALE_BLUE)
    label(ax, 14, 20, "launch 1", ha="center", color=MUTED)
    box(ax, 4.2, 12.3, 19.6, 5.4, "router GEMM", fill="white")
    box(ax, 4.2, 6, 19.6, 5.4, "pre-expert GEMM", fill="white")
    box(ax, 29, 5, 68, 17, fill=PALE_GREEN)
    label(ax, 63, 20, "launch 2: one program per row for each chain", ha="center", color=MUTED)
    arrow(ax, 24.2, 15, 30, 15)
    box(ax, 30.4, 12.3, 15, 5.4, "top-k", fill="white")
    arrow(ax, 24.2, 8.7, 30, 8.7)
    stages = ("push to\npeers", "poll\nmailbox", "RMSNorm", "MXFP4\nquantize")
    for i, name in enumerate(stages):
        box(ax, 30.4 + i * 16.5, 6, 15, 5.4, name, fill=PALE_ORANGE if i < 2 else "white")
        if i:
            arrow(ax, 30.4 + i * 16.5 - 1.5, 8.7, 30.4 + i * 16.5 - 0.2, 8.7)
    label(ax, 97, 2, "orange: communication between GPUs", color=MUTED, ha="right")
    save(fig, "fused-boundary", "Four launches in two independent chains, routing and "
         "the pre-expert activations, become two launches that each hold a stage of "
         "both chains.", preview_dir)  # fmt: skip


def monokernel(preview_dir):
    fig, ax = canvas(
        "One decoder layer's decode step: about twenty launches, or one",
        "Illustrative. A decode monokernel keeps every stage of an eligible layer in one\n"
        "persistent launch; stages hand off through mailboxes.",
        height=70,
    )
    label(ax, 3, 52.5, "Regular path: an illustrative launch sequence", size=12.5, weight="bold")
    names = ("norm", "QKV", "RoPE\n+ KV", "attention", "gate", "output", "reduce", "norm", "router",
             "pre-\nexpert", "gather", "quantize", "top-k", "experts", "sum", "reduce", "post-\nexpert", "norm")  # fmt: skip
    w = 9.6
    for i, name in enumerate(names):
        x = 3 + (i % 9) * (w + 0.85)
        y = 43 - (i // 9) * 8
        box(ax, x, y, w, 6.2, name, fill=PALE_ORANGE if name in ("reduce", "gather") else PALE_BLUE, size=10)
    label(ax, 3, 31, "Values cross every boundary through memory, and the next launch waits for the last.",
          color=MUTED)  # fmt: skip
    label(ax, 3, 24.5, "Monokernel: one persistent launch", size=12.5, weight="bold")
    box(ax, 3, 5, 94, 16.5, fill=PALE_GREEN)
    stages = ("norm", "QKV +\ngate", "attention", "output", "reduce", "router", "experts", "reduce", "boundary")
    sw = 9.0
    for i, name in enumerate(stages):
        x = 4.3 + i * (sw + 1.3)
        box(ax, x, 6.5, sw, 6.2, name, fill=PALE_ORANGE if name == "reduce" else "white", size=10)
        if i:
            arrow(ax, x - 1.3, 9.6, x - 0.1, 9.6, color=GREEN)
    label(ax, 50, 17, "Stages run as tasks on fixed groups of threads; each polls a mailbox\n"
          "tagged with the step and layer for its inputs.", ha="center", color=MUTED)  # fmt: skip
    label(ax, 97, 2, "orange: communication between GPUs", color=MUTED, ha="right")
    save(fig, "monokernel", "The regular decode path runs a layer as about twenty "
         "kernel launches; the monokernel runs the same stages in one launch.", preview_dir)  # fmt: skip


def interval_rule(preview_dir):
    fig, ax = canvas(
        "When should the scheduler stop decoding and prefill?",
        "Schematic. Interval 256, at most one prefill round in a row, threshold 5.\n"
        "Three requests are decoding when prompts A, B and C arrive.",
        height=58,
    )

    def lane(y, title, segments):
        label(ax, 3, y + 8, title, size=12.5, weight="bold")
        x = 3
        for kind, text, width in segments:
            fill = {"P": PALE_ORANGE, "D": PALE_BLUE}[kind]
            box(ax, x, y, width, 5.4, text, fill=fill, size=10)
            x += width + 0.7

    lane(29, "Without the threshold: 256 decode rounds between prefills",
         (("P", "prefill A", 11), ("D", "256 decode rounds", 26), ("P", "prefill B", 11),
          ("D", "256 decode rounds", 26), ("P", "prefill C", 11), ("D", "...", 5.5)))  # fmt: skip
    lane(14, "With the threshold: below 5 decoding requests, prompts prefill at once",
         (("P", "prefill A", 11), ("D", "1 decode\nround", 10.5), ("P", "prefill B", 11),
          ("D", "256 decode rounds\n(5 requests now decode)", 30), ("P", "prefill C", 11), ("D", "...", 5.5)))  # fmt: skip
    label(ax, 3, 6.5, "Our one-hour comparison at concurrency 28 on 8 GPUs (cap and threshold together):\n"
          "206.2 to 228.8 tokens/s per user; longest decode stall 25.2 s to 1.9 s.", color=MUTED)  # fmt: skip
    save(fig, "interval-rule", "Timelines of prefill and decode rounds with and "
         "without the decode-count threshold on the prefill interval.", preview_dir)  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, help="also write PNG previews here")
    parser.add_argument("--preview-dpi", type=int, default=110, help="resolution of the PNG previews")
    parser.add_argument("--word", action="store_true",
                        help="also write outlined SVG, PNG and JPEG copies to figures/word/")  # fmt: skip
    args = parser.parse_args()
    PREVIEW_DPI[0] = args.preview_dpi
    WORD[0] = args.word
    for figure in (frontier, serving_layouts, fused_boundary, monokernel, interval_rule):
        figure(args.preview_dir)


if __name__ == "__main__":
    main()
