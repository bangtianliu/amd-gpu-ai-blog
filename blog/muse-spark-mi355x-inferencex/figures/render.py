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
# into Word: the SVG is sharp at any size, and the PNG (lossless) and JPEG are
# 300-dpi fallbacks.
WORD = [False]
WORD_DPI = 300
# Figures are drawn this wide, in inches. An article places them about 6.5
# inches wide, so a 10.5-point label prints at about 7 points.
WIDTH = 9.5
DATA = ROOT.parent / "data"

# Text and chrome.
INK = "#1f2328"
MUTED = "#57606a"
LINE = "#d0d7de"
SURFACE = "#ffffff"
# Series: TokenSpeed is blue and SGLang orange, everywhere.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
# Diagram strokes: compute stages, communication between GPUs, and things
# outside the subject of the figure.
STAGE = "#0b62e0"
COMM = "#d9541e"
OUTSIDE = "#4b5563"
# The shaded region that groups what one launch holds.
REGION = "#eef2f6"
PLOT = "#f3f4f6"

# Roboto when the font package is installed (the export environment has it);
# text is always drawn as outlines, so the SVGs look the same on every
# machine and in Word.
try:
    import font_roboto
    from matplotlib import font_manager

    for _font in (Path(font_roboto.__file__).parent / "files").glob("Roboto-*.ttf"):
        font_manager.fontManager.addfont(str(_font))
    FAMILY = "Roboto"
except ImportError:
    FAMILY = "DejaVu Sans"

plt.rcParams.update(
    {
        "font.family": FAMILY,
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": LINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "path",
        "svg.hashsalt": "muse-spark-mi355x-article",
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)


def canvas(title, subtitle, height=58):
    """Axes of 100 x ``height`` units on a WIDTH-inch figure, with a title,
    one or two subtitle lines and a rule under them."""
    fig, ax = plt.subplots(figsize=(WIDTH, height * WIDTH / 100))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set(xlim=(0, 100), ylim=(0, height))
    ax.axis("off")
    label(ax, 3, height - 4, title, size=18, weight="bold")
    label(ax, 3, height - 8.3, subtitle, size=11, color=MUTED, va="top")
    lines = subtitle.count("\n") + 1
    ax.plot([3, 97], [height - 10.3 - 2.6 * lines] * 2, color=LINE, linewidth=1.2)
    return fig, ax


def label(ax, x, y, text, size=11, color=INK, weight="normal", ha="left", va="center", **kw):
    return ax.text(
        x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va=va,
        linespacing=1.35, **kw
    )  # fmt: skip


def region(ax, x, y, w, h, text=""):
    """The shaded area that groups the stages of one launch."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", facecolor=REGION,
            edgecolor="none",
        )  # fmt: skip
    )
    if text:
        label(ax, x + 1.6, y + h - 2.6, text, size=11.5, color=STAGE, weight="bold")


def box(ax, x, y, w, h, text="", kind="stage", size=11):
    """A stage: white with a blue outline; ``comm`` marks communication
    between GPUs, ``outside`` what the figure is not about, ``solid`` a filled
    block."""
    edge = {"stage": STAGE, "comm": COMM, "outside": OUTSIDE, "solid": BLUE}[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.7",
            facecolor=BLUE if kind == "solid" else "white", edgecolor=edge, linewidth=2,
        )  # fmt: skip
    )
    if text:
        label(ax, x + w / 2, y + h / 2, text, size=size, ha="center",
              color="white" if kind == "solid" else INK)  # fmt: skip


def arrow(ax, x1, y1, x2, y2, color=STAGE):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color,
            linewidth=1.8, shrinkA=0, shrinkB=0,
        )  # fmt: skip
    )


def legend_comm(ax, x, y):
    """The key for the orange outline."""
    box(ax, x, y - 1.1, 3.2, 2.2, kind="comm")
    label(ax, x + 4.3, y, "communication between GPUs", size=10.5, color=MUTED)


def save(fig, name, description, preview_dir):
    path = ROOT / f"{name}.svg"
    background = fig.get_facecolor()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=background)
    # Give the standalone asset an accessible name and description.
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
    ET.indent(tree, space=" ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{name}.png", dpi=PREVIEW_DPI[0], facecolor=background)
    if WORD[0]:
        word = ROOT / "word"
        word.mkdir(exist_ok=True)
        fig.savefig(word / f"{name}.svg", format="svg", metadata={"Date": None}, facecolor=background)
        fig.savefig(word / f"{name}.png", dpi=WORD_DPI, facecolor=background)
        fig.savefig(word / f"{name}.jpg", dpi=WORD_DPI, facecolor=background,
                    pil_kwargs={"quality": 95, "subsampling": 0})  # fmt: skip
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
    fig.text(0.03, 0.945, "Muse Spark Open (MXFP4) on AMD Instinct MI355X: AgentX", fontsize=18, weight="bold")
    fig.text(0.03, 0.9, "Total token throughput per GPU vs. P90 interactivity, at matched GPU count and concurrency.\n"
             "Up and to the right is better.", fontsize=11, color=MUTED, va="top", linespacing=1.35)  # fmt: skip
    ax.set_facecolor(PLOT)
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
    inset.set_facecolor("white")
    inset.grid(color="#e5e7eb", linewidth=0.8)
    inset.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        inset.spines[side].set_color(LINE)
    label(ax, 150, 46500, "4 GPUs", size=11, color=MUTED)
    label(ax, 250, 28500, "8 GPUs", size=11, color=MUTED)
    ax.set_xlabel("Interactivity (output tokens/s per user)", fontsize=11)
    ax.set_ylabel("Total token throughput per GPU (tokens/s)", fontsize=11)
    ax.set_xlim(0, 760)
    ax.set_ylim(0, 54000)
    ax.tick_params(labelsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.grid(color="#dfe3e8", linewidth=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    # Each curve is named by a badge on it, as on the InferenceX dashboard.
    for text, color, xy in (("MI355X (TokenSpeed)", BLUE, (400, 15300)), ("MI355X (SGLang)", ORANGE, (118, 6500))):
        ax.text(*xy, text, fontsize=11, weight="bold", color="white", va="center",
                bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.25", facecolor=color, edgecolor="none"))  # fmt: skip
    fig.text(0.03, 0.075, "Source: SemiAnalysis InferenceX, AgentX: SemiAnalysis's own testing, not AMD internal measurements.\n"
             "Labels: interactivity / throughput. Interactivity is the P90 interactivity InferenceX displays.\n"
             "TokenSpeed: published November 25, 2026 (InferenceX#5211); SGLang: published snapshot of November 11, 2026.", fontsize=9, color=MUTED, va="top", linespacing=1.35)  # fmt: skip
    save(fig, "frontier", "Throughput per GPU against interactivity for TokenSpeed and "
         "SGLang on MI355X, one curve per engine through six matched points.", preview_dir)  # fmt: skip


def frontier_hardware(preview_dir):
    results = json.loads((DATA / "results.json").read_text())
    nvidia = json.loads((DATA / "nvidia-agentx.json").read_text())
    background = "#eceff1"
    fig, ax = plt.subplots(figsize=(WIDTH, 6.35), facecolor=background)
    fig.subplots_adjust(left=0.09, right=0.977, top=0.875, bottom=0.205)
    fig.text(0.035, 0.952, "Muse Spark Open FP4 Agentic Total Throughput per GPU",
             fontsize=16, weight="bold")  # fmt: skip
    fig.text(0.035, 0.912, "vs. P90 Interactivity", fontsize=13)

    styles = {
        "b200": ("#096548", "B200 (SGLang)", 3, (-8, -14), "right"),
        "b300": ("#457e2b", "B300 (SGLang)", 7, (3, 23), "left"),
        "gb200": ("#007c3c", "GB200 (SGLang)", 6, (-9, -16), "right"),
        "gb300": ("#6e881e", "GB300 (multiple recipes)", 5, (5, 12), "left"),
    }

    def draw_series(interactivity, throughput, color):
        ax.plot(*_smooth(interactivity, throughput), color=color, linewidth=2, zorder=2)
        ax.plot(interactivity, throughput, color=color, marker="o", linestyle="none",
                markersize=4.5, zorder=3)  # fmt: skip

    def badge(text, point, color, offset, alignment):
        ax.annotate(
            text, point, xytext=offset, textcoords="offset points", ha=alignment,
            va="center", color="white", fontsize=10, weight="bold", zorder=5,
            bbox={"boxstyle": "round,pad=0.32,rounding_size=0.25",
                  "facecolor": color, "edgecolor": "none"},
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1, "shrinkA": 2},
        )  # fmt: skip

    for series in nvidia["lines"]:
        rows = series["points"]
        color, title, anchor, offset, alignment = styles[series["hardware"]]
        interactivity = [p["interactivity"] for p in rows]
        throughput = [p["throughput_per_gpu"] for p in rows]
        draw_series(interactivity, throughput, color)
        badge(title, (interactivity[anchor], throughput[anchor]), color, offset, alignment)

    amd_color = "#bd3833"
    # The MI355X curve is built like the NVIDIA ones: the points of the whole
    # sweep that no other point beats on both axes.
    sweep = [(p["interactivity"], p["throughput_per_gpu"]) for p in results["tokenspeed_sweep"]["points"]]
    points = sorted(a for a in sweep if not any(b[0] >= a[0] and b[1] >= a[1] and b != a for b in sweep))
    x, y = zip(*points)
    draw_series(x, y, amd_color)
    badge("MI355X (TokenSpeed)", points[-2], amd_color, (13, 22), "left")
    c1, = results["additional_tokenspeed_points"]
    x1, y1 = c1["tokenspeed"]
    # C6 is higher on both axes, so C1 is shown as a separate measurement.
    ax.scatter([x1], [y1], marker="D", s=32, facecolor=background, edgecolor=amd_color,
               linewidth=1.5, zorder=4)  # fmt: skip
    ax.annotate(
        f"C1 · {x1:.0f} tok/s/user",
        (x1, y1),
        xytext=(12, 26),
        textcoords="offset points",
        ha="left",
        color=amd_color,
        fontsize=9.5,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": amd_color},
    )
    ax.set(xlim=(0, 800), ylim=(0, 80000), facecolor=background)
    ax.set_xlabel("P90 Interactivity (output tok/s/user)", labelpad=12, color=INK)
    ax.set_ylabel("Total Throughput per GPU (tok/s)", labelpad=10, color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda value, _: f"{value / 1000:g}k" if value else "0"
    ))
    ax.tick_params(colors=INK, labelsize=9.5, length=4)
    ax.grid(color="#d5dce4", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)

    fig.text(
        0.03, 0.107,
        "MI355X: TokenSpeed, published November 25, 2026 (InferenceX#5211). Curves guide the eye between measured points.\n"
        "Draft for legal review before external use.",
        fontsize=9,
        color=MUTED,
        va="top",
        linespacing=1.5,
    )
    fig.text(0.971, 0.093, f"NVIDIA snapshot: {nvidia['as_of']}  ·  SemiAnalysis InferenceX™",
             fontsize=9, color=MUTED, ha="right")  # fmt: skip
    fig.text(0.5, 0.032, "inferencex.semianalysis.com/infx/inference",
             fontsize=12, color=INK, weight="bold", ha="center")  # fmt: skip
    save(fig, "frontier-hardware", "Measured AgentX interactivity and total throughput per GPU for "
         "TokenSpeed on MI355X and published B200, B300, GB200 and GB300 results. "
         "The separate MI355X diamond marks concurrency 1.", preview_dir)  # fmt: skip


def serving_layouts(preview_dir):
    fig, ax = canvas(
        "Two ways to place Muse Spark on MI355X",
        "The two tested placements of tensor parallelism (TP) and expert parallelism (EP).",
        height=66,
    )
    # Latency path.
    label(ax, 3, 47.5, "Latency: 8 GPUs\nAttention TP8, MoE TP8 / EP1", size=12.5, weight="bold")
    for g in range(8):
        x = 3 + g * 5.55
        region(ax, x, 28, 4.9, 16.5)
        label(ax, x + 2.45, 42.3, f"GPU {g}", size=9.5, ha="center", color=MUTED)
        for e in range(4):
            box(ax, x + 0.6, 29 + e * 2.9, 3.7, 2.1, kind="solid")
    label(ax, 3, 25, "All 256 experts on every GPU, one eighth of\n"
          "each. No MoE token dispatch between GPUs;\nthe partial outputs are reduced (summed).",
          color=MUTED, va="top")  # fmt: skip
    label(ax, 3, 11.5, "Decode: one launch per layer (1-2 requests)\n"
          "Running-request cap: 1-2 (8 at concurrency 28)\nPrefill: 8K chunks", va="top")  # fmt: skip
    # Throughput path.
    label(ax, 53, 47.5, "Throughput: 4 GPUs\nAttention TP4, MoE TP1 / EP4", size=12.5, weight="bold")
    for g in range(4):
        x = 53 + g * 11.1
        region(ax, x, 28, 9.8, 16.5)
        label(ax, x + 4.9, 42.3, f"GPU {g}", size=9.5, ha="center", color=MUTED)
        box(ax, x + 1, 29, 7.8, 10.8, f"experts\n{g * 64}-{g * 64 + 63}", kind="solid", size=10.5)
    label(ax, 53, 25, "64 whole experts per GPU. Each GPU runs the\n"
          "routes of its own experts, and the GPUs\ncombine their contributions.",
          color=MUTED, va="top")  # fmt: skip
    label(ax, 53, 11.5, "Decode: regular kernels, FP8 QKV at 33-128 rows\n"
          "Running-request cap: 13-80\nPrefill: 24K chunks, host KV store", va="top")  # fmt: skip
    ax.plot([50, 50], [2, 49.5], color=LINE, linewidth=1.2)
    save(fig, "serving-layouts", "Schematic of the eight-GPU latency layout with every "
         "expert sharded across GPUs and the four-GPU throughput layout with 64 whole "
         "experts per GPU.", preview_dir)  # fmt: skip


def fused_boundary(preview_dir):
    fig, ax = canvas(
        "Fusing communication into the kernels around it",
        "The pre-expert boundary of one layer on eight GPUs at 8-16 decode rows (schematic).\n"
        "Measured at 8 rows: 22.5 to 13.1 microseconds per layer.",
        height=70,
    )
    label(ax, 3, 49.5, "Before: four launches, two independent chains", size=13, weight="bold")
    box(ax, 3, 40, 19, 6, "router GEMM")
    arrow(ax, 22.6, 43, 26.4, 43)
    box(ax, 27, 40, 19, 6, "top-k")
    box(ax, 3, 31.5, 19, 6, "pre-expert GEMM")
    arrow(ax, 22.6, 34.5, 26.4, 34.5)
    box(ax, 27, 31.5, 50, 6, "all-gather + RMSNorm + MXFP4 quantize", kind="comm")
    label(ax, 3, 26, "After: two launches", size=13, weight="bold")
    region(ax, 3, 5.5, 23, 18, "launch 1")
    box(ax, 4.6, 13.6, 19.8, 5.4, "router GEMM")
    box(ax, 4.6, 7, 19.8, 5.4, "pre-expert GEMM")
    region(ax, 29.5, 5.5, 67.5, 18, "launch 2: one program per row for each chain")
    arrow(ax, 24.8, 16.3, 30.8, 16.3)
    box(ax, 31.2, 13.6, 14.6, 5.4, "top-k")
    arrow(ax, 24.8, 9.7, 30.8, 9.7)
    stages = (("push to\npeers", "comm"), ("poll\nmailbox", "comm"), ("RMSNorm", "stage"),
              ("MXFP4\nquantize", "stage"))  # fmt: skip
    for i, (name, kind) in enumerate(stages):
        x = 31.2 + i * 16.4
        box(ax, x, 7, 14.6, 5.4, name, kind=kind)
        if i:
            arrow(ax, x - 1.5, 9.7, x - 0.3, 9.7)
    legend_comm(ax, 63, 2.6)
    save(fig, "fused-boundary", "Four launches in two independent chains, routing and "
         "the pre-expert activations, become two launches that each hold a stage of "
         "both chains.", preview_dir)  # fmt: skip


def monokernel(preview_dir):
    fig, ax = canvas(
        "One decoder layer's decode step: about twenty launches, or one",
        "Illustrative. A decode monokernel keeps every stage of an eligible layer in one\n"
        "persistent launch; stages hand off through mailboxes.",
        height=76,
    )
    label(ax, 3, 55.5, "Regular path: an illustrative launch sequence", size=13, weight="bold")
    names = ("norm", "QKV", "RoPE\n+ KV", "attention", "gate", "output", "reduce", "norm", "router",
             "pre-\nexpert", "gather", "quantize", "top-k", "experts", "sum", "reduce", "post-\nexpert", "norm")  # fmt: skip
    w = 9.5
    for i, name in enumerate(names):
        x = 3 + (i % 9) * (w + 0.94)
        y = 46 - (i // 9) * 8.2
        box(ax, x, y, w, 6.2, name, kind="comm" if name in ("reduce", "gather") else "stage", size=10.5)
    label(ax, 3, 34, "Values cross every boundary through memory, and the next launch waits for the last.",
          color=MUTED)  # fmt: skip
    label(ax, 3, 28, "Monokernel", size=13, weight="bold")
    region(ax, 3, 6, 94, 19.5, "One persistent launch per layer")
    stages = ("norm", "QKV +\ngate", "attention", "output", "reduce", "router", "experts", "reduce", "boundary")
    sw = 8.9
    for i, name in enumerate(stages):
        x = 4.6 + i * (sw + 1.36)
        box(ax, x, 12.6, sw, 6.2, name, kind="comm" if name == "reduce" else "stage", size=10.5)
        if i:
            arrow(ax, x - 1.36, 15.7, x - 0.2, 15.7)
    label(ax, 50, 9.2, "Stages run as tasks on fixed groups of threads; each polls a mailbox "
          "tagged with the step and layer.", ha="center", color=STAGE, size=10.5)  # fmt: skip
    legend_comm(ax, 63, 2.8)
    save(fig, "monokernel", "The regular decode path runs a layer as about twenty "
         "kernel launches; the monokernel runs the same stages in one launch.", preview_dir)  # fmt: skip


def interval_rule(preview_dir):
    fig, ax = canvas(
        "When should the scheduler stop decoding and prefill?",
        "Schematic. Interval 256, at most one prefill round in a row, threshold 5.\n"
        "Three requests are decoding when prompts A, B and C arrive.",
        height=62,
    )

    def lane(y, title, segments):
        label(ax, 3, y + 8.3, title, size=13, weight="bold")
        x = 3
        for kind, text, width in segments:
            box(ax, x, y, width, 5.6, text, kind={"P": "comm", "D": "stage"}[kind], size=10.5)
            x += width + 0.9

    lane(31, "Without the threshold: 256 decode rounds between prefills",
         (("P", "prefill A", 11), ("D", "256 decode rounds", 25.5), ("P", "prefill B", 11),
          ("D", "256 decode rounds", 25.5), ("P", "prefill C", 11), ("D", "...", 5)))  # fmt: skip
    lane(15.5, "With the threshold: below 5 decoding requests, prompts prefill at once",
         (("P", "prefill A", 11), ("D", "1 decode\nround", 10.5), ("P", "prefill B", 11),
          ("D", "256 decode rounds\n(5 requests now decode)", 30), ("P", "prefill C", 11), ("D", "...", 5)))  # fmt: skip
    box(ax, 3, 9.2, 3.2, 2.2, kind="comm")
    label(ax, 7.3, 10.3, "prefill round", size=10.5, color=MUTED)
    box(ax, 22, 9.2, 3.2, 2.2, kind="stage")
    label(ax, 26.3, 10.3, "decode rounds", size=10.5, color=MUTED)
    label(ax, 3, 4.6, "Our one-hour comparison at concurrency 28 on 8 GPUs (cap and threshold together):\n"
          "206.2 to 228.8 tokens/s per user; longest decode stall 25.2 s to 1.9 s.", color=MUTED, size=10.5)  # fmt: skip
    save(fig, "interval-rule", "Timelines of prefill and decode rounds with and "
         "without the decode-count threshold on the prefill interval.", preview_dir)  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    figures = {
        "frontier": frontier,
        "frontier-hardware": frontier_hardware,
        "serving-layouts": serving_layouts,
        "fused-boundary": fused_boundary,
        "monokernel": monokernel,
        "interval-rule": interval_rule,
    }
    parser.add_argument("--figure", action="append", choices=figures, help="render only the named figure")
    parser.add_argument("--preview-dir", type=Path, help="also write PNG previews here")
    parser.add_argument("--preview-dpi", type=int, default=110, help="resolution of the PNG previews")
    parser.add_argument("--word", action="store_true",
                        help="also write outlined SVG, PNG and JPEG copies to figures/word/")  # fmt: skip
    args = parser.parse_args()
    PREVIEW_DPI[0] = args.preview_dpi
    WORD[0] = args.word
    for name in args.figure or figures:
        figures[name](args.preview_dir)


if __name__ == "__main__":
    main()
