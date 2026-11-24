"""Render the article's SVG figures; optionally save PNG review previews.

Requires matplotlib. All computation is on the CPU. Run from any directory:
    python path/to/figures/render.py --preview-dir previews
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
    fig, ax = plt.subplots(figsize=(14, height * 0.14))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 100), ylim=(0, height))
    ax.axis("off")
    label(ax, 3, height - 3.5, title, size=21, weight="bold")
    label(ax, 3, height - 7.5, subtitle, size=12, color=MUTED)
    return fig, ax


def label(ax, x, y, text, size=12, color=INK, weight="normal", ha="left", **kw):
    return ax.text(
        x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va="center",
        linespacing=1.4, **kw
    )  # fmt: skip


def box(ax, x, y, w, h, text="", fill=PALE_BLUE, edge=LINE, size=11, weight="normal"):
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
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color,
            linewidth=1.4,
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
        fig.savefig(preview_dir / f"{name}.png", dpi=110)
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
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.84, bottom=0.13)
    fig.text(0.03, 0.945, "Muse Spark Open (MXFP4) on AMD Instinct MI355X: AgentX", fontsize=21, weight="bold")
    fig.text(0.03, 0.9, "Throughput per GPU against per-user speed at matched GPU count and concurrency. "
             "Up and to the right is better.", fontsize=12, color=MUTED)  # fmt: skip
    # The four-GPU points sit close together against the axis, so the main
    # axes label only the eight-GPU points and an inset magnifies the rest.
    inset = fig.add_axes([0.46, 0.50, 0.36, 0.30])
    series = (("sglang", ORANGE, "SGLang", "s"), ("tokenspeed", BLUE, "TokenSpeed", "o"))
    for key, color, name, marker in series:
        rows = sorted(points, key=lambda p: p[key][0])
        xs = [p[key][0] for p in rows]
        ys = [p[key][1] for p in rows]
        curve = _smooth(xs, ys)
        for axes, size in ((ax, 10), (inset, 9)):
            axes.plot(*curve, color=color, linewidth=3, zorder=2)
            axes.plot(xs, ys, linestyle="none", marker=marker, markersize=size, color=color,
                      markeredgecolor=SURFACE, markeredgewidth=2, label=name, zorder=3)  # fmt: skip
        ours = key == "tokenspeed"
        for p in rows:
            x, y = p[key]
            text = f"concurrency {p['concurrency']}   {x:.0f} / {y / 1000:.1f}k"
            axes = ax if p["layout"] == "TP8" else inset
            # The right-most point's label goes above it to stay inside the axes.
            last = ours and x == max(xs)
            axes.annotate(text, (x, y), xytext=(0, 18) if last else (12, 10) if ours else (-12, -14),
                          textcoords="offset points", fontsize=11 if axes is ax else 10,
                          color=INK if ours else MUTED,
                          ha="center" if last else "left" if ours else "right", va="center")  # fmt: skip
    inset.set_xlim(-10, 230)
    inset.set_ylim(39000, 50500)
    inset.set_title("4 GPUs (magnified)", fontsize=11, loc="left", color=INK, pad=6)
    inset.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    inset.tick_params(labelsize=9, length=0)
    inset.grid(color=LINE, linewidth=0.6)
    inset.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        inset.spines[side].set_color(LINE)
    label(ax, 150, 46500, "4 GPUs", size=12, color=MUTED)
    label(ax, 560, 14000, "8 GPUs", size=12, color=MUTED)
    ax.set_xlabel("Interactivity (tokens/s per user) = 1000 / p90 full-response inter-token latency in ms", fontsize=12)
    ax.set_ylabel("Total token throughput per GPU (tokens/s)", fontsize=12)
    ax.set_xlim(0, 760)
    ax.set_ylim(0, 54000)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.grid(color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=13)
    fig.text(0.03, 0.02, "Source: SemiAnalysis InferenceX, AgentX. Labels: interactivity / throughput. Curves join "
             "measured points. PROVISIONAL: TokenSpeed values are stand-ins.", fontsize=10, color=MUTED)  # fmt: skip
    save(fig, "frontier", "Throughput per GPU against interactivity for TokenSpeed and "
         "SGLang on MI355X, one curve per engine through six matched points.", preview_dir)  # fmt: skip


def benchmark_gains(preview_dir):
    points = json.loads((DATA / "results.json").read_text())["points"]
    fig, ax = plt.subplots(figsize=(14, 5.6))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.76, bottom=0.2)
    fig.text(0.03, 0.93, "Muse Spark on MI355X: TokenSpeed relative to SGLang", fontsize=21, weight="bold")
    fig.text(0.03, 0.86, "Change in per-user speed and in throughput per GPU at each matched point "
             "(same GPU count and concurrency).", fontsize=12, color=MUTED)  # fmt: skip
    names = [f"{'8' if p['layout'] == 'TP8' else '4'} GPUs\nconcurrency {p['concurrency']}" for p in points]
    width = 0.36
    # Two measures of one comparison; aqua keeps orange for SGLang elsewhere.
    series = (("Interactivity (tokens/s per user)", 0, BLUE, -width / 2 - 0.02),
              ("Throughput (tokens/s per GPU)", 1, GREEN, width / 2 + 0.02))  # fmt: skip
    top = 0.0
    for name, index, color, offset in series:
        gains = [100 * (p["tokenspeed"][index] / p["sglang"][index] - 1) for p in points]
        top = max(top, max(gains))
        bars = ax.bar([i + offset for i in range(len(points))], gains, width=width, color=color,
                      label=name, zorder=2)  # fmt: skip
        for bar, gain in zip(bars, gains):
            text = f"{gain:+.1f} %" if abs(gain) >= 0.05 else f"{gain:+.2f} %"
            y = gain + 0.8 if gain >= 0 else gain - 0.8
            ax.text(bar.get_x() + bar.get_width() / 2, y, text.replace("-", "−"), ha="center",
                    va="bottom" if gain >= 0 else "top", fontsize=11, color=INK)  # fmt: skip
    ax.axhline(0, color=MUTED, linewidth=1, zorder=3)
    ax.set_xticks(range(len(points)), names, fontsize=11, color=INK)
    ax.set_ylabel("TokenSpeed vs SGLang")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.set_ylim(-4, top * 1.2)
    ax.grid(axis="y", color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(0.03, 0.02, "Source: SemiAnalysis InferenceX, AgentX, Muse Spark Open MXFP4 on AMD Instinct MI355X. "
             "PROVISIONAL: TokenSpeed values are stand-ins.", fontsize=10, color=MUTED)  # fmt: skip
    save(fig, "benchmark-gains", "Paired bars of TokenSpeed's change in interactivity and "
         "in throughput per GPU relative to SGLang at six matched points on MI355X.", preview_dir)  # fmt: skip


def serving_layouts(preview_dir):
    fig, ax = canvas(
        "Two ways to place Muse Spark on MI355X",
        "The latency path keeps every expert on every GPU; the throughput path keeps whole experts on each GPU.",
        height=50,
    )
    # Latency path.
    label(ax, 3, 37.5, "Latency path: 8 GPUs, TP8 / EP1", size=14, weight="bold")
    for g in range(8):
        x = 3 + g * 5.55
        box(ax, x, 22, 4.9, 12, fill=PALE_BLUE)
        label(ax, x + 2.45, 32, f"GPU {g}", size=10, ha="center", color=MUTED)
        for e in range(4):
            box(ax, x + 0.5, 23 + e * 1.9, 3.9, 1.4, fill=BLUE, edge=BLUE)
    label(ax, 3, 18.5, "All 256 experts on every GPU, one eighth of each (512 of 4,096 columns).\n"
          "No expert dispatch between GPUs; partial outputs are summed.", size=11, color=MUTED)  # fmt: skip
    label(ax, 3, 12, "Decode: one launch per layer for 1-2 requests (layers 1-60)\nRunning-request cap: 1-2 (8 at concurrency 28)\n"
          "Prefill: 8K chunks", size=11)  # fmt: skip
    # Throughput path.
    label(ax, 53, 37.5, "Throughput path: 4 GPUs, TP4 / EP4", size=14, weight="bold")
    for g in range(4):
        x = 53 + g * 11.1
        box(ax, x, 22, 9.8, 12, fill=GRAY)
        label(ax, x + 4.9, 32, f"GPU {g}", size=10, ha="center", color=MUTED)
        box(ax, x + 1, 23.2, 7.8, 6.6, fill=BLUE, edge=BLUE)
        label(ax, x + 4.9, 26.5, f"experts\n{g * 64}-{g * 64 + 63}", size=10, ha="center", color="white")
    label(ax, 53, 18.5, "64 whole experts per GPU; attention is tensor-parallel.\n"
          "Each GPU runs the routes of its own experts; contributions are combined.", size=11, color=MUTED)  # fmt: skip
    label(ax, 53, 12, "Decode: regular kernels, FP8 QKV at 33-128 rows\nRunning-request cap: 13-80\n"
          "Prefill: 24K chunks, owned rows, host KV store", size=11)  # fmt: skip
    ax.plot([50, 50], [6, 39], color=LINE, linewidth=1)
    save(fig, "serving-layouts", "Schematic of the eight-GPU latency layout with every "
         "expert sharded across GPUs and the four-GPU throughput layout with 64 whole "
         "experts per GPU.", preview_dir)  # fmt: skip


def fused_boundary(preview_dir):
    fig, ax = canvas(
        "Fusing communication into the kernels around it",
        "The pre-expert boundary of one layer on eight GPUs, 8-16 decode rows (schematic). "
        "Measured at 8 rows: 22.5 to 13.1 microseconds per layer.",
        height=50,
    )
    label(ax, 3, 37.5, "Before: four launches, two independent chains", size=13, weight="bold")
    box(ax, 3, 30, 16, 5, "router GEMM", fill=PALE_BLUE)
    arrow(ax, 19.4, 32.5, 23.6, 32.5)
    box(ax, 24, 30, 16, 5, "top-k", fill=PALE_BLUE)
    box(ax, 3, 23, 16, 5, "pre-expert GEMM", fill=PALE_BLUE)
    arrow(ax, 19.4, 25.5, 23.6, 25.5)
    box(ax, 24, 23, 44, 5, "all-gather + RMSNorm + MXFP4 quantize", fill=PALE_ORANGE)
    label(ax, 3, 18, "After: two launches", size=13, weight="bold")
    box(ax, 3, 3, 20, 13, fill=PALE_BLUE)
    label(ax, 13, 14.4, "launch 1", size=10, ha="center", color=MUTED)
    box(ax, 4.2, 9, 17.6, 4, "router split-K GEMM", fill="white")
    box(ax, 4.2, 4, 17.6, 4, "pre-expert GEMM", fill="white")
    box(ax, 28, 3, 69, 13, fill=PALE_GREEN)
    label(ax, 62.5, 14.4, "launch 2: one program per row for each chain", size=10, ha="center", color=MUTED)
    arrow(ax, 22.2, 11, 29, 11)
    box(ax, 29.4, 9, 14, 4, "top-k", fill="white")
    arrow(ax, 22.2, 6, 29, 6)
    stages = ("push shard\nto peers", "poll\nmailbox", "RMSNorm", "MXFP4\nquantize")
    for i, name in enumerate(stages):
        box(ax, 29.4 + i * 16.7, 4, 14, 4, name, fill=PALE_ORANGE if i < 2 else "white", size=10)
        if i:
            arrow(ax, 29.4 + i * 16.7 - 2.5, 6, 29.4 + i * 16.7 - 0.2, 6)
    label(ax, 97, 1.2, "orange: communication between GPUs", size=10, color=MUTED, ha="right")
    save(fig, "fused-boundary", "Four launches in two independent chains, routing and "
         "the pre-expert activations, become two launches that each hold a stage of "
         "both chains.", preview_dir)  # fmt: skip


def monokernel(preview_dir):
    fig, ax = canvas(
        "One decoder layer's decode step: about twenty launches, or one",
        "Illustrative. A decode monokernel keeps every stage of an eligible layer in one persistent launch; stages hand off through mailboxes.",
        height=50,
    )
    label(ax, 3, 37.5, "Regular path", size=13, weight="bold")
    names = ("norm", "QKV", "RoPE\n+KV", "attn", "gate", "o_proj", "reduce", "norm", "router",
             "pre-\nexpert", "gather", "quant", "top-k", "experts", "sum", "reduce", "post-\nexpert", "norm")  # fmt: skip
    w = 4.75
    for i, name in enumerate(names):
        x = 3 + i * (w + 0.5)
        box(ax, x, 28, w, 6, name, fill=PALE_ORANGE if name in ("reduce", "gather") else PALE_BLUE, size=9)
    label(ax, 3, 24.5, "An illustrative launch sequence: values cross every boundary through memory, and the next launch waits for the last.", size=11, color=MUTED)
    label(ax, 3, 19, "Monokernel", size=13, weight="bold")
    box(ax, 3, 4, 94, 12, fill=PALE_GREEN)
    stages = ("norm", "QKV + gate", "attention", "output", "reduce", "router", "experts", "reduce", "boundary")
    sw = 8.9
    for i, name in enumerate(stages):
        x = 4.2 + i * (sw + 1.35)
        box(ax, x, 6.2, sw, 5, name, fill=PALE_ORANGE if name == "reduce" else "white", size=10)
        if i:
            arrow(ax, x - 1.35, 8.7, x - 0.1, 8.7, color=GREEN)
    label(ax, 50, 13.6, "one persistent launch: stages run as tasks on fixed work-groups, and each polls a mailbox "
          "tagged with the step and layer for its inputs", size=10, ha="center", color=MUTED)  # fmt: skip
    label(ax, 97, 1.5, "orange: communication between GPUs", size=10, color=MUTED, ha="right")
    save(fig, "monokernel", "The regular decode path runs a layer as about twenty "
         "kernel launches; the monokernel runs the same stages in one launch.", preview_dir)  # fmt: skip


def interval_rule(preview_dir):
    fig, ax = canvas(
        "When should the scheduler stop decoding and prefill?",
        "Schematic. Interval 256, at most one prefill round in a row, threshold 5. Three requests are decoding when prompts A, B and C arrive.",
        height=40,
    )

    def lane(y, title, segments):
        label(ax, 3, y + 6.3, title, size=13, weight="bold")
        x = 3
        for kind, text, width in segments:
            fill = {"P": PALE_ORANGE, "D": PALE_BLUE, "d": PALE_BLUE}[kind]
            box(ax, x, y, width, 4, text, fill=fill, size=10)
            x += width + 0.6

    lane(20, "Without the threshold: 256 decode rounds between prefills",
         (("P", "prefill A", 9), ("D", "256 decode rounds", 26), ("P", "prefill B", 9),
          ("D", "256 decode rounds", 26), ("P", "prefill C", 9), ("D", "...", 8)))  # fmt: skip
    lane(7, "With the threshold: below 5 decoding requests, prompts prefill at once",
         (("P", "prefill A", 9), ("d", "1 decode\nround", 7), ("P", "prefill B", 9),
          ("D", "256 decode rounds (5 requests now decode)", 37), ("P", "prefill C", 9), ("D", "...", 8)))  # fmt: skip
    label(ax, 3, 2.5, "Our one-hour comparison at concurrency 28 on 8 GPUs (cap and threshold together): 206.2 to 228.8 tokens/s per user; "
          "longest decode stall 25.2 s to 1.9 s.", size=11, color=MUTED)  # fmt: skip
    save(fig, "interval-rule", "Timelines of prefill and decode rounds with and "
         "without the decode-count threshold on the prefill interval.", preview_dir)  # fmt: skip


def component_gains(preview_dir):
    rows = json.loads((DATA / "components.json").read_text())["rows"]
    rows = sorted(rows, key=lambda r: r["after"] / r["before"])
    fig, ax = plt.subplots(figsize=(14, 6.4))
    fig.subplots_adjust(left=0.37, right=0.84, top=0.8, bottom=0.11)
    fig.text(0.03, 0.945, "What individual changes bought", fontsize=21, weight="bold")
    fig.text(0.03, 0.89, "Time after each change as a share of the time before it (shorter is better); "
             "the labels give the measured before and after.", fontsize=12, color=MUTED)  # fmt: skip
    ys = range(len(rows))[::-1]
    shares = [100 * r["after"] / r["before"] for r in rows]
    ax.barh(list(ys), [100] * len(rows), height=0.56, color=GRAY, zorder=1)
    ax.barh(list(ys), shares, height=0.56, color=BLUE, zorder=2)
    for y, r, share in zip(ys, rows, shares):
        ax.text(102, y, f"{r['before']:g} → {r['after']:g} {r['unit']}", va="center", fontsize=11, color=INK)
        ax.text(share - 1.5, y, f"−{100 - share:.0f} %", va="center", ha="right", fontsize=11,
                color="white", weight="bold")  # fmt: skip
    ax.set_yticks(list(ys), [r["label"] for r in rows], fontsize=11, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25 %", "50 %", "75 %", "before = 100 %"])
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    save(fig, "component-gains", "Horizontal bars of the time remaining after each "
         "optimization relative to before, from 42 percent to 94 percent.", preview_dir)  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, help="also write PNG previews here")
    args = parser.parse_args()
    for figure in (frontier, benchmark_gains, serving_layouts, fused_boundary, monokernel, interval_rule, component_gains):
        figure(args.preview_dir)


if __name__ == "__main__":
    main()
