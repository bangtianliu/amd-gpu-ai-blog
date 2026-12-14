"""Render the article's figures from ../data/results.json.

Requires matplotlib. CPU only. Run from any directory:
    python path/to/figures/render.py            # SVGs
    python path/to/figures/render.py --png      # also PNG previews
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import diagrams

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT.parent / "data" / "results.json").read_text())

INK = "#1f2328"
MUTED = "#57606a"
GRID = "#e5e7eb"
SURFACE = "#ffffff"
# TLX is blue and the baseline orange, in every figure.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
# Baselines are neutral gray so orange can keep meaning dQ in the diagrams.
BASE = "#6e7781"
AQUA = "#1baf7a"
LANE = "#f3f4f6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "svg.fonttype": "path",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def _label_n(n):
    return f"{n // 1024}K"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def noncausal_vs_hipkittens():
    t = DATA["noncausal_d128_vs_hipkittens"]
    rows = t["rows"]
    groups = [("GQA, 64 query / 8 KV heads", [r for r in rows if r[2] == 8]),
              ("MHA, 16 heads", [r for r in rows if r[2] == 16])]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    width = 0.38
    for ax, (title, rs) in zip(axes, groups):
        xs = range(len(rs))
        tlx = [r[4] for r in rs]
        hk = [r[5] for r in rs]
        ax.bar([x - width / 2 - 0.01 for x in xs], tlx, width, color=BLUE, label="TLX")
        ax.bar([x + width / 2 + 0.01 for x in xs], hk, width, color=BASE, label="HipKittens")
        for x, a, b in zip(xs, tlx, hk):
            ax.text(x, max(a, b) + 18, f"{a / b:.3f}×", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.set_xticks(list(xs), [_label_n(r[3]) for r in rs])
        ax.set_xlabel("Sequence length N")
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_ylim(0, 1150)
        _style(ax)
    axes[0].set_ylabel("TFLOP/s")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", frameon=False, ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def causal_vs_aiter():
    t = DATA["causal_d128_vs_aiter"]
    rows = t["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, fam, title in ((axes[0], "GQA", "GQA, 64 query / 8 KV heads"), (axes[1], "MHA", "MHA, 16 heads")):
        rs = [r for r in rows if r[0] == fam]
        xs = list(range(len(rs)))
        ys = [r[9] for r in rs]
        ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        rng = t["per_round_range_gpu_a"][fam]
        ax.vlines(xs, [lo for lo, _ in rng], [hi for _, hi in rng], color=BLUE, linewidth=1.2, alpha=0.6)
        for x, (lo, hi) in zip(xs, rng):
            ax.hlines([lo, hi], x - 0.08, x + 0.08, color=BLUE, linewidth=1.2, alpha=0.6)
        ax.scatter(xs, ys, s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        for x, y, (lo, hi) in zip(xs, ys, rng):
            # The white box keeps the label readable where it crosses a cap or the 1.0 line.
            ax.text(x + 0.14, y, f"{y:.3f}×", ha="left", va="center", fontsize=9.5, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none"))
        ax.set_xticks(xs, [_label_n(r[4]) for r in rs])
        ax.set_xlim(-0.5, len(rs) - 0.5)
        ax.set_xlabel("Sequence length N")
        ax.set_title(title, fontsize=11, loc="left")
        _style(ax)
    axes[0].set_ylim(0.96, 1.18)
    axes[0].set_ylabel("Speedup over AITER fmha_v3_bwd")
    axes[0].text(4.45, 0.997, "AITER = 1.0", color=MUTED, fontsize=9, ha="right", va="top")
    axes[1].text(4.45, 1.17, "dot: median of 14 paired rounds\nbar: min to max over rounds", color=MUTED,
                 fontsize=8.5, ha="right", va="top")
    fig.tight_layout()
    return fig


FIGURES = {
    "backward-dataflow": diagrams.backward_dataflow,
    "register-budget": diagrams.register_budget,
    "ownership": diagrams.ownership,
    "delayed-dq-timeline": diagrams.delayed_dq_timeline,
    "pin-wait": diagrams.pin_wait,
    "causal-pairing": diagrams.causal_pairing,
    "noncausal-vs-hipkittens": noncausal_vs_hipkittens,
    "causal-vs-aiter": causal_vs_aiter,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", action="store_true", help="also write PNG previews")
    args = parser.parse_args()
    for name, build in FIGURES.items():
        fig = build()
        fig.savefig(ROOT / f"{name}.svg")
        if args.png:
            fig.savefig(ROOT / f"{name}.png", dpi=110)
        plt.close(fig)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
