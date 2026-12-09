"""Schematic diagrams for the article (not to scale). Imported by render.py."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#1f2328"
MUTED = "#57606a"
SURFACE = "#ffffff"
BLUE = "#2a78d6"
BLUE_LIGHT = "#cde2fb"
BLUE_MID = "#86b6ef"
ORANGE = "#eb6834"
ORANGE_LIGHT = "#fbd9c9"
AQUA = "#1baf7a"
AQUA_LIGHT = "#c9eedf"
YELLOW = "#eda100"
GRAY = "#d0d7de"
LANE = "#f3f4f6"


def _canvas(w, h, xmax=100, ymax=60):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, text, edge, fill=SURFACE, size=9.5, color=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", linewidth=1.5,
                                edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def _arrow(ax, x0, y0, x1, y1, color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, linewidth=1.3,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))


def ownership():
    """One workgroup owns a KV tile and sweeps every query tile of every head that shares it."""
    fig, ax = _canvas(9.5, 4.6, 100, 60)
    x0, y0, w, h = 8, 6, 40, 44
    tiles, heads = 8, 8
    tw, hh = w / tiles, h / heads
    own = 3
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=LANE, edgecolor=MUTED, linewidth=1))
    ax.add_patch(Rectangle((x0 + own * tw, y0), tw, h, facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=1.8))
    for i in range(1, tiles):
        ax.plot([x0 + i * tw] * 2, [y0, y0 + h], color="#ffffff", linewidth=1.2)
    for j in range(1, heads):
        ax.plot([x0, x0 + w], [y0 + j * hh] * 2, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
    for j in range(heads):
        ax.text(x0 - 1, y0 + h - (j + 0.5) * hh, f"h{j}", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.text(x0 + w / 2, y0 + h + 2.5, "keys of one KV head, in 256-row tiles", ha="center", fontsize=9.5,
            color=MUTED)
    ax.text(x0 - 5.5, y0 + h / 2, "queries of the 8 heads\nsharing that KV head", ha="center", va="center",
            rotation=90, fontsize=9.5, color=MUTED)
    # sweep arrow inside owned column
    cx = x0 + (own + 0.5) * tw
    sub = 3
    for j in range(heads):
        for k in range(sub):
            yy = y0 + h - j * hh - (k + 0.5) * hh / sub
            ax.add_patch(Rectangle((cx - tw * 0.32, yy - hh / sub * 0.32), tw * 0.64, hh / sub * 0.64,
                                   facecolor=BLUE, edgecolor="none", alpha=0.3 + 0.08 * j))
    _arrow(ax, cx + tw * 0.62, y0 + h - 1, cx + tw * 0.62, y0 + 1, color=BLUE)
    ax.text(cx + tw * 0.85, y0 + h / 2, "step t walks every\nquery tile of every head", ha="left", va="center",
            fontsize=8.5, color=BLUE)
    # right side: where data lives
    bx = 66
    _box(ax, bx, 41, 31, 9, "K, V tile → LDS\nloaded once per workgroup", AQUA, AQUA_LIGHT)
    _box(ax, bx, 25, 31, 9, "dK, dV → FP32 registers\nstored once, no reduction", BLUE, BLUE_LIGHT)
    _box(ax, bx, 9, 31, 9, "dQ partials → global memory\npacked BF16 atomics", ORANGE, ORANGE_LIGHT)
    top = y0 + h
    _arrow(ax, x0 + w + 0.3, top - 1, bx - 0.8, 45.5, rad=-0.1)
    _arrow(ax, x0 + (own + 1) * tw + 0.3, y0 + h * 0.3, bx - 0.8, 29.5, rad=0.1)
    _arrow(ax, x0 + (own + 1) * tw + 0.5, y0 + 4, bx - 0.8, 13.5, rad=0.15)
    ax.text(bx + 15.5, 3, "Other workgroups own the other KV tiles;\nonly dQ crosses workgroups.", ha="center",
            va="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    return fig


def _seg(ax, x, y, w, h, text, fill, edge, hatch=None, size=8.5, color=INK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=1.2, hatch=hatch))
    if text:
        box = dict(boxstyle="round,pad=0.1", facecolor="#f6f8fa", edgecolor="none") if hatch else None
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, bbox=box)


def delayed_dq_timeline():
    """Instruction stream of one wave: dQ issued right away vs one step late."""
    fig, ax = _canvas(9.5, 3.9, 100, 44)
    h = 6
    # Row A: dQ right away
    ya = 28
    ax.text(1, ya + h + 3.2, "dQ right away", fontsize=10, color=INK, weight="bold")
    x = 2
    for step in ("t", "t+1"):
        _seg(ax, x, ya, 15, h, f"S, P, dV, dP, dS({step})", BLUE_LIGHT, BLUE, size=8)
        x += 15
        _seg(ax, x, ya, 12, h, f"dK({step})", BLUE_MID, BLUE)
        x += 12
        _seg(ax, x, ya, 9, h, "stall: dS\nvia LDS+barrier", "#f6f8fa", MUTED, hatch="///", size=8, color=MUTED)
        x += 9
        _seg(ax, x, ya, 12, h, f"dQ({step})", ORANGE_LIGHT, ORANGE)
        x += 12
    end_a = x
    # Row B: one step late
    yb = 10
    ax.text(1, yb + h + 3.2, "dQ one step late", fontsize=10, color=INK, weight="bold")
    x = 2
    for step, prev in (("t", "t-1"), ("t+1", "t")):
        _seg(ax, x, yb, 15, h, f"S, P, dV, dP, dS({step})", BLUE_LIGHT, BLUE, size=8)
        x += 15
        n = 12
        wseg = 24 / n
        for k in range(n):
            c = (BLUE_MID, BLUE) if k % 2 == 0 else (ORANGE_LIGHT, ORANGE)
            _seg(ax, x + k * wseg, yb, wseg, h, None, c[0], c[1])
        ax.text(x + 12, yb + h / 2, f"dK({step}) ⇄ dQ({prev})", ha="center", va="center", fontsize=8.5,
                color=INK, bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.85))
        x += 24
    end_b = x
    ax.annotate("", xy=(end_b, yb - 2.2), xytext=(end_a, yb - 2.2),
                arrowprops=dict(arrowstyle="<->", color=MUTED, linewidth=1.1))
    ax.text((end_a + end_b) / 2, yb - 4.6, "time saved per two steps", ha="center", fontsize=8.5, color=MUTED)
    ax.text(end_b + 1, yb + h / 2, "dS(t) → LDS slot t mod 2;\ndQ(t-1) reads the other slot",
            fontsize=8, color=MUTED, va="center")
    ax.annotate("", xy=(98, 2), xytext=(2, 2), arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1))
    ax.text(98, 3.2, "time (schematic)", ha="right", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    return fig


def pin_wait():
    """Where the LDS wait lands, with and without an operand pin."""
    fig, ax = _canvas(9.5, 4.2, 100, 50)
    h = 5
    unit = 4.6
    read_w, lat = 1.6, 4.5  # in units: issue width of a read, LDS latency

    def lane(y, title, seq):
        ax.text(1, y + h + 7.4, title, fontsize=10, color=INK, weight="bold")
        ax.text(1, y + h / 2, "wave issues", fontsize=8.5, color=MUTED, va="center")
        ax.text(1, y + h + 3.1, "LDS reads\nin flight", fontsize=8.5, color=MUTED, va="center")
        x = 16
        styles = {
            "read": (AQUA_LIGHT, AQUA, None),
            "mfma": (BLUE_LIGHT, BLUE, None),
            "use": (BLUE_MID, BLUE, None),
            "stall": ("#f6f8fa", MUTED, "///"),
            "pin": (SURFACE, INK, None),
        }
        for kind, w, label in seq:
            if kind == "pin":
                ax.plot([x, x], [y - 1.2, y + h + 0.4], color=INK, linewidth=2)
                ax.text(x, y - 2.4, "pin (no instruction)", ha="center", va="top", fontsize=7.8, color=INK)
                continue
            fill, edge, hatch = styles[kind]
            _seg(ax, x, y, w * unit, h, label, fill, edge, hatch=hatch, size=7.8,
                 color=MUTED if kind == "stall" else INK)
            x += w * unit
        for k in range(2):
            ax.add_patch(Rectangle((16 + k * read_w * unit, y + h + 1.2 + k * 1.7), lat * unit, 1.2,
                                   facecolor=AQUA, edgecolor="none", alpha=0.7))
        return x

    stall = read_w + lat - 2 * read_w
    end_p = lane(30, "Pinned operand", [("read", read_w, "ds_read"), ("read", read_w, "ds_read"),
                                        ("stall", stall, "s_waitcnt\nlgkmcnt(0)"), ("pin", 0, "pin"),
                                        ("mfma", 1.5, "MFMA"), ("mfma", 1.5, "MFMA"), ("mfma", 1.5, "MFMA"),
                                        ("use", 1.5, "MFMA ←")])
    end_u = lane(6, "Unpinned operand", [("read", read_w, "ds_read"), ("read", read_w, "ds_read"),
                                         ("mfma", 1.5, "MFMA"), ("mfma", 1.5, "MFMA"), ("mfma", 1.5, "MFMA"),
                                         ("use", 1.5, "MFMA ←")])
    ax.annotate("", xy=(end_u, 3.3), xytext=(end_p, 3.3), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text((end_u + end_p) / 2, 0.8, "stall removed", ha="center", fontsize=8.5, color=MUTED)
    ax.text(99, 26, "MFMA ← : the instruction that\nactually uses the loaded data", ha="right", fontsize=8,
            color=MUTED, va="center")
    fig.tight_layout()
    return fig


def causal_pairing():
    """Causal work per KV tile, and pairing tile p with tile tiles-1-p."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    tiles = 8
    pair_colors = [BLUE, ORANGE, AQUA, YELLOW]
    ax.set_xlim(-0.6, tiles + 0.2)
    ax.set_ylim(tiles + 1.4, -0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    for p in range(tiles):
        c = pair_colors[min(p, tiles - 1 - p)]
        for q in range(tiles):
            if q >= p:
                full = q > p
                ax.add_patch(Rectangle((p, q), 1, 1, facecolor=c, alpha=0.75 if full else 0.4, edgecolor=SURFACE,
                                       linewidth=1.5))
            else:
                ax.add_patch(Rectangle((p, q), 1, 1, facecolor=LANE, edgecolor=SURFACE, linewidth=1.5))
        ax.text(p + 0.5, tiles + 0.45, str(p), ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(tiles / 2, tiles + 1.15, "KV tile p (keys) →", ha="center", va="center", fontsize=9, color=MUTED)
    ax.text(-0.35, tiles / 2, "query tiles ↓", ha="center", va="center", rotation=90, fontsize=9, color=MUTED)
    ax.set_title("Valid work under a causal mask", fontsize=10.5, loc="left")

    work = [tiles - p for p in range(tiles)]
    xs = list(range(tiles))
    bx.bar([x - 0.2 for x in xs], work, width=0.38, color=GRAY, label="one program per tile")
    paired = [work[p] + work[tiles - 1 - p] for p in range(tiles // 2)]
    for p, v in enumerate(paired):
        c = pair_colors[p]
        bx.bar(p + 0.2, work[p], width=0.38, color=c, alpha=0.75)
        bx.bar(p + 0.2, work[tiles - 1 - p], bottom=work[p], width=0.38, color=c, alpha=0.75, hatch="///",
               edgecolor=SURFACE)
        bx.text(p + 0.2, v + 0.2, f"tiles {p}+{tiles - 1 - p}", ha="center", fontsize=7.5, color=INK, rotation=90,
                va="bottom")
    bx.bar([], [], color="#8c959f", label="paired: tile p (solid) + tile 7-p (hatched)")
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.set_xticks(xs, [str(x) for x in xs])
    bx.set_xlabel("program")
    bx.set_ylabel("query tiles to process")
    bx.set_ylim(0, 13)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    bx.set_axisbelow(True)
    bx.legend(frameon=False, fontsize=8.5, loc="upper right")
    bx.set_title("Work per program", fontsize=10.5, loc="left")
    fig.tight_layout()
    return fig


def backward_dataflow():
    """The five matrix products of attention backward and their two reduction directions."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 4.4), gridspec_kw={"width_ratios": [1.55, 1]})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def node(x, y, text, kind, w=13, h=6):
        style = {"in": (LANE, MUTED), "mm": (BLUE_LIGHT, BLUE), "ew": (SURFACE, MUTED),
                 "out": (ORANGE_LIGHT, ORANGE)}[kind]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    linewidth=1.4, edgecolor=style[1], facecolor=style[0]))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.8, color=INK)

    def link(a, b):
        _arrow(ax, a[0], a[1], b[0], b[1])

    # inputs
    node(8, 54, "Q", "in", 9)
    node(22, 54, "K", "in", 9)
    node(36, 54, "LSE", "in", 9)
    node(54, 54, "dO", "in", 9)
    node(70, 54, "V", "in", 9)
    node(88, 54, "Δ = rowsum(O∘dO)", "ew", 22)
    # products and element-wise
    node(14, 40, "S = QKᵀ", "mm")
    node(36, 40, "P = exp(S·scale − LSE)", "ew", 22)
    node(62, 40, "dP = dO Vᵀ", "mm", 15)
    node(80, 28, "dS = P∘(dP − Δ)", "ew", 20)
    node(40, 24, "dV += Pᵀ dO", "mm", 16)
    node(62, 12, "dK += dSᵀ Q", "mm", 16)
    node(88, 12, "dQ += dS K", "mm", 16)
    node(48, 12, "Q", "in", 6, 5)
    node(78, 3.5, "K", "in", 5, 5)
    link((51.2, 12), (53.7, 12))
    link((80.5, 5), (84, 8.8))
    for a, b in [((8, 51), (13, 43)), ((22, 51), (17, 43)), ((20.5, 40), (24.8, 40)), ((36, 51), (36, 43)),
                 ((54, 51), (60, 43)), ((70, 51), (64, 43)), ((36, 37), (39, 27)), ((54, 51), (42, 27)),
                 ((62, 37), (76, 31)), ((88, 51), (84, 31)), ((46, 40), (71, 30)), ((78, 25), (65, 15)),
                 ((83, 25), (87, 15))]:
        link(a, b)
    ax.text(2, 3, "blue: the five matrix products (MFMA work); white: element-wise", fontsize=8.5,
            color=MUTED)
    ax.set_title("Backward dataflow for one tile", fontsize=10.5, loc="left")

    # reduction directions
    bx.set_xlim(-1.5, 10)
    bx.set_ylim(10, -2.2)
    bx.set_aspect("equal")
    bx.axis("off")
    n = 8
    for i in range(n):
        for j in range(n):
            bx.add_patch(Rectangle((j, i), 1, 1, facecolor=LANE, edgecolor=SURFACE, linewidth=1.2))
    col = 6
    row = 3
    for i in range(n):
        bx.add_patch(Rectangle((col, i), 1, 1, facecolor=BLUE_MID, edgecolor=SURFACE, linewidth=1.2))
    for j in range(n):
        bx.add_patch(Rectangle((j, row), 1, 1, facecolor=ORANGE_LIGHT if j != col else "#c9a3d9",
                               edgecolor=SURFACE, linewidth=1.2))
    _arrow(bx, col + 0.5, -0.1, col + 0.5, n + 0.6, color=BLUE)
    bx.text(col + 0.5, n + 1.3, "dK, dV of one key:\nsum over all queries", ha="center", va="top", fontsize=8.5,
            color=BLUE)
    _arrow(bx, -0.4, row + 0.5, n + 0.7, row + 0.5, color=ORANGE)
    bx.text(-0.5, n + 1.3, "dQ of one query:\nsum over all keys", ha="left", va="top", fontsize=8.5,
            color=ORANGE)
    bx.text(n / 2, -1.6, "keys →", ha="center", fontsize=8.5, color=MUTED)
    bx.text(-1.1, n / 2 + 1.5, "queries ↓", ha="center", rotation=90, fontsize=8.5, color=MUTED)
    bx.set_title("Two reduction directions", fontsize=10.5, loc="left")
    fig.tight_layout()
    return fig


def register_budget():
    """512 registers per lane at one wave per SIMD: 256 AGPRs and 256 VGPRs."""
    fig, ax = _canvas(9.5, 2.1, 100, 22)
    x0, y, h, scale = 4, 8, 6, 92 / 512
    parts = [(128, "dK accumulators, 128", BLUE, SURFACE), (128, "other, 128", LANE, INK),
             (128, "dV accumulators, 128", BLUE_MID, INK), (128, "other, 128", LANE, INK)]
    x = x0
    for n, label, fill, color in parts:
        ax.add_patch(Rectangle((x, y), n * scale, h, facecolor=fill, edgecolor=SURFACE, linewidth=2))
        ax.text(x + n * scale / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, color=color)
        x += n * scale
    half = 256 * scale
    for k, name in enumerate(("256 AGPRs", "256 VGPRs")):
        xs = x0 + k * half
        ax.plot([xs + 0.5, xs + half - 0.5], [y + h + 1.2] * 2, color=MUTED, linewidth=1)
        ax.text(xs + half / 2, y + h + 2.2, name, ha="center", va="bottom", fontsize=9, color=INK)
    ax.text(x0, y - 3.2, "One lane at one wave per SIMD. 'Other': operand fragments, S, P, dS and addresses.",
            fontsize=8.5, color=MUTED)
    fig.tight_layout()
    return fig
