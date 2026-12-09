"""Summarize the paired causal timing data: python summarize.py a b"""
import json, glob, os, statistics, math, sys
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "causal-timing")
order = ["MHA1K","MHA2K","MHA4K","MHA8K","MHA16K","GQA1K","GQA2K","GQA4K","GQA8K","GQA16K"]
aiters = ["aiter_bhsd_bf16","aiter_bhsd_fp32","aiter_bshd_bf16","aiter_bshd_fp32"]
for gpu in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(DATA, f"gpu_{gpu}_p*.json")))
    data = [json.load(open(f)) for f in files]
    print(f"== GPU {gpu} ({len(files)} processes)")
    gb, ga = [], []
    for s in order:
        rounds = [r for d in data for r in d["shapes"][s]["rounds"]]
        flops = data[0]["shapes"][s]["flops"]
        med = {k: statistics.median(r[k] for r in rounds) for k in rounds[0]}
        best = min(aiters, key=lambda k: med[k])
        vb = statistics.median(r["base"] / r["pr"] for r in rounds)
        va = statistics.median(r[best] / r["pr"] for r in rounds)
        lo_a = min(r[best] / r["pr"] for r in rounds); hi_a = max(r[best] / r["pr"] for r in rounds)
        lo_b = min(r["base"] / r["pr"] for r in rounds); hi_b = max(r["base"] / r["pr"] for r in rounds)
        gb.append(vb); ga.append(va)
        snr = data[0]["shapes"][s]["snr_vs_first"]["pr"]
        print(f"{s:7s} n={len(rounds)} pr {med['pr']:.4f}ms {flops/med['pr']/1e9:5.0f}TF  base {med['base']:.4f}  vs_base {vb:.3f}x [{lo_b:.3f},{hi_b:.3f}]  best {best} {med[best]:.4f}  vs_aiter {va:.3f}x [{lo_a:.3f},{hi_a:.3f}]  snr(pr vs base) {[round(x,1) for x in snr]}")
    g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
    print(f"geomean vs_base {g(gb):.3f}x  vs_aiter {g(ga):.3f}x")
