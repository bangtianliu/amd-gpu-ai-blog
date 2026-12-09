"""Compile (run once) the gfx950 FA backward for one shape and report static ISA stats.

usage: isa.py <bwd_module.py> <B> <HQ> <HKV> <N> <causal 0|1> <out.json>
Set TRITON_CACHE_DIR to a fresh directory per invocation. No timing is done.
"""
import glob
import importlib.util
import json
import os
import re
import sys

import torch

PKG = "triton.tlx.ops.kernels.flash_attn"


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"{PKG}.gfx950_bwd_variant", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PKG
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def meta(text, key):
    m = re.search(rf"\.{key}:\s+(\d+)", text)
    return int(m.group(1)) if m else None


def loop_stats(text):
    """Stats of the basic-block range that forms the hottest loop (most MFMAs)."""
    body = text.split("\n")
    labels = {}
    for i, line in enumerate(body):
        m = re.match(r"^(\.LBB\d+_\d+):", line)
        if m:
            labels[m.group(1)] = i
    best = None
    for i, line in enumerate(body):
        m = re.match(r"\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)", line) or re.match(r"\s+s_branch\s+(\.LBB\d+_\d+)", line)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            seg = body[labels[m.group(1)]:i + 1]
            mfma = sum("v_mfma" in s for s in seg)
            if best is None or mfma > best["mfma"]:
                kinds = {}
                for line in seg:
                    m2 = re.search(r"v_mfma_\w+?_(\d+)x(\d+)x(\d+)", line)
                    if m2:
                        kinds[m2.group(0)] = kinds.get(m2.group(0), 0) + 1
                flops = 0
                for kname, cnt in kinds.items():
                    a, b2, c = map(int, re.search(r"(\d+)x(\d+)x(\d+)", kname).groups())
                    flops += 2 * a * b2 * c * cnt
                best = {
                    "lines": len(seg),
                    "mfma": mfma,
                    "mfma_kinds": kinds,
                    "mfma_mflop_per_wave_iteration": flops / 1e6,
                    "lgkmcnt0": sum(bool(re.search(r"s_waitcnt.*lgkmcnt\(0\)", s)) for s in seg),
                    "waitcnt": sum("s_waitcnt" in s for s in seg),
                    "s_nop": sum("s_nop" in s for s in seg),
                    "ds_read": sum("ds_read" in s for s in seg),
                    "accvgpr_mov": sum("v_accvgpr_mov" in s for s in seg),
                    "scratch": sum(bool(re.match(r"\s+scratch_", s)) for s in seg),
                }
    return best


def main():
    path, b, hq, hkv, n, causal, out = sys.argv[1:]
    b, hq, hkv, n, causal = int(b), int(hq), int(hkv), int(n), bool(int(causal))
    mod = load_module(path)
    d = 128
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((b, hq, n, d), device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn((b, hkv, n, d), device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn((b, hkv, n, d), device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn_like(q)
    o = torch.randn_like(q)
    lse = torch.randn((b, hq, n), device="cuda", dtype=torch.float32)
    mod.fa_backward(q, k, v, o, do, lse, d**-0.5, causal)
    torch.cuda.synchronize()
    kernels = []
    for f in glob.glob(os.path.join(os.environ["TRITON_CACHE_DIR"], "*", "*.amdgcn")):
        text = open(f).read()
        name = os.path.basename(f)[:-len(".amdgcn")]
        kernels.append({
            "kernel": name,
            "vgpr": meta(text, "vgpr_count"),
            "agpr": meta(text, "agpr_count"),
            "sgpr": meta(text, "sgpr_count"),
            "vgpr_spill": meta(text, "vgpr_spill_count"),
            "lds_bytes": json.load(open(f[:-len(".amdgcn")] + ".json")).get("shared"),
            "private_bytes": meta(text, "private_segment_fixed_size"),
            "mfma_total": text.count("v_mfma"),
            "lgkmcnt0_total": len(re.findall(r"s_waitcnt[^\n]*lgkmcnt\(0\)", text)),
            "hot_loop": loop_stats(text),
            "scratch_ops_total": len(re.findall(r"^\s+scratch_", text, re.M)),
        })
    kernels.sort(key=lambda r: -r["mfma_total"])
    json.dump({"shape": [b, hq, hkv, n, causal], "module": os.path.basename(path), "kernels": kernels}, open(out, "w"),
              indent=1)
    main_k = kernels[0]
    print(json.dumps({k: main_k[k] for k in main_k if k != "hot_loop"}), json.dumps(main_k["hot_loop"]))


if __name__ == "__main__":
    main()
