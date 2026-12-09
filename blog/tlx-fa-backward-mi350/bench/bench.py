"""Paired causal D128 attention-backward timing: TLX before and after, and AITER.

One process loads the base and PR copies of gfx950_bwd.py as separate modules
on the same Triton build (the PR changes only Python), plus AITER fmha_v3_bwd.
Each round times every provider in alternating order on the same inputs.
A sample is the median of WINDOWS event windows, each covering ITERS calls.
"""
import argparse
import importlib.util
import json
import math
import os
import statistics
import sys

import torch

SHAPES = {
    # name: (B, HQ, HKV, N)
    "MHA1K": (16, 16, 16, 1024),
    "MHA2K": (16, 16, 16, 2048),
    "MHA4K": (16, 16, 16, 4096),
    "MHA8K": (16, 16, 16, 8192),
    "MHA16K": (16, 16, 16, 16384),
    "GQA1K": (16, 64, 8, 1024),
    "GQA2K": (16, 64, 8, 2048),
    "GQA4K": (16, 64, 8, 4096),
    "GQA8K": (16, 64, 8, 8192),
    "GQA16K": (15, 64, 8, 16384),
}
D = 128
PKG = "triton.tlx.ops.kernels.flash_attn"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PKG
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_inputs(b, hq, hkv, n, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((b, hq, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn((b, hkv, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn((b, hkv, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn((b, hq, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
    o = torch.empty_like(q)
    lse = torch.empty((b, hq, n), device="cuda", dtype=torch.float32)
    scale = D**-0.5
    group = hq // hkv
    chunk = 2048
    rows = torch.arange(n, device="cuda")
    with torch.no_grad():
        for bi in range(b):
            for h in range(hq):
                kh, vh = k[bi, h // group].float(), v[bi, h // group].float()
                for s in range(0, n, chunk):
                    e = min(n, s + chunk)
                    sc = (q[bi, h, s:e].float() @ kh[:e].T) * scale
                    sc.masked_fill_(rows[None, :e] > rows[s:e, None], float("-inf"))
                    m = torch.logsumexp(sc, dim=-1)
                    lse[bi, h, s:e] = m
                    o[bi, h, s:e] = (torch.exp(sc - m[:, None]) @ vh[:e]).to(torch.bfloat16)
    return q, k, v, o, do, lse, scale


def tlx_call(module, q, k, v, o, do, lse, scale):
    return lambda: module.fa_backward(q, k, v, o, do, lse, scale, True)


def aiter_calls(q, k, v, o, do, lse, scale):
    # aiter/__init__ at b1cdc19e requires flydsl>=0.2.4; load the built
    # extension that aiter.ops.mha.fmha_v3_bwd forwards to instead.
    sys.path.insert(0, os.path.join(os.environ["AITER_ROOT"], "aiter", "jit"))
    from module_fmha_v3_bwd import fmha_v3_bwd
    calls = {}
    layouts = {
        # BHSD storage viewed as BSHD, and contiguous BSHD storage.
        "bhsd": lambda x: x.transpose(1, 2),
        "bshd": lambda x: x.transpose(1, 2).contiguous(),
    }
    rng_state = torch.zeros((2,), dtype=torch.int64, device="cuda")
    for lname, fn in layouts.items():
        qa, ka, va, oa, doa = (fn(x) for x in (q, k, v, o, do))
        dqa, dka, dva = (torch.empty_like(x) for x in (qa, ka, va))
        for atomic32 in (False, True):

            def call(qa=qa, ka=ka, va=va, oa=oa, doa=doa, dqa=dqa, dka=dka, dva=dva, atomic32=atomic32):
                fmha_v3_bwd(doa, qa, ka, va, oa, lse, 0.0, scale, True, -1, -1, False, atomic32, 0, dq=dqa, dk=dka,
                            dv=dva, alibi_slopes=None, rng_state=rng_state, gen=None)
                return dqa, dka, dva

            calls[f"aiter_{lname}_{'fp32' if atomic32 else 'bf16'}"] = call
    return calls


def time_call(fn, iters, windows):
    start = [torch.cuda.Event(enable_timing=True) for _ in range(windows)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(windows)]
    fn()
    torch.cuda.synchronize()
    for w in range(windows):
        start[w].record()
        for _ in range(iters):
            fn()
        end[w].record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) / iters for s, e in zip(start, end))


def snr_db(actual, expected):
    actual, expected = actual.float(), expected.float()
    err = (actual - expected).pow(2).sum().item()
    return float("inf") if err == 0 else 10 * math.log10(expected.pow(2).sum().item() / err)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-bwd", required=True)
    p.add_argument("--pr-bwd", required=True)
    p.add_argument("--providers", default="base,pr,aiter")
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--windows", type=int, default=5)
    p.add_argument("--window-ms", type=float, default=20.0)
    p.add_argument("--process-index", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    providers = args.providers.split(",")
    modules = {}
    if "base" in providers:
        modules["base"] = load_module("gfx950_bwd_base", args.base_bwd)
    if "pr" in providers:
        modules["pr"] = load_module("gfx950_bwd_pr", args.pr_bwd)
    props = torch.cuda.get_device_properties(0)
    result = {
        "device": {"name": props.name, "cus": props.multi_processor_count, "pci_bus_id_unused": getattr(props, "pci_bus_id",
                                                                                                    None)},
        "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
        "args": vars(args),
        "shapes": {},
    }
    for name in args.shapes.split(","):
        b, hq, hkv, n = SHAPES[name]
        tensors = make_inputs(b, hq, hkv, n)
        calls = {key: tlx_call(mod, *tensors) for key, mod in modules.items()}
        if "aiter" in providers:
            calls.update(aiter_calls(*tensors))
        # Correctness cross-check against the first TLX provider.
        outs = {key: [x.clone() for x in fn()] for key, fn in calls.items()}
        torch.cuda.synchronize()
        ref_key = next(iter(modules), None)
        checks = {}
        if ref_key is not None:
            for key, out in outs.items():
                cand = [x.transpose(1, 2) if key.startswith("aiter_") else x for x in out]
                checks[key] = [snr_db(c, r) for c, r in zip(cand, outs[ref_key])]
        del outs
        est = {key: time_call(fn, 1, 2) for key, fn in calls.items()}
        iters = {key: max(1, math.ceil(args.window_ms / ms)) for key, ms in est.items()}
        keys = list(calls)
        rounds = []
        for r in range(args.rounds):
            order = keys if (r + args.process_index) % 2 == 0 else keys[::-1]
            rounds.append({key: time_call(calls[key], iters[key], args.windows) for key in order})
        flops = 5 * b * hq * n * n * D
        result["shapes"][name] = {"shape": [b, hq, hkv, n, D], "flops": flops, "iters": iters, "snr_vs_first": checks,
                                  "rounds": rounds}
        summary = {key: statistics.median(rd[key] for rd in rounds) for key in keys}
        print(name, json.dumps({k: round(v, 4) for k, v in summary.items()}), flush=True)
        del calls, tensors
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
