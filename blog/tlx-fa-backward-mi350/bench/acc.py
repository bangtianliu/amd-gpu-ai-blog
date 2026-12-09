"""BF16 gradient accuracy of TLX fa_backward and AITER fmha_v3_bwd against an FP32 reference.

usage: acc.py <bwd_module.py> <out.json>   (env AITER_ROOT, AITER_ASM_DIR). No timing.
"""
import importlib.util
import json
import os
import sys

import torch

PKG = "triton.tlx.ops.kernels.flash_attn"
D = 128
# The benchmark shapes, so that the timed (exact-shape) routes are the ones checked.
SHAPES = [  # (B, HQ, HKV, N, causal)
    (16, 64, 8, 2048, False),
    (16, 64, 8, 2048, True),
    (16, 64, 8, 4096, True),
    (16, 16, 16, 4096, False),
    (16, 16, 16, 4096, True),
]


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"{PKG}.gfx950_bwd_variant", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PKG
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def reference(q, k, v, do, scale, causal):
    """FP32 forward and backward, one (batch, head) at a time."""
    b, hq, n, _ = q.shape
    group = hq // k.shape[1]
    o = torch.empty_like(q)
    lse = torch.empty((b, hq, n), device=q.device, dtype=torch.float32)
    dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
    dk = torch.zeros(k.shape, device=q.device, dtype=torch.float32)
    dv = torch.zeros(v.shape, device=q.device, dtype=torch.float32)
    mask = torch.ones((n, n), device=q.device, dtype=torch.bool).tril() if causal else None
    for bi in range(b):
        for h in range(hq):
            qh = q[bi, h].float().requires_grad_()
            kh = k[bi, h // group].float().requires_grad_()
            vh = v[bi, h // group].float().requires_grad_()
            s = (qh @ kh.T) * scale
            if causal:
                s = s.masked_fill(~mask, float("-inf"))
            m = torch.logsumexp(s, dim=-1)
            out = torch.exp(s - m[:, None]) @ vh
            out.backward(do[bi, h].float())
            o[bi, h] = out.detach().to(q.dtype)
            lse[bi, h] = m.detach()
            dq[bi, h] = qh.grad
            dk[bi, h // group] += kh.grad
            dv[bi, h // group] += vh.grad
    return o, lse, dq, dk, dv


def errors(actual, expected):
    a, e = actual.float(), expected.float()
    diff = a - e
    return {"rel_rms": (diff.norm() / e.norm()).item(), "max_abs": diff.abs().max().item(),
            "ref_max_abs": e.abs().max().item()}


def main():
    mod = load_module(sys.argv[1])
    dispatch = getattr(mod, "_select_d128_interleaved_dispatch", None)
    sys.path.insert(0, os.path.join(os.environ["AITER_ROOT"], "aiter", "jit"))
    from module_fmha_v3_bwd import fmha_v3_bwd
    results = []
    for b, hq, hkv, n, causal in SHAPES:
        g = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn((b, hq, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn((b, hkv, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn((b, hkv, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
        do = torch.randn((b, hq, n, D), device="cuda", dtype=torch.bfloat16, generator=g)
        scale = D**-0.5
        o, lse, rdq, rdk, rdv = reference(q, k, v, do, scale, causal)
        row = {"shape": [b, hq, hkv, n, causal]}
        if dispatch is not None:
            disp = dispatch((b, hq, n, D), (b, hkv, n, D), causal)
            row["tlx_main_kernel"] = getattr(disp.main_entry, "__name__", str(disp.main_entry))
            row["tlx_bf16_kv_partials"] = bool(getattr(disp, "bf16_kv_partials", False))
        dq, dk, dv = mod.fa_backward(q, k, v, o, do, lse, scale, causal)
        row["tlx"] = {name: errors(x, r) for name, x, r in (("dq", dq, rdq), ("dk", dk, rdk), ("dv", dv, rdv))}
        t = lambda x: x.transpose(1, 2).contiguous()
        rng_state = torch.zeros((2,), dtype=torch.int64, device="cuda")
        for atomic32 in (False, True):
            qa, ka, va, oa, doa = (t(x) for x in (q, k, v, o, do))
            dqa, dka, dva = (torch.empty_like(x) for x in (qa, ka, va))
            fmha_v3_bwd(doa, qa, ka, va, oa, lse, 0.0, scale, causal, -1, -1, False, atomic32, 0, dq=dqa, dk=dka,
                        dv=dva, alibi_slopes=None, rng_state=rng_state, gen=None)
            row[f"aiter_{'fp32' if atomic32 else 'bf16'}_atomics"] = {
                name: errors(x.transpose(1, 2), r)
                for name, x, r in (("dq", dqa, rdq), ("dk", dka, rdk), ("dv", dva, rdv))
            }
        torch.cuda.synchronize()
        results.append(row)
        print(json.dumps({"shape": row["shape"], "kernel": row.get("tlx_main_kernel"), "bf16_partials": row.get("tlx_bf16_kv_partials"), **{p: {gname: round(e["rel_rms"], 5) for gname, e in row[p].items()}
                                                    for p in row if p in ("tlx", "aiter_bf16_atomics", "aiter_fp32_atomics")}}))
    json.dump(results, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
