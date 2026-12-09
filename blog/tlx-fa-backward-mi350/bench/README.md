# Evidence scripts

Neither script times anything; they compile or check numerics only.

- `isa.py <gfx950_bwd.py> B HQ HKV N CAUSAL out.json` runs the TLX FA backward once
  for one shape with a fresh `TRITON_CACHE_DIR` and records static statistics of the
  compiled kernels: register and LDS use, spills, and, for the main loop, MFMA,
  `s_waitcnt` and `lgkmcnt(0)` counts. Listing 2 and the pin table come from running
  it on `gfx950_bwd.py` as landed and on a copy with `resident_operand="unconstrained"`
  removed. Results: `../data/isa.json`.
- `acc.py <gfx950_bwd.py> out.json` compares TLX and AITER `fmha_v3_bwd` gradients
  against an FP32 reference (Table 2). It needs `AITER_ROOT` and `AITER_ASM_DIR`
  pointing at an AITER `b1cdc19e` build. Results: `../data/accuracy.json`.

Both run against an FBTriton build (`PYTHONPATH=<checkout>/python`,
`TRITON_BACKENDS_IN_TREE=1`) on one gfx950 GPU.
