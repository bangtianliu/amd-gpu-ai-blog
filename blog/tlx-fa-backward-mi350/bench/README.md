# Evidence scripts

- `bench.py` and `summarize.py`: the paired timing harness behind Figure 8 and
  Table 3. `bench.py` interleaves the TLX kernel, its predecessor and four AITER
  `fmha_v3_bwd` configurations in one process; `python summarize.py a b`
  reproduces Table 3 and the second-GPU numbers from `../data/causal-timing/`.
  It needs `AITER_ROOT` and `AITER_ASM_DIR` for an AITER `b1cdc19e` build.
- `isa.py <gfx950_bwd.py> B HQ HKV N CAUSAL out.json` runs the TLX backward once
  for one shape with a fresh `TRITON_CACHE_DIR` and records static statistics of
  the compiled kernels: registers, LDS, spills and, for the main loop, the MFMA
  mix, `s_waitcnt` and full `lgkmcnt(0)` counts. No timing. Table 1 compares
  `gfx950_bwd.py` as landed with a copy where the `dK` input pins are restored:
  every `resident_operand="unconstrained"` argument removed and `DK_OPERANDS`
  set to `None`. Table 5's TLX column also comes from here. Results:
  `../data/isa.json`, with the build of each entry.
- `acc.py <gfx950_bwd.py> out.json` compares TLX and AITER gradients against an
  FP32 reference on the benchmark shapes (Table 4) and records which TLX kernel
  ran. No timing. Results: `../data/accuracy.json`.

All run against an FBTriton build (`PYTHONPATH=<checkout>/python`,
`TRITON_BACKENDS_IN_TREE=1`) on one gfx950 GPU.
