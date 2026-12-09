# State-of-the-Art FlashAttention Backward on AMD Instinct MI350 Series GPUs with TLX

> **Draft.** Every number below was measured on AMD Instinct MI350X (gfx950,
> 1000 W) and comes from a public pull request in
> [facebookexperimental/triton](https://github.com/facebookexperimental/triton);
> `data/results.json` maps each one to its source. MI355X uses the same gfx950
> silicon at a higher power limit, so a claim about MI355X itself needs a rerun
> there. Open items are listed under [Before publication](#before-publication).

*By [authors to be added]*

Code: [`gfx950_bwd.py`](https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn/gfx950_bwd.py) in
[FBTriton](https://github.com/facebookexperimental/triton), Meta's Triton fork.

*977.5 TFLOP/s for BF16 attention backward at head dimension 128, about 42% of
the MI350X's dense BF16 peak, and faster than HipKittens on all ten noncausal
shapes we compared. The kernels are written in Python with TLX; there is no
assembly in the kernel source.*

Every training step runs attention backward once per attention layer, and it
does two and a half times the matrix arithmetic of the forward pass: five
matrix products per tile instead of two. On AMD Instinct GPUs the fastest
backward kernels have been written by hand: AITER's `fmha_v3_bwd` is assembly,
and HipKittens assigns physical registers in C++ templates. This article shows
how we reached and passed both with Triton Low-Level Extensions
([TLX](https://github.com/facebookexperimental/triton/tree/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx)),
where the compiler still allocates registers and schedules instructions. The
kernels ship in `tlx.ops.flash_attn` and as an opt-in PyTorch backend.

All numbers are our own measurements of the backward call on MI350X, against
baselines pinned to the commits named with each result; they are kernel
benchmarks, not end-to-end training throughput.

## TL;DR

- **Noncausal D128: ahead of HipKittens on every shape.** 1.027–1.114× faster
  on HipKittens' GQA benchmark series and the matching MHA shapes, geometric
  mean 1.065× over ten shapes, up to 977.5 TFLOP/s ([#3993](https://github.com/facebookexperimental/triton/pull/3993)).
- **Causal D128: on par with or ahead of AITER assembly.** Geometric mean
  1.031× over the fastest of four AITER `fmha_v3_bwd` configurations per shape.
  GQA is 1.028–1.149× faster; MHA at 2K–8K tokens is at parity
  ([#4341](https://github.com/facebookexperimental/triton/pull/4341)).
- **Beyond dense D128.** D64 causal MHA runs 1.20–1.34× faster than the faster
  of AITER CK and assembly ([#3635](https://github.com/facebookexperimental/triton/pull/3635)),
  packed variable-length D128 wins 12 of 12 workloads against AITER
  ([#3605](https://github.com/facebookexperimental/triton/pull/3605)), and an
  MXFP8 backward runs 1.11× faster than AITER's BF16 kernel at lower precision
  ([#3892](https://github.com/facebookexperimental/triton/pull/3892)).
- **Most of the gain came from cooperating with the compiler.** The largest
  single fixes were removing constraints that made LLVM wait early or spill, not
  adding more hand scheduling.

## Why the backward pass is the hard half

The forward pass of attention is two matrix products per tile, `S = QKᵀ` and
`O = PV`. The backward pass recomputes `S` and `P` from the saved log-sum-exp
(LSE) and then needs four more:

```text
P  = exp(S * scale - LSE)       dV += Pᵀ · dO
dP = dO · Vᵀ                    dS  = P ∘ (dP - Δ),  Δ = rowsum(O ∘ dO)
dK += dSᵀ · Q                   dQ += dS · K
```

That is five GEMMs per tile, and they reduce in two directions: `dK` and `dV`
sum over query rows, while `dQ` sums over key rows. A workgroup can own one
direction and keep it in registers; the other has to go through atomics or a
second pass. A split design that runs `dQ` as a separate kernel recomputes `S`
and `dP` there, which is seven GEMMs instead of five, 40% more arithmetic.

On MI350X, a compute unit (CU) gives each lane of a wave up to 512 registers
(256 architectural VGPRs and 256 accumulation AGPRs) when it runs one wave per
SIMD, and 160 KiB of LDS. The fastest D128 backward kernels all choose that
occupancy of one: the accumulators for a 256×128 `dK` and `dV` tile do not fit
otherwise. With no other wave to switch to, every LDS and memory latency must
be hidden by independent work in the same instruction stream.

A few AMD terms recur below. *VGPRs* are the general vector registers and
*AGPRs* the accumulation registers that matrix (MFMA) instructions can read and
write; on gfx950 both come from one 512-entry file per lane. *LDS* is the
on-chip memory shared by a workgroup. `s_waitcnt lgkmcnt(n)` stalls a wave until
at most *n* of its LDS (and scalar memory) operations are still in flight, so
`lgkmcnt(0)` waits for all of them. *Occupancy* is the number of waves resident
per SIMD.

## The baselines

**AITER `fmha_v3_bwd`** is AMD's hand-written gfx950 assembly, and it is what
PyTorch's ROCm flash-attention backward launched in our tests with the CK
backend selected ([#3899](https://github.com/facebookexperimental/triton/pull/3899)).
From our reading of its MIT-licensed D128 code objects, each kernel uses all
512 registers and 160 KiB of LDS with four waves per workgroup, and each loop iteration issues
192 16×16×32 and 64 32×32×16 MFMAs with no MFMA issued directly after another
and no full `lgkmcnt(0)` LDS wait. `dK` and `dV` accumulate in AGPRs.

**[HipKittens](https://github.com/HazyResearch/HipKittens)** is a C++ tile
library for AMD GPUs. Its CDNA4 attention backward fully unrolls the loop body,
keeps `dV` in VGPRs and `dK` in AGPRs by explicit register ranges, and
hand-tunes every LDS wait depth. On the ten noncausal shapes used below,
HipKittens was 1.14–1.40× faster than AITER's assembly in our earlier
measurements ([#2709](https://github.com/facebookexperimental/triton/pull/2709)),
which makes it the noncausal yardstick.

## TLX in brief

TLX extends Triton's Python DSL with primitives for the hardware details that
Triton's block-level model hides. In Meta's words, "Triton answers what
computation should be performed, while TLX answers how that computation should
be orchestrated."¹ It is best known for its execution model, Multiple
Instructions, Multiple Warps (MIMW), in which cooperating warp or wave groups
take different roles.

This kernel uses a different side of TLX. Its four waves all run the same code;
the control comes from LDS buffers with explicit padded layouts, asynchronous
global-to-LDS copies, slices of register tiles, and controls added for CDNA3
and CDNA4 over how MFMA chains are formed and which register class holds their
accumulators. The kernel stays a Python function: MLIR lowers it, and LLVM's
AMDGPU backend does register allocation, instruction scheduling and hazard
handling. The kernel source has no assembly and no physical register numbers,
and there is no attention-specific compiler pass. (The compiler does emit empty
inline-assembly markers to hold register classes; see
[below](#native-mfma-and-the-pin-that-moved-the-wait).)

TLX ships in FBTriton, Meta's fork of Triton, and also as the standalone
`triton-utlx` plugin for upstream Triton. The kernels in this article are part
of FBTriton's `tlx.ops` library.

## The kernel: one owner per KV tile

The fastest kernel adopts HipKittens' ownership. A workgroup of four waves owns
one batch, one KV head and 256 key rows. It walks every query tile of every
query head that shares the KV head, so for grouped-query attention (GQA) with
eight query heads per KV head, `dK` and `dV` accumulate over all eight heads in
FP32 registers and are stored once with no reduction. Partial `dQ` tiles go to
memory with packed BF16 buffer atomics. Three launches make one noncausal
backward call: a preprocess kernel computes `Δ` and a base-2 LSE and clears the `dQ`
buffer, the main kernel does all five GEMMs, and a conversion kernel writes
`dQ` in the output layout.

### Delaying dQ by one phase

Within one query phase, `dQ` depends on `dS`, which is the last value computed;
issuing it right away would stall the wave. The kernel instead consumes `dS`
one phase late (Figure 1). Phase *i* computes the scores, `P`, `dP` and `dS(i)`,
updates `dV` and `dK` with phase *i*'s values, and computes `dQ(i-1)` from the
`dS` that phase *i-1* left in LDS. Two LDS slots for `dS` alternate roles each
phase, and a drain step after the loop finishes the last `dQ`. The point is the
middle row of Figure 1: the `dK(i)` and `dQ(i-1)` MFMA chains are independent,
so their instructions can be interleaved in one wave and cover each other's
latency ([#2709](https://github.com/facebookexperimental/triton/pull/2709)).

![Three query phases of one KV-owner workgroup. In each phase the front computes dS and writes it to one of two LDS slots; dV and dK update in registers; and dQ for the previous phase reads the other slot.](figures/delayed-dq.svg)

*Figure 1. The delayed-`dQ` schedule. `dS(j)` lives in LDS slot `j mod 2`.*

In pseudo-code, one workgroup does the following. The listing is simplified:
it omits scaling, masking and the overlap of loads with compute.

```text
Listing 1. One KV-owner workgroup (noncausal D128).

load K, V rows [n0, n0+256) into LDS once
dK = dV = 0                                   # FP32, held in registers
for each query head h that shares this KV head:
    for each query tile i (16 or 32 rows):
        load Q(i), dO(i), LSE(i), Δ(i)        # async, one tile ahead
        S  = Q(i) Kᵀ;   P = exp2(S - LSE(i))
        dV += Pᵀ dO(i)
        dP = dO(i) Vᵀ;  dS(i) = P ∘ (dP - Δ(i))
        write dS(i) to LDS slot i mod 2
        dK += dS(i)ᵀ Q(i)          ┐ one instruction stream:
        dQ(i-1) = dS(i-1) K        ┘ MFMAs of the two chains alternate
        atomically add dQ(i-1) to global memory (packed BF16)
finish the last dQ; store dK and dV once
```

### Native fragments with explicit lifetimes

In plain Triton, each of the five products would be a `tl.dot`, and the
compiler would decide how to split it into MFMA instructions, where its
accumulator lives and in what order the instructions issue. Listing 1 needs
three things `tl.dot` cannot say: that the MFMAs of `dQ(i-1)` belong between
those of `dK(i)`; that `dK` and `dV` stay in specific register classes across
the whole loop; and which LDS slot each phase reads. TLX expresses each one in
the kernel. The kernel splits `dK` into eight 128×32 fragments and updates each with
`tlx.amd_scheduled_mfma`, loading the next `dS` band for `dQ` between the
updates:

```python
c00 = tlx.amd_scheduled_mfma(lhs0, rhs0, c00, accumulator_role="persistent")
c10 = tlx.amd_scheduled_mfma(lhs1, rhs0, c10, accumulator_role="persistent")
ds0 = tlx.local_load(tlx.local_slice(prev_ds, [0, 0], [16, 32]),
                     layout=DS_MD_LAYOUT, relaxed=True)
c01 = tlx.amd_scheduled_mfma(lhs0, rhs1, c01, accumulator_role="persistent")
c11 = tlx.amd_scheduled_mfma(lhs1, rhs1, c11, accumulator_role="persistent")
ds2 = tlx.local_load(tlx.local_slice(prev_ds, [0, 64], [16, 32]),
                     layout=DS_MD_LAYOUT, relaxed=True)
# ... four more dK fragments, then the dQ chains consume ds0..ds7
```

Each call keeps one SSA chain per native output fragment and emits its updates
K-major, so consecutive MFMAs go to different accumulators. A
`"persistent"` accumulator is carried across loop iterations in one register
class: AGPRs by default, which is where the D128 kernel keeps `dK`, while its
`dV` fragments pass `accumulator_register_class="vgpr"`. This is the same split
as HipKittens, but stated as a class, not a register number; LLVM still picks the
registers and the final instruction order
([#2843](https://github.com/facebookexperimental/triton/pull/2843),
[#3468](https://github.com/facebookexperimental/triton/pull/3468)). The class
is a per-kernel choice: the D64 kernel keeps `dV` in AGPRs and `dK` in VGPRs,
and [#3635](https://github.com/facebookexperimental/triton/pull/3635) exposes
such choices as tunable kernel parameters.

When this design first landed it reached 91.0–100.4% of HipKittens on the
noncausal series. Both kernels issued the same MFMAs without spills; the TLX
kernel spent 2.42× as many wave-cycles waiting to issue instructions and 2.35×
as many waiting to issue LDS operations
([#2709](https://github.com/facebookexperimental/triton/pull/2709)). Closing
that gap was mostly a matter of finding what kept the compiler from
scheduling well.

## Working with the compiler

### Native MFMA, and the pin that moved the wait

The first scheduled-MFMA lowering emitted persistent chains as inline assembly,
which LLVM cannot schedule around or check for hazards.
[#3843](https://github.com/facebookexperimental/triton/pull/3843) switched to
native ROCDL intrinsics, keeping an empty inline-assembly "pin" on each operand
to hold its register class. The dense D128 backward slowed down, and
[#3993](https://github.com/facebookexperimental/triton/pull/3993) found why: a
pin consumes its operand, so LLVM scheduled it right after the operand's LDS
load, and the wait-count pass then placed the load's wait, often a full
`lgkmcnt(0)`, at the pin instead of at the MFMA. In thread traces
(rocprofv3 ATT) of the 2K-token GQA shape this cost 1.26M wait cycles, 4.5% of
wave latency.

The fix is a one-argument change, `resident_operand="unconstrained"`, which
keeps the persistent accumulator in its class but leaves the MFMA inputs
unpinned. It is opt-in because unpinning everywhere cost the 32-row-tile
kernels 1–2%: there the pins acted as useful scheduling anchors. With unpinned
inputs, a 16-row query tile with braided `dK` fragments became faster than the
32-row tile on all MHA shapes and on GQA at 8K and 16K.

The effect is visible in the generated code. Listing 2 is from the main loop of
the GQA 8K kernel compiled with the operand pins put back; the two LDS reads
are followed by a full wait and then the empty pin, ahead of an MFMA that uses
neither result:

```text
Listing 2. Pinned dK inputs (GQA, N = 8K): the wait lands at the pin.

    ds_read_b64_tr_b16 v[172:173], v163
    ds_read_b64_tr_b16 v[174:175], v163 offset:512
    s_waitcnt lgkmcnt(0)               ; wait for every outstanding LDS read
    ;;#ASMSTART                        ; empty register-class pin
    ;;#ASMEND
    v_mfma_f32_16x16x32_bf16 v[14:17], v[196:199], v[212:215], v[188:191]
```

Counting full LDS waits in the main loop body of the same kernels, built from
the same compiler with only the pins changed:

| Kernel (noncausal) | Full `lgkmcnt(0)` waits per loop iteration, pinned | Unpinned |
|---|---:|---:|
| MHA, N = 4K | 21 | 16 |
| GQA, N = 8K | 18 | 10 |

Both loops issue 256 MFMAs per iteration; only the placement of the waits
differs.

### Keep read-only LDS read-only

`K` is loaded to LDS once per workgroup and never written again, so LLVM can
rematerialize `K` reads in the loop instead of keeping them in registers. Any
later write to that buffer removes the guarantee, even one in the epilogue
after the loop. While developing #3993, staging the `dK`/`dV` output through
`K`'s LDS took the main loop from 8 to more than 150 spilled VGPRs and cost 16%.
#3993 stages the epilogue through the `Q`/`dO` buffers instead, which the loop
already rewrites, and gets 16-byte row stores without touching the loop.

### Score and dP behind one boundary

#3993 also computes the base-2 LSE in the preprocess kernel, which removed a
register pin on the freshly loaded LSE, and joins the score and `dP` products
behind one register boundary so that the scaling step waits once rather than
twice.

### The LLVM version is part of the kernel

At occupancy one there is no slack, so compiler updates move these kernels.
When the repository's LLVM gained MFMA anti-dependency hints
([llvm#218075](https://github.com/llvm/llvm-project/pull/218075)), the causal
MHA 4K and 16K kernels spilled 11 and 7 VGPRs and MHA 4K slowed by 10%; #4341
disables the hints for those two specializations only. Later compiler changes
needed the same care: [#5027](https://github.com/facebookexperimental/triton/pull/5027)
turns off LLVM's register-pressure trackers for the D64 fused kernel, which
recovers 476–481 → 543–544 TFLOP/s on a 4K-token shape, and
[#5130](https://github.com/facebookexperimental/triton/pull/5130) restores the
scratch-free causal MHA 16K kernel. The test suites check spill and scratch
counts, not only timing.

## Causal attention: balance first, then tune

With a causal mask, a KV tile near the end of the sequence has few valid query
tiles and one near the start has many. Each KV-owner workgroup therefore starts
at its first query tile that can attend to it, skips the mask on fully valid
fragments, and applies it on diagonal fragments after scaling and LSE
subtraction ([#2798](https://github.com/facebookexperimental/triton/pull/2798)).
[#4341](https://github.com/facebookexperimental/triton/pull/4341) then
brought #3993's persistent accumulators to the causal kernels and balanced the
work: one program processes KV tile `p` and tile `tiles - 1 - p`, so programs
do about the same amount of work (AITER's causal kernels use the same idea).
Each contribution measured alone, not additive:

| Change in #4341 | Gain |
|---|---|
| Balanced KV-tile pairing | 8.2% MHA 1K, 12.6% GQA 1K |
| GQA scheduling | 3.9% |
| BF16 partial sums | 4.1% GQA 2K |
| Short-MHA tuning | 3.7% / 3.8% |
| Diagonal pruning | 0.6–2.9% MHA, 0.5–4.2% GQA |
| Unpinned `dK` inputs | 1.4% MHA 8K, ~0% GQA 2K |

Together they made the causal kernels 1.164–1.171× faster (geometric mean on
two GPUs) than before the change.

## Results

### Noncausal D128 against HipKittens

On HipKittens' GQA benchmark series and the matching MHA shapes, BF16 with
128-wide heads, the TLX kernel is faster on all ten shapes (Figure 2). The margin is largest at 1K tokens, where
it reaches 1.114× for MHA, and narrowest for MHA at 8K tokens, 1.027×. The peak,
977.5 TFLOP/s for GQA at 16K tokens, is about 42% of the MI350X's 2.3 PFLOPs
peak dense BF16 matrix throughput.²

![Grouped bars of TFLOP/s by sequence length for GQA and MHA, TLX in blue and HipKittens in orange, with the TLX speedup above each pair.](figures/noncausal-vs-hipkittens.svg)

*Figure 2. Noncausal BF16 D128 backward on MI350X: TLX against HipKittens
`be1c918`. GQA is batch 16 (15 at 16K) with 64 query and 8 KV heads; MHA is
batch 16 with 16 heads. TFLOP/s counts `10·B·Hq·N²·D`. Timing covers
preprocess, main kernel and `dQ` conversion; both providers' values come from
the same paired round. Method in
[System configuration](#system-configuration).
Source: [#3993](https://github.com/facebookexperimental/triton/pull/3993).*

### Causal D128 against AITER

For causal attention we compare against AITER `fmha_v3_bwd`, taking for each
shape the fastest of its four configurations (BHSD or BSHD layout, BF16 or FP32
`dQ` atomics). TLX is faster on every GQA shape and on MHA at 1K and 16K tokens;
MHA at 2K–8K is within 1% either way on both GPUs measured (Figure 3).

![Speedup of TLX over AITER for causal attention at each sequence length, GQA on the left between 1.028 and 1.149, MHA on the right between 0.995 and 1.031.](figures/causal-vs-aiter.svg)

*Figure 3. Causal BF16 D128 backward on MI350X: speedup of TLX over AITER
`fmha_v3_bwd` (`b1cdc19e`), median of 14 paired rounds; values above 1 mean TLX
is faster. Same shapes as Figure 2. On a second GPU the per-shape values range
from 0.991× to 1.143× and the geometric mean is again 1.031×. Absolute times in
the table below. Source:
[#4341](https://github.com/facebookexperimental/triton/pull/4341).*

TFLOP/s for causal shapes counts `5·B·Hq·N²·D`, half the noncausal count.

| Shape | N | TLX ms | TLX TFLOP/s | AITER ms (config) | TLX speedup |
|---|---:|---:|---:|---|---:|
| MHA | 1K | 0.3683 | 466 | 0.3791 (BSHD, BF16) | 1.031× |
| MHA | 2K | 1.1554 | 595 | 1.1530 (BSHD, BF16) | 0.998× |
| MHA | 4K | 3.8500 | 714 | 3.8443 (BSHD, BF16) | 0.995× |
| MHA | 8K | 13.9304 | 789 | 13.8944 (BSHD, BF16) | 1.001× |
| MHA | 16K | 52.8356 | 832 | 53.7651 (BSHD, BF16) | 1.019× |
| GQA | 1K | 1.4275 | 481 | 1.6401 (BSHD, BF16) | 1.149× |
| GQA | 2K | 4.5874 | 599 | 4.7470 (BSHD, BF16) | 1.036× |
| GQA | 4K | 15.5533 | 707 | 15.9826 (BSHD, BF16) | 1.029× |
| GQA | 8K | 56.5804 | 777 | 58.2475 (BHSD, BF16) | 1.030× |
| GQA | 16K | 200.2881 | 823 | 206.0343 (BHSD, BF16) | 1.028× |

*Table 1. Causal results behind Figure 3 (first GPU). AITER's fastest
configuration is shown for each shape.*

### From first port to today

Figure 4 puts the first landed kernel next to today's on the same shapes, in
absolute throughput. Noncausal kernels gained 1.12–1.20× and causal kernels
1.10–1.37×. In every panel the first version sits below today's baseline,
which today's kernel matches or passes.

![Four panels of TFLOP/s by sequence length: noncausal GQA and MHA with the August and October TLX kernels and HipKittens, and causal GQA and MHA with the August and November TLX kernels and AITER.](figures/progression.svg)

*Figure 4. TLX attention backward throughput on MI350X at its first landed
version (light blue) and today (blue), against the baseline measured with
today's kernel (orange, dashed). Shapes as in Figures 2 and 3. The four
campaigns used different harnesses (see each PR), so the gains are
indicative rather than paired measurements. Sources:
[#2709](https://github.com/facebookexperimental/triton/pull/2709),
[#2798](https://github.com/facebookexperimental/triton/pull/2798),
[#3993](https://github.com/facebookexperimental/triton/pull/3993),
[#4341](https://github.com/facebookexperimental/triton/pull/4341).*

### Accuracy

Speed comparisons use AITER's BF16 `dQ` atomics, its fastest mode, and the TLX
dense kernels also add `dQ` in BF16, so the two trade the same precision. Table
2 checks that against an FP32 reference computed from the same BF16 inputs.

| Shape (B = 2) | TLX dQ / dK / dV | AITER, BF16 atomics | AITER, FP32 atomics |
|---|---|---|---|
| GQA 64/8, N = 2K | 0.0044 / 0.0024 / 0.0024 | 0.0044 / 0.0029 / 0.0029 | 0.0024 / 0.0029 / 0.0029 |
| GQA 64/8, N = 2K, causal | 0.0029 / 0.0024 / 0.0023 | 0.0030 / 0.0029 / 0.0028 | 0.0024 / 0.0029 / 0.0028 |
| MHA 16, N = 4K | 0.0056 / 0.0024 / 0.0023 | 0.0056 / 0.0024 / 0.0023 | 0.0024 / 0.0024 / 0.0023 |
| MHA 16, N = 4K, causal | 0.0033 / 0.0024 / 0.0023 | 0.0033 / 0.0024 / 0.0023 | 0.0024 / 0.0024 / 0.0023 |

*Table 2. Relative RMS error of each gradient against FP32. TLX matches AITER's
BF16-atomic mode on `dQ` and is slightly more accurate on GQA `dK` and `dV`,
which it accumulates across all query heads in FP32 registers before a single
store. AITER's FP32-atomic mode brings `dQ` error down to about 0.0024, at a cost in
speed.
Measured with TLX at `15dbcacaf` and AITER `b1cdc19e`; the script is in
`bench/acc.py`.*

### Where assembly still leads

Table 3 sets the causal MHA 4K kernel from #4341 beside AITER's D128 kernels.
Both fill the register file at occupancy one and issue 256 MFMAs per loop
iteration. The difference is in the waits: AITER's loop never waits for all
outstanding LDS reads, while the TLX loop still does so 12 times per iteration.
That is the clearest remaining target, and the reason causal MHA is at parity
rather than ahead.

| Per kernel | TLX, causal MHA 4K | AITER `fmha_v3_bwd` D128 |
|---|---:|---:|
| Registers per lane (VGPR + AGPR) | 508 (256 + 252) | 512 |
| LDS per workgroup | 150.3 KiB | 160 KiB |
| Waves per workgroup / occupancy | 4 / 1 | 4 / 1 |
| Spilled registers | 0 | 0 |
| MFMAs per loop iteration | 256 | 256 |
| Full `lgkmcnt(0)` waits per loop iteration | 12 | 0 |

*Table 3. Static statistics of the compiled kernels. TLX: the #4341 build;
AITER: our reading of the `b1cdc19e` code objects. The kernels tile the loop
differently, so the per-iteration rows compare schedules, not work.*

### Other variants

The same building blocks cover the other configurations that training jobs
use. Each row is its own campaign, against the baseline named in it:

| Variant | Baseline | Result | Source |
|---|---|---|---|
| Dense D128, 7 MHA/GQA configs, before #3993/#4341 | PyTorch SDPA backward, CK backend selected (launches AITER assembly), eager | 1.092–1.216× | [#3899](https://github.com/facebookexperimental/triton/pull/3899) |
| D64 causal MHA, 5 shapes | Faster of AITER CK and assembly | 1.20–1.34×, geomean 1.284× | [#3635](https://github.com/facebookexperimental/triton/pull/3635) |
| Packed variable-length D128, noncausal, 12 workloads | Faster AITER `dQ` atomic mode | 12/12 wins, geomean 1.212× (MHA 1.061×, GQA 1.332×) | [#3605](https://github.com/facebookexperimental/triton/pull/3605) |
| MXFP8 (E4M3 with E8M0 scales), 8 shapes, HIP-graph replay | AITER BF16 assembly | 8/8 wins, geomean 1.112×, at lower precision | [#3892](https://github.com/facebookexperimental/triton/pull/3892) |

Two of the twelve variable-length wins, the long-sequence GQA rows, are 0.4% and
0.6% from one run, so we count them as parity. The MXFP8 kernel trades accuracy
for speed: its relative RMS error is 0.0791, against 0.0073 for AITER's BF16
kernel.

## What we have not shown yet

- **Causal MHA at 2K–8K tokens is at parity with AITER**, not ahead.
- **No direct noncausal comparison with AITER for the current kernel.** In the
  campaign of [#2709](https://github.com/facebookexperimental/triton/pull/2709),
  HipKittens was 1.14–1.40× faster than AITER on these ten shapes, which suggests
  the current kernel is ahead, but we have not rerun AITER against it.
- **No causal comparison with HipKittens after #4341.**
- **Noncausal D64 at 16K tokens:** CK was about 10% faster than the TLX kernel
  in the last comparison we published
  ([#2843](https://github.com/facebookexperimental/triton/pull/2843)).

Baselines need the same care as kernels. An early variable-length comparison
ran AITER with `zero_tensors=True`, which is not its production default; rerun
with `zero_tensors=False`, AITER was 1.215× faster than the TLX kernel of that
time, and we posted
[the correction](https://github.com/facebookexperimental/triton/pull/3411#issuecomment-5626555093).
The variable-length results above come from the later kernel in #3605, measured
against AITER's defaults and its faster atomic mode.

## Try it

The kernels need an FBTriton build at commit
[`7d363b2`](https://github.com/facebookexperimental/triton/commit/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4) or
later; the current `fbtriton` release on PyPI predates them. Build instructions
are in the repository README. `tlx.ops.flash_attn` runs forward and backward
through autograd on gfx950:

```python
import torch
from triton.tlx.ops import flash_attn

q, k, v = (torch.randn(16, 64, 4096, 128, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3))
out = flash_attn(q, k, v, causal=True)
out.backward(torch.randn_like(out))
```

To keep PyTorch's own forward and route only validated backward calls to TLX,
activate the `TLX_GFX950_BWD` flash-attention backend; unsupported calls fall
back to the native kernel:

```python
import torch.nn.attention as attention
from triton.tlx import pytorch as tlx_attention

attention.activate_flash_attention_impl(tlx_attention.PROVIDER_NAME)
```

The kernels are in
[`third_party/tlx/ops/kernels/flash_attn/gfx950_bwd.py`](https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn/gfx950_bwd.py)
and its variable-length and MXFP8 siblings.

## Conclusion

The fastest attention backward on MI350 Series GPUs no longer requires
assembly or hand-assigned registers. TLX expresses the ownership,
schedule and register classes that the hand-written kernels use, and leaves the
rest to LLVM. The largest remaining gains came from removing constraints that
got in the compiler's way.

Next we plan to rerun the AITER and HipKittens comparisons on MI355X, close the
causal MHA gap at 2K–8K tokens, and bring the same techniques to the forward
pass. If you train on MI350 Series GPUs, try the backend on your attention
shapes and tell us what you find in the
[repository's issues](https://github.com/facebookexperimental/triton/issues).

## Further reading

- ¹ [How We Built TLX: A Hardware-Native GPU Compiler for Production ML at Scale](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/), Engineering at Meta, and the paper [TLX: Evolvable MIMW GPU Compiler](https://arxiv.org/abs/2605.10905).
- ² [AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html), ROCm documentation: MI350X peak theoretical BF16 matrix throughput 2.3 PFLOPs dense.
- [Optimizing GEMM + Activation on CDNA4 with TLX](https://www.amd.com/en/developer/resources/technical-articles/2026/optimizing-gemm-with-tlx.html), AMD: the companion forward-path article on the same hardware.
- [Triton Plugin Extensions: Enabling TLX and Custom Compiler Passes Out of the Box](https://pytorch.org/blog/triton-plugin-extensions-enabling-tlx-and-custom-compiler-passes-out-of-the-box/), PyTorch.
- [HipKittens](https://github.com/HazyResearch/HipKittens) and [AITER](https://github.com/ROCm/aiter), the baselines.

## Acknowledgements

*To be completed, grouped as in other TLX posts: reviewers of this post; TLX
maintainers who reviewed the pull requests; the HipKittens and AITER authors,
whose kernels set the bar and whose designs this work builds on; and the
contributors of the follow-up changes cited above (#5027, #5130).*

## System configuration

**Configuration Details:** All performance data in this article was measured on
AMD Instinct™ MI350X GPUs (gfx950 / CDNA4, 256 CUs, 1000 W), BF16 inputs unless
stated, one GPU per process, between September and November 2026. Kernels come
from [facebookexperimental/triton](https://github.com/facebookexperimental/triton)
at the commit each pull request landed: #3993 as `05903b1e1`, #4341 as
`6eb3ac6b5`. Correctness of every kernel is checked against a PyTorch reference
in the repository's tests before timing.

**System Configuration:** System model: Giga Computing G893-ZX1-AAX2-AM0. CPU:
2× AMD EPYC™ 9965 192-Core Processor, 2 NUMA nodes. Memory: 3 TiB. GPUs: 8×
AMD Instinct™ MI350X. Host OS: Ubuntu 24.04.3 LTS, Linux 6.8.0-90-generic.
System BIOS: R04_F02. Host GPU driver: amdgpu 6.16.6. ROCm 7.1.1; PyTorch
2.13.0+rocm7.1.

**Figure 2 (#3993).** HipKittens `be1c918`. One fresh process per sample,
alternating TLX/HipKittens order (AB/BA) over three rounds, best round
reported. Each sample is the minimum of five `triton.testing.do_bench`
medians. Buffers are preallocated; allocation and compilation are excluded.

**Figure 3 (#4341).** AITER `b1cdc19e` `fmha_v3_bwd` with
`zero_tensors=False`, fastest of BHSD/BSHD × BF16/FP32 atomics per shape. The
previous TLX kernel, the new one and AITER are interleaved in one process in
alternating order; each sample is the median of five HIP-event windows of at
least 20 ms; seven rounds in each of two fresh processes give 14 paired rounds
per GPU, and the speedup is the median of per-round ratios. Timing covers the
whole `fa_backward` call (initialization, preprocess, backward, reduction,
conversion) and excludes compilation and AITER's layout preparation. Launches
are eager; host enqueue is about 0.13 ms, below the GPU time of every shape.

**Other variants.** Methods are in each PR: #3635 eager GPU events over 72
balanced rounds; #3605 two provider orders × 100 HIP-event samples; #3892
HIP-graph replay of 8 backward calls per sample, 20 samples × 3 processes.

### Full results

Noncausal BF16 D128 backward on MI350X ([#3993](https://github.com/facebookexperimental/triton/pull/3993)),
TFLOP/s counting `10·B·Hq·N²·D`:

| Shape | N | TLX TFLOP/s | HipKittens TFLOP/s | TLX speedup |
|---|---:|---:|---:|---:|
| GQA | 1K | 780.0 | 734.0 | 1.063× |
| GQA | 2K | 887.4 | 817.9 | 1.085× |
| GQA | 4K | 947.5 | 873.2 | 1.085× |
| GQA | 8K | 967.5 | 895.1 | 1.081× |
| GQA | 16K | 977.5 | 906.6 | 1.078× |
| MHA | 1K | 670.7 | 602.2 | 1.114× |
| MHA | 2K | 805.5 | 774.1 | 1.041× |
| MHA | 4K | 887.8 | 854.4 | 1.039× |
| MHA | 8K | 919.6 | 895.3 | 1.027× |
| MHA | 16K | 944.9 | 906.1 | 1.043× |

## Before publication

- Rerun Figures 2 and 3 on MI355X, or keep the MI350X framing and change the
  title to name MI350X.
- Add a current noncausal AITER column and a causal HipKittens column.
- Rerun Figures 2 and 3 on current main before publishing. Compiled at
  `15dbcacaf` (2026-11-30), several main kernels spill: causal MHA 4K went from
  0 spills on the #4341 build to 32, with 15 scratch operations and 552
  `v_accvgpr_mov` in the loop; noncausal GQA 2K spills 343 VGPRs with 74
  scratch operations in the loop (it already spilled on the #4341 build).
  Raw numbers: `data/isa.json`. Readers who build *Try it* will get today's
  code, not the measured one.
- Optional: a rocprofv3 ATT timeline of one loop iteration, pinned and
  unpinned, to go with Listing 2.
- Confirm the System Configuration block matches the host and software at the
  measurement dates (it was read from the host when this draft was written),
  and record the GPU clock and exclusivity checks.
- Point *Try it* at an `fbtriton` release that contains #4341 once one exists.
- Add the byline.
- The LDS-staging spill numbers (8 → 150+ VGPRs, −16%) are a development
  measurement for #3993 and are not in the PR body; publish them or drop them.
- Fill in acknowledgements; check that naming HipKittens and AITER results is
  acceptable for the venue.
