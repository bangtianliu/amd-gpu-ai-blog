# State-of-the-Art FlashAttention Backward on AMD Instinct MI350X GPUs with TLX

> **Draft.** All measurements are on AMD Instinct MI350X (gfx950, 1000 W).
> `data/results.json` maps every number to the public pull request it comes
> from, and `bench/` holds the scripts that produced the rest. Open items are under
> [Before publication](#before-publication).

*By [authors to be added]*

Code: [`gfx950_bwd.py`](https://github.com/facebookexperimental/triton/blob/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4/third_party/tlx/ops/kernels/flash_attn/gfx950_bwd.py)
in [FBTriton](https://github.com/facebookexperimental/triton), Meta's Triton fork.

TLX now has the fastest FlashAttention backward we know of on AMD Instinct
MI350X. On the standard BF16 head-dimension-128 benchmark series it is faster
than every other kernel we measured, or tied with the best of them, and it
peaks at 977.5 TFLOP/s, about 42% of the GPU's dense BF16 peak. Until now the
state of the art on this GPU was written by hand: AITER's `fmha_v3_bwd` in
assembly, and HipKittens with physical registers assigned in C++ templates.
Ours is written in Python with Triton Low-Level Extensions (TLX), and LLVM
still allocates its registers and schedules its instructions.

| Workload, BF16 D128 unless noted | TLX TFLOP/s | Fastest other kernel we measured | Its TFLOP/s | TLX speedup |
|---|---:|---|---:|---:|
| Noncausal GQA, N = 1K–16K | 780–977.5 | HipKittens | 734–906.6 | 1.063–1.085× |
| Noncausal MHA, N = 1K–16K | 670.7–944.9 | HipKittens | 602.2–906.1 | 1.027–1.114× |
| Causal GQA, N = 1K–16K | 481–823 | AITER `fmha_v3_bwd` (assembly) | 419–800 | 1.028–1.149× |
| Causal MHA, N = 1K–16K | 466–832 | AITER `fmha_v3_bwd` (assembly) | 453–818 | 0.995–1.031×, parity at 2K–8K |
| Causal MHA, D64, N = 16K–32K, 5 shapes | 462–517 | AITER assembly or CK, faster per shape | 348–405 | 1.20–1.34× |
| Packed variable-length MHA, 5 workloads | 295.7–368.4 | AITER assembly, BF16 atomics | 271.5–359.3 | 1.025–1.100× |
| Packed variable-length GQA, 12/4 heads, 5 workloads | 310.7–346.5 | AITER assembly, BF16 atomics | 183.2–256.2 | 1.35–1.70× |
| Packed variable-length GQA, long sequences, 2 workloads | 775.5–786.8 | AITER assembly, BF16 atomics | 772.1–781.9 | 1.004–1.006×, parity |

*State of the art on MI350X. Each row is one benchmark series on one GPU,
against the fastest other kernel measured with it. On the noncausal series
that is HipKittens, which in our measurements was 1.14–1.40× faster than
AITER's assembly. On the causal series it is AITER's assembly, at its fastest
of four configurations; HipKittens' causal kernel has not been rerun against
the November TLX kernels.
Throughput counts `10·B·Hq·N²·D` floating-point operations for noncausal and
half that for causal; variable-length rows count the five backward products
over the valid query-key pairs, as their source pull request does, and AITER's
TFLOP/s is derived from its measured time on the same work. Details follow in [Results at a glance](#results-at-a-glance)
and [Other variants](#other-variants).*

**The thesis of this post: a compiler-scheduled kernel can match hand-scheduled
assembly if the programmer controls the few decisions that matter and stays
out of the compiler's way on the rest.** The largest single fix was not a new
schedule. It was removing an empty instruction that made the compiler wait
too early.

## TL;DR

- **State of the art on MI350X.** Noncausal: faster than HipKittens on all ten
  shapes, geometric mean 1.065×. Causal: geometric mean 1.031× over AITER's
  assembly on each of two GPUs, faster on every GQA shape and at parity for MHA
  at 2K–8K tokens.
- **How.** HipKittens-style ownership of KV tiles, `dQ` delayed by one step so
  two MFMA chains overlap, explicit MFMA fragments and register classes, and
  removing operand pins that made LLVM wait for LDS too early.
- **Same accuracy as AITER's fastest mode.** Gradient errors against an FP32
  reference match AITER with BF16 `dQ` atomics on every shape we checked.
- **Tuned for exact shapes.** The fastest routes are specialized for the
  benchmark shapes above; other shapes run general TLX kernels or PyTorch's
  own. See [Shape coverage](#shape-coverage-and-limitations).

## Results at a glance

![Grouped bars of TFLOP/s by sequence length for GQA and MHA, TLX in blue and HipKittens in orange, with the TLX speedup above each pair.](figures/noncausal-vs-hipkittens.svg)

*Figure 1. Noncausal BF16 D128 backward on MI350X: TLX against HipKittens
`be1c918`. GQA is batch 16 (15 at 16K) with 64 query and 8 KV heads; MHA is
batch 16 with 16 heads. TFLOP/s counts `10·B·Hq·N²·D`. Each value is from
the best of three paired AB/BA rounds, and both providers' values come from
the same round. Kernel of October 2026.*

For causal attention the yardstick is AITER, taking for each shape the fastest
of its four configurations (BHSD or BSHD layout, BF16 or FP32 `dQ` atomics);
BF16 atomics won on every shape. TLX is faster on every GQA shape and on MHA at
1K and 16K tokens. MHA at 2K–8K is within 1% either way, and its per-round
ranges in Table 1 straddle 1.0.

![Speedup of TLX over AITER for causal attention at each sequence length, GQA on the left between 1.028 and 1.149, MHA on the right between 0.995 and 1.031.](figures/causal-vs-aiter.svg)

*Figure 2. Causal BF16 D128 backward on MI350X: speedup of TLX over AITER
`fmha_v3_bwd` (`b1cdc19e`), median of 14 paired rounds; above 1 means TLX is
faster. Same shapes as Figure 1. Kernel of November 2026; raw data in
`data/pr4341-timing/`.*

| Shape | N | TLX ms | TLX TFLOP/s | AITER ms (layout) | TLX speedup [min, max] |
|---|---:|---:|---:|---|---:|
| MHA | 1K | 0.3683 | 466 | 0.3791 (BSHD) | 1.031× [1.025, 1.049] |
| MHA | 2K | 1.1554 | 595 | 1.1530 (BSHD) | 0.998× [0.991, 1.008] |
| MHA | 4K | 3.8500 | 714 | 3.8443 (BSHD) | 0.995× [0.978, 1.011] |
| MHA | 8K | 13.9304 | 789 | 13.8944 (BSHD) | 1.001× [0.994, 1.006] |
| MHA | 16K | 52.8356 | 832 | 53.7651 (BSHD) | 1.019× [1.009, 1.032] |
| GQA | 1K | 1.4275 | 481 | 1.6401 (BSHD) | 1.149× [1.127, 1.167] |
| GQA | 2K | 4.5874 | 599 | 4.7470 (BSHD) | 1.036× [1.027, 1.051] |
| GQA | 4K | 15.5533 | 707 | 15.9826 (BSHD) | 1.029× [1.023, 1.093] |
| GQA | 8K | 56.5804 | 777 | 58.2475 (BHSD) | 1.030× [1.024, 1.035] |
| GQA | 16K | 200.2881 | 823 | 206.0343 (BHSD) | 1.028× [1.024, 1.037] |

*Table 1. Causal results behind Figure 2, first of two GPUs; AITER with BF16
atomics in every row. Times are medians over 14 rounds. The speedup is the
median of per-round ratios, with its range, so it can differ slightly from the
ratio of the median times. TFLOP/s counts `5·B·Hq·N²·D`, half the noncausal
count. On the second GPU the per-shape speedups run from 0.991× to 1.143×,
with the same 1.031× geometric mean; `bench/summarize.py` reproduces both.*

## Why the backward pass is the hard half

The forward pass of attention is two matrix products per tile, `S = QKᵀ` and
`O = PV`. The backward pass recomputes `S` from the saved log-sum-exp (LSE) and
then needs four more products:

```text
P  = exp(S * scale - LSE)       dV += Pᵀ · dO
dP = dO · Vᵀ                    dS  = P ∘ (dP - Δ),  Δ = rowsum(O ∘ dO)
dK += dSᵀ · Q                   dQ += dS · K
```

That is five matrix products per tile, two and a half times the forward pass,
and they reduce in two directions: `dK` and `dV` sum over query rows, `dQ` over
key rows. A workgroup can own one direction and keep it in registers; the other
must go through atomics or a second pass. A split design that computes `dQ` in
a separate kernel recomputes `S` and `dP` there: seven products instead of
five, 40% more arithmetic.

On MI350X, each lane of a wave can use up to 512 registers when only one wave
runs per SIMD, and a compute unit has 160 KiB of LDS, the on-chip memory a
workgroup shares. The registers come in two classes from one file: *VGPRs*,
the general vector registers, and *AGPRs*, which matrix-core (MFMA)
instructions can use for operands and accumulators. The fastest D128 backward
kernels all run one wave per SIMD (*occupancy one*): the FP32 accumulators for
a 256×128 `dK` and `dV` tile alone take 256 registers per lane. With no other
wave to switch to, every LDS and memory latency must be hidden by independent
work in the same instruction stream. A wave waits for its LDS reads with
`s_waitcnt lgkmcnt(n)`, which stalls until at most *n* are still in flight;
`lgkmcnt(0)` waits for all of them.

## The baselines

**AITER `fmha_v3_bwd`** is AMD's hand-written gfx950 assembly, and it is what
PyTorch's ROCm flash-attention backward launched in our tests with the CK
backend selected.
From our reading of its MIT-licensed D128 code objects, each kernel uses all
512 registers and 160 KiB of LDS with four waves per workgroup. Each loop
iteration issues 192 16×16×32 and 64 32×32×16 MFMAs, never two MFMAs back to
back and never a full `lgkmcnt(0)`.

**[HipKittens](https://github.com/HazyResearch/HipKittens)** is a C++ tile
library for AMD GPUs. Its CDNA4 attention backward fully unrolls the loop body,
places `dV` in VGPRs and `dK` in AGPRs by explicit register ranges, and
hand-tunes every LDS wait depth.

## TLX in brief

TLX extends Triton's Python DSL with primitives for the hardware details that
Triton's block-level model hides. In Meta's words, "Triton answers what
computation should be performed, while TLX answers how that computation should
be orchestrated."¹ TLX is best known for its execution model, Multiple
Instructions, Multiple Warps (MIMW), in which cooperating warp or wave groups
take different roles.

This kernel uses a different side of TLX. Its four waves all run the same code.
The control comes from LDS buffers with explicit padded layouts, asynchronous
global-to-LDS copies, slices of register tiles, and controls added for CDNA3
and CDNA4 over how MFMA chains are formed and which register class holds their
accumulators. The kernel stays a Python function: MLIR lowers it, and LLVM's
AMDGPU backend does register allocation, instruction scheduling and hazard
handling. There is no assembly in the kernel source, no physical register
number and no attention-specific compiler pass. TLX ships in FBTriton, which
contains the kernels in this post.

## The kernel: one owner per KV tile

The fastest kernel adopts HipKittens' ownership. A workgroup of four waves owns
one batch, one KV head and 256 key rows, and walks every query tile of every
query head that shares that KV head. `dK` and `dV` accumulate in FP32
registers across all of them. In the noncausal kernels they are stored once,
with no reduction; the causal GQA kernels split each KV head's query heads
over four workgroups for load balance and reduce the four partial results
afterwards. Partial `dQ` tiles go to memory with packed BF16 buffer atomics. A
noncausal call is three launches: a preprocess kernel computes `Δ` and a
base-2 LSE and clears the `dQ` buffer, the main kernel does the five products,
and a conversion kernel writes `dQ` in the output layout.

### Delaying dQ by one step

Once a step has computed `dS`, both remaining products, `dK` and `dQ`, need it,
and `dQ` needs it in a different layout, so it goes through LDS first. With one
wave per SIMD, nothing else would be ready to issue while that round trip
completes. The kernel instead computes `dQ` one step late (Figure 3,
Listing 1): step *t* updates `dK` with `dS(t)` and, in the same stretch of
code, computes `dQ(t-1)` from the `dS(t-1)` that the previous step left in LDS.
The two MFMA chains are independent, so their instructions interleave in one
wave and hide each other's latency. Two LDS slots for `dS` alternate each step.

![Three steps of one KV-owner workgroup. In each step the front computes dS and writes it to one of two LDS slots; dV and dK update in registers; and dQ for the previous step reads the other slot.](figures/delayed-dq.svg)

*Figure 3. The delayed-`dQ` schedule. `dS(j)` lives in LDS slot `j mod 2`.*

```text
Listing 1. One KV-owner workgroup, noncausal D128, simplified
(scaling and the overlap of loads with compute are omitted).

load K, V rows [n0, n0+256) into LDS once
dK = dV = 0                                  # FP32, in registers
for t in 0 .. T-1:       # t walks every (query head, query tile) pair
    load Q(t), dO(t), LSE(t), Δ(t)           # asynchronously, one step ahead
    S = Q(t) Kᵀ;   P = exp2(S - LSE(t))
    dV += Pᵀ dO(t)
    dP = dO(t) Vᵀ;  dS(t) = P ∘ (dP - Δ(t))
    write dS(t) to LDS slot t mod 2
    dK += dS(t)ᵀ Q(t)              ┐ one instruction stream:
    if t > 0: dQ(t-1) = dS(t-1) K  ┘ MFMAs of the two chains alternate
    if t > 0: atomically add dQ(t-1) to global memory (packed BF16)
dQ(T-1) = dS(T-1) K; atomically add it
store dK and dV once
```

### Native fragments with explicit lifetimes

In plain Triton, each of the five products would be a `tl.dot`, and the
compiler would decide how to split it into MFMA instructions, where its
accumulator lives and in what order the instructions issue. Listing 1 needs
three things `tl.dot` cannot say: that the MFMAs of `dQ(t-1)` belong between
those of `dK(t)`; that `dK` and `dV` stay in chosen register classes across the
whole loop; and which LDS slot each step reads. TLX expresses each one. The
kernel splits `dK` into eight 128×32 fragments, updates each with
`tlx.amd_scheduled_mfma`, and loads the `dS` bands for `dQ` between the
updates:

```python
# BM16 dK inputs come straight from LDS; leave their placement to LLVM.
DK_OPERANDS: tl.constexpr = "unconstrained" if query_rows == 16 else None
c00 = tlx.amd_scheduled_mfma(lhs0, rhs0, c00, accumulator_role="persistent",
                             resident_operand=DK_OPERANDS)
c10 = tlx.amd_scheduled_mfma(lhs1, rhs0, c10, accumulator_role="persistent",
                             resident_operand=DK_OPERANDS)
ds0 = tlx.local_load(tlx.local_slice(prev_ds, [0, 0], [query_rows, 32]),
                     layout=DS_MD_LAYOUT, relaxed=True)
c01 = tlx.amd_scheduled_mfma(lhs0, rhs1, c01, accumulator_role="persistent",
                             resident_operand=DK_OPERANDS)
# ... five more dK fragments and a second dS band, then the dQ chains
```

Each call keeps one dependency chain per native output fragment and issues its
updates with the reduction dimension outermost, so consecutive MFMAs go to
different accumulators. A `"persistent"` accumulator is carried across loop
iterations in one register class: AGPRs by default, which is where the D128
kernel keeps `dK`, while its `dV` fragments pass
`accumulator_register_class="vgpr"`. That is HipKittens' split, stated as a
class rather than a register number; LLVM still picks the registers and the
final order. The class
is a per-kernel choice: the D64 kernel keeps `dV` in AGPRs and `dK` in VGPRs.

When this design first landed, in August, it reached 91.0–100.4% of
HipKittens on the noncausal series. At N = 4K both kernels issued the same
MFMAs without spills, but the TLX kernel spent 2.42× as many wave-cycles
waiting to issue instructions and 2.35× as many waiting to issue LDS
operations. Closing that gap was mostly a matter of finding what kept the
compiler from scheduling well.

## Working with the compiler

### The pin that moved the wait

The first scheduled-MFMA lowering emitted persistent chains as inline
assembly, which is opaque to LLVM: it cannot model the instruction's latency
or hazards. In October we switched to native ROCDL intrinsics, keeping an
empty inline-assembly "pin" on each operand to hold its register class. The
dense D128 backward slowed down, and the reason turned out to be the pins: a pin consumes its operand, so LLVM scheduled it right after the
operand's LDS load, and the wait-count pass then placed the load's wait, often
a full `lgkmcnt(0)`, at the pin instead of at the MFMA. On GQA at 2K tokens the
pins in the score and `dP` part of the loop added 1.26M wait cycles, 4.5% of
wave latency; a value pin on the in-loop LSE scaling did the same.

The October rework removed them three ways. It added `resident_operand="unconstrained"`,
which keeps the persistent accumulator in its class but leaves the MFMA inputs
unpinned, and used it for the 16-row (BM16) `dK` updates above. It moved the
base-2 LSE into the preprocess kernel, which removed the LSE pin. And it joined
the score and `dP` products behind one register boundary, so score scaling
waits once. The option is opt-in because removing pins everywhere cost the
32-row kernels 1–2%. With unpinned inputs the BM16 kernel became faster than
the 32-row one on every MHA shape and on GQA at 8K and 16K.

Listing 2 shows the effect in generated code: today's GQA 8K kernel compiled
with its `dK` operand pins put back. Two LDS reads are followed by a full wait
and the empty pin, ahead of an MFMA that uses neither result.

```text
Listing 2. Pinned dK inputs (GQA, N = 8K): the wait lands at the pin.

    ds_read_b64_tr_b16 v[166:167], v32 offset:64
    ds_read_b64_tr_b16 v[168:169], v32 offset:576
    s_waitcnt lgkmcnt(0)               ; wait for every outstanding LDS read
    ;;#ASMSTART                        ; empty register-class pin
    ;;#ASMEND
    v_mfma_f32_16x16x32_bf16 v[12:15], v[182:185], v[198:201], v[178:181]
```

| Noncausal kernel, same compiler | Full `lgkmcnt(0)` per loop iteration, pinned `dK` inputs | Unpinned |
|---|---:|---:|
| MHA, N = 4K | 21 | 16 |
| GQA, N = 8K | 14 | 10 |

*Table 2. Full LDS waits in the main-loop body, counted in the compiled ISA of
the November build with only the `dK` input pins changed (`bench/isa.py`,
`data/isa.json`). Both variants issue the same 256 MFMAs per iteration; the
pins also shift register allocation and spills outside the loop.*

### Keep read-only LDS read-only

`K` is loaded to LDS once per workgroup and never written again, so LLVM can
re-read `K` from LDS inside the loop instead of keeping it in registers. Any
later write to that buffer removes the guarantee, even one in the epilogue
after the loop. Staging the `dK`/`dV` output through `K`'s LDS made the main
loop spill, so the kernel stages the epilogue through the `Q`/`dO` buffers instead,
which the loop already rewrites, and gets 16-byte row stores.

### The LLVM version is part of the kernel

At occupancy one there is no slack, so compiler updates move these kernels.
When the repository's LLVM gained MFMA anti-hints
([llvm#218075](https://github.com/llvm/llvm-project/pull/218075)), the causal
MHA 4K and 16K kernels spilled 11 and 7 VGPRs and MHA 4K slowed by 10%; we
disable the hints for those two kernels only. Later updates needed the same
care: turning off LLVM's register-pressure trackers for the D64 fused kernel
took a 4K-token shape from 476–481 to 543–544 TFLOP/s, and another update
needed a fix to keep the causal MHA 16K kernel free of scratch memory. The test
suite now checks spill and scratch counts for several of these kernels, not
only their results.

## Causal attention: balance first, then tune

With a causal mask, a KV tile near the end of the sequence has few valid query
tiles and one near the start has many. Each KV-owner workgroup therefore starts
at the first query tile that can attend to it, skips the mask on fully valid
fragments, and applies it on diagonal fragments after scaling and LSE
subtraction. The November rework brought the persistent accumulators of the
October kernel to the causal kernels and balanced the work: one program
processes KV tile `p` and tile `tiles - 1 - p`, so programs do about the same
amount of work, as in TLX's persistent forward kernel. Each contribution,
measured alone (they do not add up):

| Change | Gain |
|---|---|
| Balanced KV-tile pairing and buffer reuse | 8.2% MHA 1K, 12.6% GQA 1K |
| GQA scheduling | 3.9% |
| BF16 partial sums | 4.1% GQA 2K |
| Short-MHA tuning | 3.7% / 3.8% |
| Diagonal pruning | 0.6–2.9% MHA, 0.5–4.2% GQA |
| Unpinned `dK` inputs | 1.4% MHA 8K, ~0% GQA 2K |

Together they made the causal kernels 1.171× and 1.164× faster (geometric
means on two GPUs) than before the change.

## Accuracy

The speed comparisons use AITER's BF16 `dQ` atomics, its fastest mode, and the
TLX kernels also add `dQ` in BF16. Table 3 checks both against an FP32
reference computed from the same BF16 inputs, on the benchmark shapes so that
the timed kernels are the ones checked.

| Shape (B = 16) | TLX dQ / dK / dV | AITER, BF16 atomics | AITER, FP32 atomics |
|---|---|---|---|
| GQA, N = 2K | 0.0044 / 0.0023 / 0.0023 | 0.0044 / 0.0029 / 0.0029 | 0.0024 / 0.0029 / 0.0029 |
| GQA, N = 2K, causal | 0.0030 / 0.0030 / 0.0029 | 0.0030 / 0.0029 / 0.0028 | 0.0024 / 0.0029 / 0.0028 |
| GQA, N = 4K, causal | 0.0033 / 0.0029 / 0.0029 | 0.0033 / 0.0029 / 0.0028 | 0.0024 / 0.0029 / 0.0028 |
| MHA, N = 4K | 0.0056 / 0.0023 / 0.0023 | 0.0056 / 0.0023 / 0.0023 | 0.0024 / 0.0023 / 0.0023 |
| MHA, N = 4K, causal | 0.0033 / 0.0024 / 0.0023 | 0.0033 / 0.0024 / 0.0023 | 0.0024 / 0.0024 / 0.0023 |

*Table 3. Relative RMS error of each gradient against FP32 (GQA: 64 query and
8 KV heads; MHA: 16 heads). TLX matches AITER's BF16-atomic mode everywhere.
Noncausal GQA `dK` and `dV` are more accurate in TLX because they stay in FP32
registers across all eight query heads; the causal GQA kernels round their
four partial results to BF16 before the FP32 reduction and land at AITER's
level. AITER's FP32-atomic mode lowers `dQ` error to about 0.0024, at a cost
in speed. TLX at the November build, AITER `b1cdc19e`; `bench/acc.py`,
`data/accuracy.json`.*

## Where assembly still leads

Table 4 sets the November causal kernels beside AITER's D128 kernels. Both
fill the register file at occupancy one, and per loop iteration each wave
issues the same instruction mix: 192 16×16×32 and 64 32×32×16 MFMAs, 5.24
MFLOP. The visible difference is in the waits. AITER's loop never waits for all
outstanding LDS reads; the TLX loops still do so 12 to 16 times per iteration.

| Per kernel | TLX causal MHA 4K | TLX causal GQA 4K | AITER `fmha_v3_bwd` D128 |
|---|---:|---:|---:|
| Registers per lane (VGPR + AGPR) | 508 (256 + 252) | 504 (256 + 248) | 512 |
| LDS per workgroup | 150.3 KiB | 150.3 KiB | 160 KiB |
| Waves per workgroup / occupancy | 4 / 1 | 4 / 1 | 4 / 1 |
| Spilled registers | 0 | 0 | 0 |
| MFMAs per loop iteration | 192 + 64 | 192 + 64 | 192 + 64 |
| Full `lgkmcnt(0)` per loop iteration | 12 | 16 | 0 |

*Table 4. Static statistics of the compiled kernels: TLX from the November build
(`data/isa.json`), AITER from our reading of the `b1cdc19e` code objects.
"192 + 64" counts 16×16×32 and 32×32×16 MFMAs.*

The full waits are the clearest remaining difference in the schedule, but they
do not by themselves explain the results: the GQA kernel waits more often than
the MHA kernel and still beats AITER, while MHA is at parity. Attributing the
remaining stalls needs thread traces, which are our next step.

## From first port to today

Figure 4 puts the first landed kernel next to today's on the same shapes.
Noncausal kernels gained 1.12–1.20× and causal kernels 1.10–1.37×. In every
panel the first version sits below today's baseline, which today's kernel
matches or passes.

![Four panels of TFLOP/s by sequence length: noncausal GQA and MHA with the August and October TLX kernels and HipKittens, and causal GQA and MHA with the August and November TLX kernels and AITER.](figures/progression.svg)

*Figure 4. TLX attention backward on MI350X at its first landed version
(light blue) and today (blue), against the baseline measured alongside today's
kernel (orange, dashed). The four campaigns used different harnesses, and the
baselines changed between them too (AITER's causal MHA 4K time fell from
5.351 ms to 3.844 ms), so the gains are indicative, not paired measurements.
Data: `data/results.json`.*

## Other variants

The same building blocks cover other configurations. Each row is its own
campaign, against the baseline named in it:

| Variant | Baseline | Result |
|---|---|---|
| Dense D128, 7 MHA/GQA configs, with the kernels of early October | PyTorch SDPA backward with the CK backend (runs AITER assembly), eager | 1.092–1.216× |
| D64 causal MHA, 5 shapes with B·H of 4–16 | Faster of AITER CK and AITER assembly with FP32 `dQ` atomics | 1.20–1.34×, geomean 1.284× |
| Packed variable-length D128, noncausal, 12 workloads | Faster AITER `dQ` atomic mode | 10 wins, 2 at parity; geomean 1.212× |
| MXFP8 (E4M3 with E8M0 scales), 8 shapes, HIP-graph replay | AITER BF16 assembly | 8/8 faster, geomean 1.112×, at lower precision |

The MXFP8 kernel trades accuracy for speed: its relative RMS error is 0.0791,
against 0.0073 for AITER's BF16 kernel.

Baselines need the same care as kernels. An early variable-length comparison
ran AITER with `zero_tensors=True`, which is not its production default; with
`zero_tensors=False`, AITER was 1.215× faster than the TLX kernel of that time,
and we posted
[the correction](https://github.com/facebookexperimental/triton/pull/3411#issuecomment-5626555093).
The variable-length row above is a later kernel, measured against
AITER's defaults and its faster atomic mode.

## Shape coverage and limitations

- **The fastest routes are exact-shape specializations.** The kernels behind
  Figures 1 and 2 are selected for the ten (batch, heads, length) tuples of
  each series, plus very small grids; other D128 shapes run general TLX
  kernels that were not tuned for this post. The causal route also requires a
  256-CU GPU. The PyTorch backend admits only the signatures it has validated
  as faster and sends every other call to PyTorch's own kernel.
- **Compiler drift.** The noncausal numbers were measured in October with the
  LLVM the repository pinned then (`a6533ab0`). Compiled with the November
  build, the
  noncausal kernels spill outside the main loop (32 VGPRs for MHA 4K, 145 for
  GQA 8K) and the GQA 2K kernel also inside it; later builds change the counts
  again (`data/isa.json`). We have not re-timed the noncausal series on those
  builds.
- **Causal MHA at 2K–8K tokens is at parity with AITER**, not ahead.
- **No direct noncausal comparison with AITER for the current kernel,** and no
  causal comparison with HipKittens for the November kernels.
- **Noncausal D64 at 16K tokens:** CK was about 10% faster than the TLX kernel
  in our last published comparison, in August.

## Try it

The kernels need an FBTriton build at commit
[`7d363b2`](https://github.com/facebookexperimental/triton/commit/7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4)
or later; the current `fbtriton` release on PyPI predates them. Build
instructions are in the repository README. `tlx.ops.flash_attn` runs forward
and backward through autograd on gfx950; this example uses the causal MHA 4K
benchmark shape, which has a tuned route:

```python
import torch
from triton.tlx.ops import flash_attn

q, k, v = (torch.randn(16, 16, 4096, 128, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3))
out = flash_attn(q, k, v, causal=True)
out.backward(torch.randn_like(out))
```

To keep PyTorch's own forward and route only validated backward calls to TLX,
activate the `TLX_GFX950_BWD` flash-attention backend:

```python
import torch.nn.attention as attention
from triton.tlx import pytorch as tlx_attention

attention.activate_flash_attention_impl(tlx_attention.PROVIDER_NAME)
```

## Conclusion

Hand-written assembly is no longer the only way to the fastest attention
backward on MI350X. TLX let us state the decisions the hand-written kernels
make, such as which wave owns which gradient, which products interleave and
which register class holds each accumulator, and leave the rest to LLVM. Next
we will rerun the comparisons on MI355X and on current compilers, use thread
traces to close the causal MHA gap, and widen the tuned shapes beyond the
benchmark series. If you train on MI350 Series GPUs, tell us which shapes
matter to you in the
[repository's issues](https://github.com/facebookexperimental/triton/issues).

## Further reading

- ¹ [How We Built TLX: A Hardware-Native GPU Compiler for Production ML at Scale](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/), Engineering at Meta, and the paper [TLX: Evolvable MIMW GPU Compiler](https://arxiv.org/abs/2605.10905).
- [AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html), ROCm documentation: MI350X peak theoretical dense BF16 matrix throughput is 2.3 PFLOPs.
- [Optimizing GEMM + Activation on CDNA4 with TLX](https://www.amd.com/en/developer/resources/technical-articles/2026/optimizing-gemm-with-tlx.html), AMD.
- [TLX Block Attention](https://pytorch.org/blog/tlx-block-attention-a-warp-specialized-blackwell-kernel-for-fixed-block-sparse-self-attention/), PyTorch.
- [HipKittens](https://github.com/HazyResearch/HipKittens) and [AITER](https://github.com/ROCm/aiter), the baselines.

## Acknowledgements

*To be completed, grouped as in other TLX posts: reviewers of this post; TLX
maintainers who reviewed the pull requests; the HipKittens and AITER authors,
whose kernels set the bar and whose designs this work builds on; and the
contributors of the compiler follow-up fixes.*

## System configuration

**Configuration Details:** AMD Instinct™ MI350X GPUs (gfx950 / CDNA4, 256 CUs,
1000 W), BF16 inputs unless stated, one GPU per process. Campaigns and their
software:

| Result | Measured | TLX commit | Baseline | Compiler and runtime |
|---|---|---|---|---|
| Figure 1 | Oct 2026 | `05903b1e1` | HipKittens `be1c918` | LLVM `a6533ab0` |
| Figure 2, Table 1 | Oct–Nov 2026 | `6eb3ac6b5` | AITER `b1cdc19e` | PyTorch 2.13.0+rocm7.1 |
| Tables 2–4 | Dec 2026 | `6eb3ac6b5` | AITER `b1cdc19e` | no timing |
| Figure 4, first versions | Aug 2026 | `5f5865cfd`, `78ba749f1` | HipKittens `a288366e`, AITER `8f86aad8`, CK `af7118e` | — |
| D64 row | Sep 2026 | `6d5d569db` | AITER `55d6e42f` | PyTorch 2.12.1+rocm7.1 |
| Variable-length, MXFP8, PyTorch rows | Sep–Oct 2026 | `d22841fca`, `19896be5f`, `f352c9681` | see `data/results.json` | PyTorch 2.13.0+rocm7.1 |

Timing methods: Figure 1 uses a fresh process per sample and the best of three
AB/BA rounds, each sample the minimum of five `triton.testing.do_bench`
medians, with buffers preallocated. Figure 2 interleaves the previous TLX
kernel, the new one and AITER in one process in alternating order, each sample
the median of five HIP-event windows of at least 20 ms, 7 rounds in each of 2
processes per GPU (`bench/bench.py`); it times the whole backward call,
including initialization, preprocess, reduction and conversion, and excludes
compilation and AITER's layout preparation. Correctness against a PyTorch
reference is checked by the repository's tests before timing.

**System Configuration:** System model: Giga Computing G893-ZX1-AAX2-AM0. CPU:
2× AMD EPYC™ 9965 192-Core Processor, 2 NUMA nodes. Memory: 3 TiB. GPUs: 8×
AMD Instinct™ MI350X. Host OS: Ubuntu 24.04.3 LTS, Linux 6.8.0-90-generic.
System BIOS: R04_F02. Host GPU driver: amdgpu 6.16.6. ROCm 7.1.1.

### Full results

Noncausal BF16 D128 backward on MI350X (Figure 1), TFLOP/s counting
`10·B·Hq·N²·D`:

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

Every performance number is from a landed pull request; no timing reruns are
planned for this post. The accuracy and ISA evidence comes from compile-only
and correctness runs.

- Title: keep "MI350X", which is what was measured.
- Confirm the System Configuration block matches the host at each measurement
  date.
- Point *Try it* at an `fbtriton` release that contains the November kernels
  once one exists.
- Add the byline and acknowledgements; check that naming HipKittens and AITER
  results is acceptable for the venue.

Optional follow-ups, not needed for this post: re-timing on current `main`, a
current noncausal AITER and causal HipKittens comparison, MI355X runs, and
rocprofv3 ATT timelines for the causal MHA gap.
