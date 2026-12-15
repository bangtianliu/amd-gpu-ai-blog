# State-of-the-Art FlashAttention Backward on AMD Instinct MI350X GPUs with TLX

*AMD authors: Bangtian Liu, Ivan Butygin, Stanley Winata, Shucai Xiao, Lei Zhang*

*Meta authors: Hongtao Yu, Lei Wang, Zitong Zeng*

Code: [`gfx950_bwd.py`](https://github.com/facebookexperimental/triton/blob/6eb3ac6b5f3f31298ec0596e7dad558f2d79828e/third_party/tlx/ops/kernels/flash_attn/gfx950_bwd.py)
in [FBTriton](https://github.com/facebookexperimental/triton).

On AMD Instinct™ MI350X, TLX's FlashAttention backward is faster than
HipKittens on every noncausal benchmark shape, and its causal kernels match or
beat AITER's hand-written assembly. On the standard BF16 head-dimension-128 benchmark series it peaks at
977.5 TFLOP/s, 42.5% of the GPU's dense BF16 peak. Until now the
state of the art on this GPU was written by hand: AITER's `fmha_v3_bwd` in
assembly, and HipKittens with physical registers assigned in C++ templates.
Ours is written in Python with Triton Low-Level Extensions (TLX), and LLVM
still allocates its registers and schedules its instructions.

**The thesis of this post: a compiler-scheduled kernel can match hand-scheduled
assembly if the programmer controls the few decisions that matter and stays
out of the compiler's way on the rest.** Much of the work was removing
constraints rather than adding them: an empty register-class marker, for
example, can make a wave wait for all of its LDS reads before unrelated work.

| Workload, BF16 D128 unless noted | TLX TFLOP/s | Fastest other kernel we measured | Its TFLOP/s | TLX speedup |
|---|---:|---|---:|---:|
| Noncausal GQA, N = 1K–16K | 780.0–977.5 | HipKittens | 734.0–906.6 | 1.063–1.085× |
| Noncausal MHA, N = 1K–16K | 670.7–944.9 | HipKittens | 602.2–906.1 | 1.027–1.114× |
| Causal GQA, N = 1K–16K | 481–823 | AITER `fmha_v3_bwd` (assembly) | 419–800 | 1.028–1.149× |
| Causal MHA, N = 1K–16K | 466–832 | AITER `fmha_v3_bwd` (assembly) | 453–818 | 0.995–1.031×, parity at 2K–8K |
| Causal MHA, D64, N = 16K–32K, 5 shapes | 462–517 | AITER CK, or assembly with FP32 `dQ` atomics (BF16 atomics not measured), faster per shape | 348–405 | 1.20–1.34× |
| Packed variable-length MHA, noncausal, 5 workloads | 295.7–368.4 | AITER assembly, BF16 atomics | 271.5–359.3 | 1.025–1.100× |
| Packed variable-length GQA, noncausal, 12/4 heads, 5 workloads | 310.7–346.5 | AITER assembly, BF16 atomics | 183.2–256.2 | 1.35–1.70× |
| Packed variable-length GQA, noncausal, long sequences, 2 workloads | 775.5–786.8 | AITER assembly, BF16 atomics | 772.1–781.9 | 1.004–1.006×, parity |

*State of the art on MI350X. Each row is one benchmark series on one GPU,
against the fastest other kernel measured with it: HipKittens on the noncausal
series, and AITER's assembly at its fastest of four configurations on the
causal series. We have not measured HipKittens' causal kernel against the TLX
kernels shown here. The variable-length GQA margin is larger than the MHA one
because the TLX kernel loads each K/V tile once for all query heads that share
it. How each row was counted and timed is in
[System configuration](#system-configuration).*

## TL;DR

- **State of the art on MI350X.** Noncausal: faster than HipKittens on all ten
  shapes, geometric mean 1.065×. Causal: geometric mean 1.031× over AITER's
  assembly on each of two GPUs, faster on every GQA shape and at parity for MHA
  at 2K–8K tokens; HipKittens' causal kernel was not part of this comparison.
- **How.** Each workgroup owns a KV tile; `dQ` is delayed by one step so two
  MFMA chains overlap; MFMA fragments and register classes are stated
  explicitly; operand constraints that forced early LDS waits are removed; the
  main loop is kept free of spills; and causal work is balanced across
  workgroups.
- **Tuned for exact shapes.** The fastest routes are specialized for the
  benchmark shapes above; other shapes run general TLX kernels or PyTorch's
  own. See [Shape coverage](#shape-coverage-and-limitations).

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

![Left: dataflow from Q, K, V, LSE, dO and Delta through S, P, dP and dS to dV, dK and dQ, with the five matrix products highlighted. Right: an attention tile where one key column sums over all queries for dK and dV, and one query row sums over all keys for dQ.](figures/backward-dataflow.svg)

*Figure 1. The backward pass of one attention tile. Five matrix products (blue)
feed three gradients that reduce in opposite directions: `dK` and `dV` down a
key's column, `dQ` along a query's row.*

On MI350X, each lane of a wave can use up to 512 registers when only one wave
runs per SIMD, and a compute unit has 160 KiB of LDS, the on-chip memory a
workgroup shares. The registers come in two classes from one file: *VGPRs*,
the general vector registers, and *AGPRs*, which matrix-core (MFMA)
instructions can use for operands and accumulators. The fastest D128 backward
kernels all run one wave per SIMD (*occupancy one*): the FP32 accumulators for
a 256×128 `dK` and `dV` tile alone take 256 registers per lane (Figure 2). With no other
wave to switch to, every LDS and memory latency must be hidden by independent
work in the same instruction stream. A wave waits for its LDS reads with
`s_waitcnt lgkmcnt(n)`, which stalls until at most *n* are still in flight;
`lgkmcnt(0)` waits for all of them.

![A bar of 512 registers per lane: 128 for dK accumulators in AGPRs, 128 for dV accumulators in VGPRs, and 256 for everything else.](figures/register-budget.svg)

*Figure 2. One lane's 512 registers at one wave per SIMD: 256 AGPRs and 256
VGPRs. A 256×128 FP32 tile of `dK` or `dV`, spread over 4 waves × 64 lanes,
takes 128 registers per lane.*

## The baselines

**AITER `fmha_v3_bwd`** is AMD's hand-written gfx950 assembly, the kernel
PyTorch's ROCm flash-attention backward runs with the CK backend selected. It
uses all 512 registers and 160 KiB of LDS per workgroup, and its loop never
waits for all outstanding LDS reads (see
[How TLX compares with hand-written assembly](#how-tlx-compares-with-hand-written-assembly)).

**[HipKittens](https://github.com/HazyResearch/HipKittens)** is a C++ tile
library for AMD GPUs. Its attention backward fully unrolls the loop and places
`dK` and `dV` in physical register ranges chosen by hand.

## TLX in brief

TLX extends Triton's Python DSL with primitives for the hardware details that
Triton's block-level model hides: where tiles live in LDS and registers, how
data moves between them, and how instructions are grouped and ordered.¹ This kernel's four waves all run the same code; the
control comes from LDS buffers with explicit padded layouts, asynchronous
global-to-LDS copies, slices of register tiles, and AMD-specific controls over
how MFMA chains are formed and which register class holds their accumulators. The kernel stays a Python function: MLIR lowers it, and LLVM's
AMDGPU backend does register allocation, instruction scheduling and hazard
handling. There is no assembly in the kernel source, no physical register
number and no attention-specific compiler pass. TLX ships in FBTriton, which
contains the kernels in this post.

## How we made it fast

Six decisions carry the performance. Three give the kernel its structure:
ownership (1), the delayed `dQ` (2) and causal load balance (6). Three let the
compiler realize that structure: an explicit schedule (3), no forced waits (4)
and no spills (5).

### 1. Own a KV tile and keep its gradients in registers

A workgroup of four waves owns one batch, one KV head and 256 key rows, the
ownership HipKittens also uses. It walks every query tile of every query head
that shares that KV head, so `dK` and `dV` accumulate in FP32 registers across
all of them and need no reduction in the noncausal kernels. Only `dQ` crosses
workgroups: partial `dQ` tiles go to memory with packed BF16 buffer atomics.
Query tiles are 16 or 32 rows, chosen per shape. A noncausal call is three
launches: a preprocess kernel computes `Δ` and a
base-2 LSE and clears the `dQ` buffer, the main kernel does all five products,
and a conversion kernel writes `dQ` in the output layout. Five products instead
of seven, and `K` and `V` are read from memory once per workgroup. Causal GQA
at 2K–16K splits the heads for load balance (§6), so there they are read once
per group of two query heads.

![One KV head's key tiles across the top and the query tiles of its eight query heads down the side; one KV-tile column is highlighted and swept from top to bottom, with arrows to three boxes: K and V tile to LDS once, dK and dV in FP32 registers, dQ partials to global memory with BF16 atomics.](figures/ownership.svg)

*Figure 3. One workgroup owns one KV tile and walks every query tile of every
query head that shares it. Only `dQ` leaves the workgroup before the end.*

### 2. Delay dQ by one step so two MFMA chains overlap

Once a step has computed `dS`, both remaining products, `dK` and `dQ`, need it.
Because `dQ` sums over keys held by all four waves, `dS` is exchanged among the
waves through LDS, behind a workgroup barrier. With one wave per SIMD, nothing
else would be ready to issue while that exchange completes. The kernel instead computes `dQ` one step late (Figure 4,
Listing 1): step *t* updates `dK` with `dS(t)` and, in the same stretch of
code, computes `dQ(t-1)` from the `dS(t-1)` that the previous step left in LDS.
The two MFMA chains are independent, so their instructions interleave in one
wave and hide each other's latency. Two LDS slots for `dS` alternate each step.

![Two timelines of one wave. Issuing dQ right away leaves a stall while dS goes through LDS before every dQ; issuing dQ one step late interleaves the dK and dQ MFMA chains and removes the stall.](figures/delayed-dq-timeline.svg)

*Figure 4. One wave's instruction stream, schematic and not to scale. Issuing
`dQ` right away stalls while `dS` makes its LDS round trip; issuing it one step
late interleaves the `dK(t)` and `dQ(t-1)` MFMA chains. `dS(t)` goes to LDS slot
`t mod 2` while `dQ(t-1)` reads the other slot.*

```text
Listing 1. One KV-owner workgroup, noncausal D128, simplified
(scaling omitted; LSE is stored in base 2 by the preprocess kernel).

load K, V rows [n0, n0+256) into LDS once
dK = dV = 0                                  # FP32, in registers
for t in 0 .. T-1:       # t walks every (query head, query tile) pair
    # Q(t), dO(t), LSE(t), Δ(t) were prefetched one step earlier
    prefetch Q(t+1), dO(t+1), LSE(t+1), Δ(t+1) asynchronously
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

### 3. State the schedule and the register classes, not the registers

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
kernel keeps `dK`. Its `dV` fragments are updated as `"transient"` chains that
stay in their native VGPRs. That is HipKittens' split, stated as roles and
classes rather than register numbers; LLVM still picks the registers and the
final order. The class is a per-kernel choice: the D64 kernel keeps `dV` in
AGPRs and `dK` in VGPRs.

### 4. Don't let register constraints force early waits

To hold an operand in a register class, the compiler marks it with an empty
inline-assembly "pin". A pin consumes its operand, so LLVM schedules it right
after the operand's LDS load, and the pass that inserts waits then places the
load's wait, often a full `lgkmcnt(0)`, at the pin instead of at the MFMA that
needs the data. Listing 2 shows it in the GQA 8K kernel compiled with its `dK`
operand pins: two LDS reads, a full wait, the empty pin, and then an MFMA that
uses neither result (from `data/listing2-pinned-gqa8k.txt`). The same effect
from pins on the score and `dP` products added 1.26M wait cycles, +4.5% wave
latency, to noncausal GQA at 2K tokens.

![Two timelines. With a pinned operand, two LDS reads are followed by a full wait and the pin before any MFMA issues. With an unpinned operand, MFMAs issue while the reads are in flight, and only the MFMA that uses the data needs them.](figures/pin-wait.svg)

*Figure 5. Where the LDS wait lands, schematic. The pin forces the wave to
wait for both reads before it can issue unrelated MFMAs; without it, the wait
moves to the instruction that uses the data and the latency is hidden.*

```text
Listing 2. Pinned dK inputs (GQA, N = 8K): the wait lands at the pin.

    ds_read_b64_tr_b16 v[166:167], v32 offset:64
    ds_read_b64_tr_b16 v[168:169], v32 offset:576
    s_waitcnt lgkmcnt(0)               ; wait for every outstanding LDS read
    ;;#ASMSTART                        ; empty register-class pin
    ;;#ASMEND
    v_mfma_f32_16x16x32_bf16 v[12:15], v[182:185], v[198:201], v[178:181]
```

So the kernel constrains only what must be constrained. The persistent `dK`
and `dV` accumulators keep their register classes, but in the 16-row-tile
kernels the `dK` inputs that come straight from LDS pass
`resident_operand="unconstrained"` and get no pin (Table 1).

| Noncausal kernel | Full `lgkmcnt(0)` per loop iteration, pinned `dK` inputs | Unpinned |
|---|---:|---:|
| MHA, N = 4K | 21 | 16 |
| GQA, N = 8K | 14 | 10 |

*Table 1. Full LDS waits in the main-loop body, counted in the compiled ISA
with only the `dK` input pins changed (`bench/isa.py`, `data/isa.json`). Both
variants issue the same 256 MFMAs per iteration. All ISA numbers in this post
come from commit `6eb3ac6b5`, the one timed in Figure 8. There these noncausal
kernels spill outside the main loop but not inside it (MHA 4K: 32 VGPRs
unpinned, 36 pinned; GQA 8K: 145 and 80), so for GQA 8K unpinning trades fewer
in-loop waits for more out-of-loop spills.*

Other pins go the same way. On the tuned shapes the preprocess kernel produces
the LSE already in base 2, so the loop has no LSE scaling to pin, and the score
and `dP` products join behind one register boundary, so score scaling waits
once. Unconstraining everything is not the answer either: in the 32-row-tile
kernels it cost 1–2%, so the choice is made per tile size.

### 5. Keep spills out of the main loop

At occupancy one every register is spoken for, and a few spills in the main
loop cost more than any scheduling gain. Two rules keep the loop clean. First,
read-only LDS stays read-only: `K` is loaded once and never written again, so
LLVM can re-read it from LDS inside the loop instead of keeping it in
registers. Writing `K`'s buffer anywhere, even in the epilogue, removes that
guarantee and makes the loop spill. So for MHA up to 8K tokens, the epilogue
stages `dK` and `dV` through the `Q`/`dO` buffers, which the loop already
rewrites, and gets 16-byte row stores. Second, compiler heuristics are tuned per kernel. LLVM's
[MFMA anti-hints](https://github.com/llvm/llvm-project/pull/218075) make the
causal MHA 4K and 16K kernels spill 11 and 7 VGPRs and slow MHA 4K by 10%, so
those two kernels turn them off. Turning off LLVM's register-pressure trackers
for the noncausal D64 fused kernel takes a 4K-token shape from 476–481 to
543–544 TFLOP/s. For the causal D128 kernels, the test suite checks spill and
scratch counts, not only results.

### 6. Balance causal work across workgroups

With a causal mask, a KV tile near the end of the sequence has few valid query
tiles and one near the start has many. Each KV-owner workgroup therefore starts
at the first query tile that can attend to it, skips the mask on fully valid
fragments, and applies it on diagonal fragments after scaling and LSE
subtraction. To even out the remaining imbalance, the short-sequence kernels
(MHA at 1K and 2K tokens, GQA at 1K) give one program KV tile `p` and tile
`tiles - 1 - p` with shared buffers, so programs do about the same amount of
work. Causal GQA at 2K–16K tokens splits each KV head's eight query heads into
four groups of two, one workgroup each, and reduces the four partial results
afterwards. Table 2 gives each change's effect measured alone. The full set of
causal changes, including smaller ones not listed, makes the causal kernels
1.164–1.171× faster (geometric means on two GPUs).

![Left: an 8 by 8 grid of KV tiles against query tiles with only the lower triangle valid, columns colored in pairs 0 and 7, 1 and 6, 2 and 5, 3 and 4. Right: bars of query tiles per program, 8 down to 1 with one program per tile, and a constant 9 when tiles p and 7 minus p share a program.](figures/causal-pairing.svg)

*Figure 6. Under a causal mask, KV tile `p` of 8 has `8 - p` query tiles of
work. Giving one program tiles `p` and `7 - p` makes every program's work the
same. Left, lighter cells are diagonal tiles that are only partly valid; right,
the hatched part of each bar is the partner tile `7 - p`.*

| Change | Gain, measured alone |
|---|---|
| Balanced KV-tile pairing with shared buffers | 8.2% MHA 1K, 12.6% GQA 1K |
| GQA scheduling and storage | 3.9% geomean |
| BF16 partial sums | 4.1% GQA 2K, 0.2–0.3% GQA 4K |
| Short-MHA tuning | 3.7% MHA 1K, 3.8% MHA 2K |
| Diagonal pruning | 0.6–2.9% MHA, 0.5–4.2% GQA |
| Unpinned `dK` inputs | 1.4% MHA 8K, ~0% GQA 2K |

*Table 2. Contributions to the causal kernels; they do not add up.*

## Results

![Grouped bars of TFLOP/s by sequence length for GQA and MHA, TLX in blue and HipKittens in gray, with the TLX speedup above each pair.](figures/noncausal-vs-hipkittens.svg)

*Figure 7. Noncausal BF16 D128 backward on MI350X: TLX against HipKittens
`be1c918`. GQA is batch 16 (15 at 16K) with 64 query and 8 KV heads; MHA is
batch 16 with 16 heads. TFLOP/s counts `10·B·Hq·N²·D`. Each value is from the
best of three paired AB/BA rounds, and both providers' values come from the
same round.*

For causal attention the yardstick is AITER, taking for each shape the fastest
of its four configurations (BHSD or BSHD layout, BF16 or FP32 `dQ` atomics);
BF16 atomics won on every shape. TLX is faster on every GQA shape and on MHA at
1K and 16K tokens. MHA at 2K–8K is within 1% either way, and its per-round
ranges in Table 5 (Full results) straddle 1.0.

![Speedup of TLX over AITER for causal attention at each sequence length, GQA on the left between 1.028 and 1.149, MHA on the right between 0.995 and 1.031.](figures/causal-vs-aiter.svg)

*Figure 8. Causal BF16 D128 backward on MI350X: speedup of TLX over AITER
`fmha_v3_bwd` (`b1cdc19e`) on the first of two GPUs: dot is the median of 14
paired rounds, bar the range over rounds; above 1 means TLX is faster. Same
shapes as Figure 7. Raw data in `data/causal-timing/`.*

### MXFP8, a different trade-off

A second TLX backward computes in MXFP8: E4M3 values with E8M0 block scales,
FP32 accumulation, and BF16 inputs and gradients at the API. It keeps the
KV-owner plan of §1 but produces `dQ` differently. A preparation kernel
quantizes `Q`, `K`, `V` and `dO` and computes `Δ` in FP32. The KV-owner kernel
quantizes `P` and `dS` with `tlx.amd_scaled_downcast_fp8`, accumulates `dK` and
`dV`, and writes the FP8 `dS` and its scales to memory. A query-owner kernel
then computes `dQ` from those tiles in ascending key order. With no atomics,
each gradient has one writer and the backward is deterministic; the cost is
workspace, 8 GiB + 280 MiB at 8K tokens. When autograd records `Q`, `K` and
`V`, the MXFP8 forward uses the hardware exp and saves FP32 row maxima, so the
backward recomputes `P` with the same exp that produced the output.

Against AITER's BF16 assembly in its fastest mode (BF16 `dQ` atomics), the
MXFP8 backward is faster on all eight benchmark shapes (batch 4, 32 heads,
D128, 1K–8K tokens, causal and noncausal): 747–934 against 659–888 TFLOP/s
noncausal and 511–884 against 439–778 causal, 1.052–1.166× with a geometric
mean of 1.112× (Table 6). The causal margin stays at 1.115–1.166×; the
noncausal one shrinks with length, from 1.134× at 1K tokens to 1.052× at 8K.

It is not a like-for-like comparison. Quantization costs accuracy: against BF16
SDPA, the worst relative RMS error over these shapes is 0.0791 for MXFP8 and
0.0073 for AITER's BF16 kernel (cosine similarity 0.99687 and 0.99997). The
times are HIP-graph replays, which hide host dispatch; timed as one eager
autograd call, the MXFP8 backward is 1.05–1.13× faster on seven shapes and at
parity at 2K noncausal (1.007×), where TLX spends more host time before its
first launch. The fast path is specialized for these eight shapes, and other
shapes run a general MXFP8 implementation. AITER's gfx950 assembly has no FP8
backward, so its BF16 kernel is the baseline; AITER's Triton library also
includes an MXFP8 attention backward, which we have not measured.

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
in speed. AITER `b1cdc19e`; `bench/acc.py`, `data/accuracy.json`.*

## How TLX compares with hand-written assembly

The compiled TLX kernels use the hardware the way AITER's hand-written
assembly does (Table 4). Both fill the register file at one wave per SIMD
without spilling, and per loop iteration each wave issues the same instruction
mix: 192 16×16×32 and 64 32×32×16 MFMAs, 5.24 MFLOP.

| Per kernel | TLX causal MHA 4K | TLX causal GQA 4K | AITER `fmha_v3_bwd` D128 |
|---|---:|---:|---:|
| Registers per lane (VGPR + AGPR) | 508 (256 + 252) | 504 (256 + 248) | 512 |
| LDS per workgroup | 150.3 KiB | 150.3 KiB | 160 KiB |
| Waves per workgroup / occupancy | 4 / 1 | 4 / 1 | 4 / 1 |
| Spilled registers | 0 | 0 | 0 |
| MFMAs per loop iteration | 192 + 64 | 192 + 64 | 192 + 64 |
| Full `lgkmcnt(0)` per loop iteration | 12 | 16 | 0 |

*Table 4. Static statistics of the compiled kernels: TLX from `data/isa.json`,
AITER from our reading of the `b1cdc19e` code objects. "192 + 64" counts
16×16×32 and 32×32×16 MFMAs per wave. Across four waves that is 21 MFLOP per
iteration, the five products for 64 query rows against the 256-row KV tile:
one loop iteration covers several 16- or 32-row query tiles.*

The one visible difference is the last row: AITER's loop never waits for all
outstanding LDS reads at once, while the TLX loops still do. Thread traces of
these waits are our next step for the causal MHA shapes, where the two are at
parity.

## Shape coverage and limitations

- **The fastest routes are exact-shape specializations.** The kernels behind
  Figures 7 and 8 are selected for the ten (batch, heads, length) tuples of
  each series, plus very small grids; other D128 shapes run general TLX
  kernels that were not tuned for this post. The causal route also requires a
  256-CU GPU. The PyTorch backend admits only the signatures it has validated
  as faster and sends every other call to PyTorch's own kernel.
- **Causal MHA at 2K–8K tokens is at parity with AITER**, not ahead.
- **Not every kernel keeps spills out of its loop at every commit:** at
  `6eb3ac6b5` the noncausal GQA 2K kernel spills inside its main loop
  (`data/isa.json`). The noncausal results in Figure 7 were timed at an earlier
  commit with an earlier compiler.
- **Comparisons not made:** AITER on the noncausal series with the kernels
  shown here, and HipKittens on the causal series.
- **Noncausal D64 at 16K tokens:** CK was about 10% faster than the TLX kernel
  in our last comparison.

## Try it

The kernels described here are FBTriton at commit
[`6eb3ac6b5`](https://github.com/facebookexperimental/triton/commit/6eb3ac6b5f3f31298ec0596e7dad558f2d79828e),
which is what Figure 8 and the ISA tables measured; later commits carry newer
compilers that change register allocation, so re-check performance if you
build a newer one. The current `fbtriton` release on PyPI predates these
kernels. Build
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

Hand-written assembly is no longer the only way to state-of-the-art attention
backward on MI350X. TLX let us state the decisions the hand-written kernels
make, such as which wave owns which gradient, which products interleave and
which register class holds each accumulator, and leave the rest to LLVM. Next
we will bring the comparisons to MI355X, use thread traces to close the causal
MHA gap, and widen the tuned shapes beyond the benchmark series. If you train
on MI350 Series GPUs, tell us which shapes matter to you in the
[repository's issues](https://github.com/facebookexperimental/triton/issues).

## Further reading

- ¹ [How We Built TLX: A Hardware-Native GPU Compiler for Production ML at Scale](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/), Engineering at Meta, and the paper [TLX: Evolvable MIMW GPU Compiler](https://arxiv.org/abs/2605.10905).
- [AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html), ROCm documentation: MI350X peak theoretical dense BF16 matrix throughput is 2.3 PFLOPs.
- [Optimizing GEMM + Activation on CDNA4 with TLX](https://www.amd.com/en/developer/resources/technical-articles/2026/optimizing-gemm-with-tlx.html), AMD.
- [TLX Block Attention](https://pytorch.org/blog/tlx-block-attention-a-warp-specialized-blackwell-kernel-for-fixed-block-sparse-self-attention/), PyTorch.
- [HipKittens](https://github.com/HazyResearch/HipKittens) and [AITER](https://github.com/ROCm/aiter), the baselines.

## Acknowledgements

We thank the broader Meta Triton and TLX teams for their close collaboration
and for their help bringing up the compiler and kernel optimizations this work
needed. We thank OpenAI and the Triton and Gluon contributors for the compiler
and kernel programming tools that underpin this work. We are also grateful to
the broader open-source community, including the PyTorch ecosystem and the
projects whose libraries, tools and reference implementations made this work
possible.

## System configuration

<details>
<summary>Hardware, software, timing methods and full results</summary>

**Configuration Details:** AMD Instinct™ MI350X GPUs (gfx950 / CDNA4, 256 CUs,
1000 W), BF16 inputs unless stated, one GPU per process.

| Result | TLX commit | Baseline | Compiler and runtime |
|---|---|---|---|
| Figure 7 | `05903b1e1` | HipKittens `be1c918` | LLVM `a6533ab0` (repository pin) |
| Figure 8, Tables 3–5 | `6eb3ac6b5` | AITER `b1cdc19e` | repository LLVM pin; PyTorch 2.13.0+rocm7.1 |
| Table 1 | `6eb3ac6b5` | — | repository LLVM pin; compile only |
| Table 2 | ablations measured while developing `6eb3ac6b5` | — | see `data/results.json` |
| D64 rows | `6d5d569db` | AITER `55d6e42f` | PyTorch 2.12.1+rocm7.1 |
| Variable-length rows | `d22841fca` | see `data/results.json` | PyTorch 2.13.0+rocm7.1 |
| MXFP8 section, Table 6 | `19896be5f` | AITER `b1cdc19e` | PyTorch 2.13.0+rocm7.1 |

Summary table: throughput counts `10·B·Hq·N²·D` floating-point operations for
noncausal and half that for causal; variable-length rows count the five
backward products over the valid query-key pairs, and AITER's TFLOP/s there is
derived from its measured time on the same work. The rows come from separate
measurement campaigns with their own harnesses: the noncausal D128 row is the
best of three paired rounds, the causal D128 rows the median of 14, and the D64
and variable-length rows medians of paired event timings. In an earlier
comparison on the noncausal shapes, with older versions of both, HipKittens ran
1.14–1.40× faster than AITER's assembly.

Timing methods: Figure 7 uses a fresh process per sample and the best of three
AB/BA rounds, each sample the minimum of five `triton.testing.do_bench`
medians, with buffers preallocated. Figure 8 interleaves TLX and AITER in one
process in alternating order, each sample the median of five HIP-event windows
of at least 20 ms, 7 rounds in each of 2 processes per GPU (`bench/bench.py`);
it times the whole backward call, including initialization, preprocess,
reduction and conversion, and excludes compilation and AITER's layout
preparation. GPU clocks were not locked and GPU exclusivity was not recorded;
paired, interleaved rounds limit drift between providers, and Table 5 shows
the per-round range. Correctness against a PyTorch reference is checked by the
repository's tests before timing; Tables 1, 3 and 4 involve no timing.

**System Configuration:** System model: Giga Computing G893-ZX1-AAX2-AM0. CPU:
2× AMD EPYC™ 9965 192-Core Processor, 2 NUMA nodes. Memory: 3 TiB. GPUs: 8×
AMD Instinct™ MI350X. Host OS: Ubuntu 24.04.3 LTS, Linux 6.8.0-90-generic.
System BIOS: R04_F02. Host GPU driver: amdgpu 6.16.6. ROCm 7.1.1.

### Full results

Noncausal BF16 D128 backward on MI350X (Figure 7), TFLOP/s counting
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

Causal BF16 D128 backward on MI350X (Figure 8), first of two GPUs, TFLOP/s
counting `5·B·Hq·N²·D`:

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

*Table 5. Causal results behind Figure 8, first of two GPUs; AITER with BF16
atomics in every row. Times are medians over 14 rounds. The speedup is the
median of per-round ratios, with its range, so it can differ slightly from the
ratio of the median times. GQA at 16K uses batch 15. TFLOP/s counts `5·B·Hq·N²·D`, half the noncausal
count. On the second GPU the per-shape speedups run from 0.991× to 1.143×,
with the same 1.031× geometric mean; `bench/summarize.py` reproduces both.*

MXFP8 backward on MI350X (MXFP8 section) against AITER's BF16 assembly with
BF16 atomics, batch 4, 32 heads, D128; TFLOP/s counts `10·B·H·N²·D` for
noncausal and half that for causal:

| Mask | N | TLX MXFP8 µs | TLX TFLOP/s | AITER BF16 µs | AITER TFLOP/s | TLX speedup |
|---|---:|---:|---:|---:|---:|---:|
| Noncausal | 1K | 230.0 | 747.0 | 260.9 | 658.5 | 1.134× |
| Noncausal | 2K | 818.1 | 840.0 | 896.7 | 766.4 | 1.096× |
| Noncausal | 4K | 3060.4 | 898.2 | 3253.0 | 845.0 | 1.063× |
| Noncausal | 8K | 11767.1 | 934.4 | 12377.2 | 888.3 | 1.052× |
| Causal | 1K | 168.0 | 511.3 | 195.9 | 438.5 | 1.166× |
| Causal | 2K | 508.8 | 675.3 | 577.7 | 594.8 | 1.135× |
| Causal | 4K | 1726.0 | 796.3 | 1924.6 | 714.1 | 1.115× |
| Causal | 8K | 6216.2 | 884.4 | 7067.4 | 777.9 | 1.137× |

*Table 6. MXFP8 results. Each sample is a HIP-graph replay of 8 backward calls,
20 samples in each of 3 processes; AITER `b1cdc19e` in its faster layout, TLX
kernels as merged in `19896be5f`. The speedup is AITER time over TLX time.
Clocks were not locked, and repeat sweeps vary by up to about 4%.*

</details>
