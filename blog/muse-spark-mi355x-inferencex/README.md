# Serving Muse Spark on AMD Instinct MI355X with TokenSpeed: the InferenceX AgentX submission

> **Draft.** The results section waits for the official InferenceX sweep of
> [SemiAnalysisAI/InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211)
> (run [45482286727](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45482286727)).
> Every `TBD` below is filled from that run's published results.

## TL;DR

- **One engine, eleven operating points:** TokenSpeed serves the 816B-parameter
  Muse Spark Open MXFP4 checkpoint on MI355X across InferenceX's AgentX matrix:
  8 GPUs (TP8) from 1 to 28 concurrent sessions and 4 GPUs (TP4) at 28, 36 and 40.
- **Latency first at low concurrency:** decode monokernels run each decoder
  layer's decode step as one persistent launch, for one or two requests.
- **Throughput at high concurrency:** at TP4, an FP8 QKV projection for small
  decode batches, larger expert-route tiles, and a scheduler rule that skips the
  prefill/decode interval while few requests are decoding.
- **Against SGLang's published MI355X points:** `TBD` (x = tokens/s per user,
  y = tokens/s per GPU, per point).

## The workload: agentic sessions

InferenceX's AgentX benchmark replays multi-turn coding-agent sessions. Each
turn adds tool output to a long conversation and asks for the next action, so a
server sees long, mostly cached prompts with short new suffixes, and users wait
on every generated token. Two numbers describe a point on the benchmark's
frontier:

- **x, interactivity:** 1000 / p90 inter-token latency, in tokens per second per user.
- **y, throughput:** total tokens per second per GPU.

A submission wins a point when it beats the reference on both axes at the same
concurrency.

## The model and the serving layout

Muse Spark Open is a mixture-of-experts model: 816B parameters, 42B active per
token, 256 routed experts. The checkpoint
(`amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`) stores the routed experts in
MXFP4 and runs them with MXFP4 activations; attention and the dense
projections stay BF16. The KV cache is FP8 and the context is the checkpoint's
native 1M tokens. A DFlash2 draft model proposes seven tokens per step, so
every decode step verifies eight rows per request.

```
                       TP8 / EP1 (8 GPUs)             TP4 / EP4 (4 GPUs)
concurrency            1, 2, 4, 6, 8, 10, 16, 28      28, 36, 40
experts per GPU        all 256 (MoE TP8)              64
decode path            monokernel (1-2 requests)      regular path
running-request cap    1-2 (8 at C28)                 13 / 20 / 80
host KV store          off                            360 GB per GPU
```

Figure 1: the two layouts. TP8 trades GPUs for latency; TP4 halves the GPUs per
server and keeps more requests in flight.

## Component optimizations

### 1. Decode monokernels: one launch per layer

At one or two requests a decode step is latency-bound: one Muse Spark layer on
the regular path is about twenty kernels, and each kernel boundary costs a
launch and a round trip through memory. A decode monokernel
([lightseekorg/tokenspeed#3233](https://github.com/lightseekorg/tokenspeed/pull/3233))
runs a whole layer's decode step as one persistent Gluon launch. Every stage of
the layer (norms, projections, attention, the MoE) is a set of tasks on fixed
CTAs, and stages hand values to each other through tagged mailboxes in a
scratch buffer instead of kernel boundaries.

```
regular path, one layer:   [norm][qkv][rope+kv][attn][o][ar][norm][router][moe ...][ar] ...  ~20 launches
monokernel, one layer:     [ norm > qkv > attn > o > reduce > router > experts > reduce ]   1 launch
                             stages poll tagged mailboxes; weights stream while earlier stages compute
```

Figure 2: the regular decode layer and the monokernel.

- **Across GPUs.** At TP8 every layer exchanges data between GPUs inside its
  launch. The scratch lives on Iris's symmetric heap, so a region has the same
  offset on every rank; peer regions hold two copies, alternating every launch,
  so a rank one launch ahead never overwrites the copy a slower rank still reads.
- **Two requests a launch**
  ([#3280](https://github.com/lightseekorg/tokenspeed/pull/3280)): two
  8-token verifies run as one 16-row launch. Decode step at two requests:
  9.394 -> 8.869 ms at 8k context, 9.720 -> 9.323 ms at 200k.
- **The same bits as the regular path.** Each stage reproduces the kernel it
  replaces (MFMA shapes, K order, split boundaries, partial-sum order), and the
  tests compare the two with `torch.equal`. Speculative decoding then accepts
  exactly the regular path's tokens.

The serving recipe uses this as a scheduling decision: from concurrency 2 to 16
the running cap is 2 (1 at concurrency 6), so every decode step takes the
monokernel and further sessions queue. That lowers time per token at the cost
of time to first token.

### 2. FP8 QKV for small decode batches

At TP4, decode batches of 4 to 16 requests verify 33 to 128 rows, and the
QKV projection streams a [4608, 8192] BF16 weight per layer for them.
`--dense-fp8-small-m qkv`
([#3712](https://github.com/lightseekorg/tokenspeed/pull/3712)) runs that
projection as a weight-streaming FP8 GEMM in Gluon, with per-row activation
and per-channel weight scales, in decode and verify forwards only; prefill
keeps BF16, and the layer boundary before it writes the FP8 rows in the same
launch.

- Decode step at TP4: -0.51 ms at 6 requests (48 rows), -0.51 ms at 12 (96
  rows), -0.83 ms at 16 (128 rows).
- GSM8K (1,319 questions, 16 concurrent requests): 1,253 against 1,252 for the
  BF16 path, 95 % CI [-0.64, +0.79] points.

### 3. Expert-route tiles that hold 32 routes

At EP4, a popular expert holds more than 16 routes from about 96 rows, and
each extra 16-route tile reads the expert's weights again. From 96 rows the
MXFP4 expert kernels now take 32-route tiles
([#3777](https://github.com/lightseekorg/tokenspeed/pull/3777)), with the same
bits.

- Per MoE call: 3.0-12.2 µs faster at 96-128 rows, 9.8-31.8 µs at 136-256 rows.
- Served at TP4, concurrency 40, one hour each: interactivity 70.0 -> 72.3
  tokens/s per user, throughput 48,441 -> 48,523 tokens/s per GPU.

### 4. Extend attention that balances unequal requests

Agentic prefill is mostly extend: a few thousand new tokens behind a long
cached prefix. Multi-request FP8 extend launches now run two work-groups per
CU once the grid holds two rounds of them
([#3759](https://github.com/lightseekorg/tokenspeed/pull/3759)), so the
dispatcher refills CUs as unequal requests finish. Outputs are bit-identical.

- 2 requests, 8k + 4k new tokens behind 100k and 150k cached: -7.3 % and -7.8 %.
- 16k + 6k + 2k behind 80k: -10.2 %.

### 5. Scheduling: when to stop and prefill

The scheduler interleaves prefill chunks with decode rounds: with
`prefill-decode-interval N` it runs up to N decode rounds after each prefill
chunk, which protects inter-token latency. With few requests decoding, that
wait mostly delays the next session's prompt.
`--prefill-interval-min-decoding T`
([#3763](https://github.com/lightseekorg/tokenspeed/pull/3763)) owes the
interval only while at least T requests are ready to decode; below that,
waiting prompts prefill at once, and `max-consecutive-prefill-rounds K` still
bounds the stall.

```
interval 256, K 1, T 5; 3 requests decoding; prompts A, B, C arrive (P = prefill round, D = decode round)
without T:  P(A) D x256 P(B) D x256 P(C) ...
with T:     P(A) D P(B) D x256 P(C) ...      (after B, 5 requests decode, so the interval is owed again)
```

Figure 3: the interval rule.

One-hour runs, same host and settings, without -> with the rule:

| Setup | Concurrency | T | Throughput (tok/s/GPU) | Interactivity (tok/s/user) |
|---|---:|---:|---|---|
| TP8 | 28 | 5 | 22,550 -> 22,299 (-1.1 %) | 206.2 -> 228.8 (+11.0 %) |
| TP4 | 36 | 6 | 45,551 -> 46,486 (+2.1 %) | 99.8 -> 99.7 (-0.1 %) |

At TP8 concurrency 28 the longest decode stall drops from 25.2 s to 1.9 s.

## Results

`TBD` from the official sweep: one row per point, TokenSpeed x / y against
SGLang's published MI355X x / y, and the frontier plot.

| Point | TokenSpeed x / y | SGLang x / y | x | y |
|---|---|---|---|---|
| TP8 C6 | TBD | 500.0 / 5,275 | | |
| TP8 C10 | TBD | 373.1 / 8,774 | | |
| TP8 C28 | TBD | 219.8 / 21,793 | | |
| TP4 C28 | TBD | 122.7 / 40,946 | | |
| TP4 C36 | TBD | 97.1 / 44,514 | | |
| TP4 C40 | TBD | 72.5 / 48,418 | | |

## Conclusion

`TBD` after the results.

## System configuration

### Software

- TokenSpeed `0.1.1.post20261125`, ROCm 7.2 kernel `0.1.5.post20261125`,
  kernel-amd `0.1.4.post20261125` and engine `0.1.1.post20261125`, all built
  from upstream
  [`974777a4`](https://github.com/lightseekorg/tokenspeed/commit/974777a431c317bfcf3b6e6d4929e0ac6869d9cf).
- `tokenspeed-scheduler` `0.1.58`, `tokenspeed-smg` `1.16.0.post20261121`.
- Checkpoints: `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` and
  `RadixArk/Muse-Spark-Open-DFlash2`, pinned by revision.

### Serving recipe

Per-point settings of the submitted recipe
(`musespark-fp4-mi355x-tokenspeed-agentic-dflash`):

| Layout | Concurrency | `max-num-seqs` | `prefill-decode-interval` | `max-consecutive-prefill-rounds` | `prefill-interval-min-decoding` | Decode monokernel | Host KV store |
|---|---|---|---|---|---|---|---|
| TP8 / EP1 | 1 | 1 | 0 | default | default | on | off |
| TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | default | default | on | off |
| TP8 / EP1 | 6 | 1 | 384 | default | default | on | off |
| TP8 / EP1 | 10 | 2 | 384 | default | default | on | off |
| TP8 / EP1 | 28 | 8 | 256 | 1 | 5 | on | off |
| TP4 / EP4 | 28 | 13 | 96 | 1 | 7 | off | 360 GB per GPU |
| TP4 / EP4 | 36 | 20 | 80 | 1 | 6 | off | 360 GB per GPU |
| TP4 / EP4 | 40 | 80 | 48 | 1 | 2 | off | 360 GB per GPU |

The full recipe, the server launch and the benchmark client are in the
submission PR; `bench/README.md` (to come) gives the commands.

### Benchmark methodology

`TBD`: the InferenceX AgentX harness, run length, how x and y are computed,
and the accuracy evals that gate the run.
