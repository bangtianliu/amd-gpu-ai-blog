# Optimizing Muse Spark Inference on AMD Instinct MI355X GPUs with TokenSpeed

> **Draft, not for publication yet.** The end-to-end table and Figure 1 are
> placeholders: two TokenSpeed rows come from an earlier InferenceX pull-request
> run and four from our own one-hour runs ([`data/results.json`](data/results.json)).
> Before publishing, all TokenSpeed and SGLang values must be the ones
> SemiAnalysis publishes on InferenceX for this recipe, cited as theirs. The
> article makes no comparison with other GPU vendors.

At one decode row, every GPU in a Muse Spark server used to read the same
67 MB weight to compute the same output row, and then launch a second kernel
to normalize it. Splitting that projection across the GPUs and moving their
exchange inside the kernel cut the step from **15.39 to 7.57 µs**, with the
same output bits. [[1]](#reference-1)

That pattern runs through this work. Muse Spark Open is an 816B-parameter
mixture-of-experts model, and one decoder layer talks to the other GPUs
several times per token. Agentic serving adds a second constraint: users wait
on every generated token, in conversations that are hundreds of thousands of
tokens long. Most of the time we recovered was spent between kernels, not
inside them: launches, round trips through memory, collectives that waited for
a kernel to finish before they could start.

On InferenceX's AgentX benchmark, TokenSpeed on MI355X is ahead of SGLang's
published MI355X results on interactivity at all six compared points, and on
throughput per GPU at four of them, with the other two within 0.5 %.
[[2]](#reference-2)

| Layout | Concurrent sessions | Interactivity (tokens/s per user) | Throughput (tokens/s per GPU) |
|---|---:|---:|---:|
| 8 GPUs | 6 | **642.3** vs 500.0 (+28.5 %) | **5,815** vs 5,275 (+10.2 %) |
| 8 GPUs | 10 | **490.7** vs 373.1 (+31.5 %) | **9,132** vs 8,774 (+4.1 %) |
| 8 GPUs | 28 | **228.8** vs 219.8 (+4.1 %) | **22,299** vs 21,793 (+2.3 %) |
| 4 GPUs | 28 | **125.7** vs 122.7 (+2.4 %) | 40,939 vs 40,946 (−0.0 %) |
| 4 GPUs | 36 | **99.7** vs 97.1 (+2.7 %) | **46,486** vs 44,514 (+4.4 %) |
| 4 GPUs | 40 | **77.2** vs 72.5 (+6.4 %) | 48,190 vs 48,418 (−0.5 %) |

![Interactivity against throughput per GPU for TokenSpeed and SGLang at matched concurrency, in two panels: 8 GPUs and 4 GPUs.](figures/frontier.svg)

*Figure 1. TokenSpeed against SGLang's published MI355X points, paired by
concurrency. Interactivity is 1000 / p90 inter-token latency; throughput is
total tokens per second per GPU.*

*Source for the table and Figure 1: SemiAnalysis InferenceX, AgentX benchmark,
Muse Spark Open MXFP4 on AMD Instinct MI355X. These are third-party results
measured and published by SemiAnalysis, not AMD internal testing.*

**Measurement scope:** the end-to-end numbers are serving results on a
multi-turn agentic workload with speculative decoding; the component numbers
below are kernel or decode-step measurements from the pull request that made
each change, on MI355X unless stated. A kernel speedup is not an end-to-end
speedup.

## The model, and two ways to place it

Muse Spark Open has 62 decoder layers, each with attention and a
mixture-of-experts block of 256 routed experts, of which eight run per token.
The checkpoint we serve (`amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`) stores
the routed experts in MXFP4 and runs them with MXFP4 activations; attention
and the dense projections stay BF16. The KV cache is FP8 and the context is
the model's native 1M tokens.

A draft model, DFlash2, reads the target's hidden states at a few layers and
proposes seven tokens per step; the target verifies them in one pass. So a
decode step is never one row: it is **eight rows per request**, and a batch of
16 requests is 128 rows. On GSM8K the draft changes nothing about accuracy
(96.5 % with and without it) and accepts 4.94 tokens per step.
[[3]](#reference-3)

Agentic serving asks for two different things. With a handful of sessions,
the goal is the shortest possible decode step. With dozens, it is tokens per
GPU at a per-user speed people still accept. We serve the two with different
placements of the same model.

![The eight-GPU latency layout shards every expert across all GPUs; the four-GPU throughput layout keeps 64 whole experts on each GPU.](figures/serving-layouts.svg)

*Figure 2. The two serving layouts. Schematic: four of the 256 expert slices
are drawn per GPU on the left.*

The usual placement splits the experts across GPUs, so every token travels to
the GPUs that hold its experts. At small batches that trip is pure latency.
On the latency path we instead shard *every* expert across all eight GPUs:
each holds a 512-wide slice of each expert's 4,096-wide intermediate
dimension, no token moves, and the eight partial outputs are summed before
the per-route RMSNorm. Against splitting the experts eight ways, decode is
**3–5 % faster at 1–8 sessions**. [[4]](#reference-4)

The throughput path keeps 64 whole experts per GPU on four GPUs. There the
batch is large enough to amortize the trip, and halving the GPUs per server
doubles what each GPU contributes.

## Communication belongs inside the kernels

Every layer exchanges data between GPUs several times: the attention output,
the gather of the sharded pre-expert projection, the expert sums, the
post-expert projection. The straightforward implementation makes each
exchange its own collective between two compute kernels, and at eight rows the
collectives and the launches around them cost as much as the arithmetic.

TokenSpeed's Iris layer allocates a symmetric heap on every GPU, so a buffer
has the same offset on every rank, and a kernel can store straight into a
peer's memory and poll its own. Its Lamport-style mailboxes mark an empty slot
with a bit pattern no payload can take, so a consumer knows a value has
arrived without a separate flag or a lock.

That lets a compute kernel *be* the collective. The pre-expert boundary shows
the shape of it:

![Four launches for the router, the pre-expert projection, the gather with normalization and quantization, and the top-k become two launches.](figures/fused-boundary.svg)

*Figure 3. The pre-expert boundary at 8–16 decode rows. The router's programs
run beside the pre-expert projection, and the per-row top-k programs join the
launch that gathers, normalizes and quantizes.*

- **The post-expert tail.** Each rank projects only its own output columns,
  pushes them to every rank's mailbox, and the last program applies the
  post-norm, the gated residual and the next layer's input norm: 15.39 →
  7.57 µs at one row, and 8.8 % more throughput at one session.
  [[1]](#reference-1)
- **The pre-expert boundary.** Four launches become two: 22.5 → 13.1 µs at
  eight rows. The same change fused the BF16 layers' gather with its RMSNorm:
  17.1 → 7.2 µs. [[5]](#reference-5) The fused gather later grew from 172 to
  320 rows with the bits of the separate kernels. [[6]](#reference-6)
- **Prefill attention output.** Instead of a partial output projection on
  every rank followed by a reduce-scatter, each rank sends its attention heads
  to the GPU that owns the row, and the owner runs one full projection. Time
  to first token per 24,576 prompt tokens: 842.2 → 763.6 ms.
  [[7]](#reference-7)

Wherever possible these fusions keep the output bits of the kernels they
replace: the same summation order, the same rounding points. That is what
makes them safe to stack: speculative decoding accepts exactly the tokens it
accepted before.

## Kernels for the shapes decode actually hits

With eight rows per request, decode multiplies a few dozen rows by weights of
tens of megabytes. The weight read dominates, and a GEMM tuned for large
batches leaves memory bandwidth unused.

**Dense projections.** On the latency path, the QKV, output, pre-expert and
router projections moved from library GEMM chains to Gluon kernels; the
router's summation order now depends only on the weight, so routing no longer
changes with the batch size. [[8]](#reference-8) On the throughput path, a
"skinny" GEMM streams each slab of the weight through shared memory exactly
once for all rows, splits the inner dimension across programs, and rounds
once at the end: 10.91 → 8.06 µs at 33 rows for the pre-expert projection.
[[9]](#reference-9) The QKV projection of 33–128 decode rows goes one step
further and runs in FP8, with per-row activation scales and per-channel weight
scales, in decode only: **0.5–0.8 ms less per decode step**, and GSM8K at
1,253 correct against 1,252 for BF16. [[10]](#reference-10)

**Experts.** With whole experts on four GPUs, the number of rows an expert
receives grows with the batch, and each extra tile of rows reads the expert's
weights again. Grouping an expert's routes into tiles cut an expert call from
281 to 197 µs at 32 rows and 333 to 272 µs at 128. [[11]](#reference-11)
Letting a tile hold 32 routes once popular experts exceed 16 saved another
3–12 µs per call at 96–128 rows, and moved interactivity at 40 sessions from
70.0 to 72.3 tokens/s per user. [[12]](#reference-12)

**Attention.** In decode, the output gate runs in the store that writes the
attention output, and a draft block's eight rows read their shared keys once.
[[6]](#reference-6) Agentic prefill is mostly *extend*: a few thousand new
tokens behind a long cached prefix, with very different prefix lengths in one
batch. Running two work-groups per compute unit lets the dispatcher refill
units as short requests finish: 7–10 % less kernel time on unequal batches,
bit for bit the same output. [[13]](#reference-13)

![Horizontal bars of the time remaining after each change relative to before, with the measured before and after values.](figures/component-gains.svg)

*Figure 4. Individual changes, each measured in isolation by its own pull
request. Units and shapes differ per row, so the bars compare each change
with its own baseline, not with each other.*

## One launch per layer

After all of that, a decode step for one or two requests is still about
twenty kernels per layer, 62 layers deep. Each kernel is short; what is left
is the space between them.

A decode monokernel runs a whole layer's decode step as **one persistent
launch**. [[14]](#reference-14) Every stage of the layer becomes a set of
tasks pinned to fixed work-groups. Stages hand values to each other through
tagged mailboxes in a scratch buffer, so a stage can start streaming its
weights while the stages before it are still computing.

![The regular decode path as a row of about twenty launches, and the monokernel as one launch containing the same stages.](figures/monokernel.svg)

*Figure 5. One decoder layer's decode step. Schematic: the regular path's
boxes stand for its launches, not their durations.*

Three rules keep this safe:

- **Tags instead of clearing.** A mailbox entry is a (payload, tag) pair
  stored as one atomic 64-bit word; the tag encodes the step and the layer, so
  a value left over from an earlier layer can never satisfy a poll, and the
  scratch is never cleared.
- **Deadlock freedom from the plan.** Every work-group is resident and runs
  its tasks in plan order, and a stage only waits on regions an earlier stage
  writes. The plan checks this when it is built.
- **Two copies across GPUs.** The scratch lives on the Iris heap; regions
  shared between GPUs hold two copies that alternate every launch, so a GPU
  one launch ahead cannot overwrite what a slower one still reads.

The monokernel reproduces the regular kernels **bit for bit**: the same
matrix-instruction shapes, the same order over the inner dimension, the same
split boundaries and partial-sum order. The tests compare the two paths with
exact equality, which means speculative decoding accepts the same tokens on
either path and the two can follow each other on one request.

It serves one or two requests per launch. Two eight-row verifies run as one
16-row launch: 9.394 → 8.869 ms per decode step at 8k context, and 9.720 →
9.323 ms at 200k. [[15]](#reference-15)

## Scheduling for agentic traffic

The last piece is not a kernel. The scheduler interleaves prefill chunks with
decode rounds: with an interval of N it runs up to N decode rounds after each
prefill chunk, which protects the users who are mid-answer. But when only a
few requests are decoding, the same wait mostly delays the next session's
prompt, and that session then joins late.

The rule we added owes the interval only while enough requests are decoding.
[[16]](#reference-16)

![Two timelines of prefill and decode rounds: without the threshold each prompt waits 256 decode rounds; with it, prompts prefill at once until five requests are decoding.](figures/interval-rule.svg)

*Figure 6. The prefill interval with and without a decode-count threshold.*

At 28 sessions on eight GPUs this trades 1.1 % of throughput for **11 % more
interactivity** (206.2 → 228.8 tokens/s per user), and the longest decode
stall in an hour drops from 25.2 s to 1.9 s. At 36 sessions on four GPUs it
adds 2.1 % throughput at the same per-user speed.

The latency path makes one more scheduling choice: from 2 to 16 sessions it
runs at most two requests at a time, so every decode step takes the
monokernel and further sessions queue. That lowers time per token at the cost
of time to first token; it is the right trade when the benchmark, and the
user, are counting tokens per second.

## What carried over

Three habits did most of the work, and none is specific to this model:

- **Count launches, not only FLOPs.** At decode batch sizes the time is
  between kernels. Fusing a collective into its producer and consumer, or a
  whole layer into one launch, removed more time than any single faster GEMM.
- **Keep the bits.** A fusion that reproduces the summation order and rounding
  of what it replaces can be verified with exact equality and stacked without
  re-validating accuracy. We spent quantization only where it paid: one
  projection, in decode, behind a flag.
- **Size kernels to the workload's shapes.** Eight rows per request, experts
  that fill unevenly, prompts that are mostly cached: each of those decided a
  tile, a split or a schedule.

## System configuration

- **Hardware:** AMD Instinct MI355X; eight GPUs per server on the latency
  path, four on the throughput path.
- **Software:** TokenSpeed `0.1.1.post20261125` with kernel
  `0.1.5.post20261125` (ROCm 7.2), kernel-amd `0.1.4.post20261125` and engine
  `0.1.1.post20261125`, built from upstream
  [`974777a4`](https://github.com/lightseekorg/tokenspeed/commit/974777a431c317bfcf3b6e6d4929e0ac6869d9cf);
  `tokenspeed-scheduler` `0.1.58`.
- **Models:** `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` with the
  `RadixArk/Muse-Spark-Open-DFlash2` draft (seven draft tokens, BF16), FP8 KV
  cache, 1M context.
- **Workload:** InferenceX AgentX, multi-turn agentic sessions.

Per-concurrency serving settings:

| Layout | Sessions | Running requests | Prefill/decode interval | Decode threshold | Decode monokernel | Host KV store |
|---|---|---:|---:|---:|---|---|
| 8 GPUs, TP8 / EP1 | 1 | 1 | 0 | – | on | off |
| 8 GPUs, TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | – | on | off |
| 8 GPUs, TP8 / EP1 | 6 | 1 | 384 | – | on | off |
| 8 GPUs, TP8 / EP1 | 10 | 2 | 384 | – | on | off |
| 8 GPUs, TP8 / EP1 | 28 | 8 | 256 | 5 | on | off |
| 4 GPUs, TP4 / EP4 | 28 | 13 | 96 | 7 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 36 | 20 | 80 | 6 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 40 | 80 | 48 | 2 | off | 360 GB per GPU |

The complete recipe, with the server command and pinned package hashes, is in
the InferenceX submission. [[2]](#reference-2) `figures/render.py` regenerates
every figure from the files in `data/`.

## References

<a id="reference-1"></a>[1] [lightseekorg/tokenspeed#2633](https://github.com/lightseekorg/tokenspeed/pull/2633): fused GEMV, Lamport all-gather and post-expert norm.

<a id="reference-2"></a>[2] [SemiAnalysisAI/InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211): the Muse Spark MI355X TokenSpeed AgentX recipe and its results; SGLang values are InferenceX's published MI355X points. See [`data/results.json`](data/results.json).

<a id="reference-3"></a>[3] [lightseekorg/tokenspeed#2891](https://github.com/lightseekorg/tokenspeed/pull/2891): serving Muse Spark with a DFlash2 draft.

<a id="reference-4"></a>[4] [lightseekorg/tokenspeed#2561](https://github.com/lightseekorg/tokenspeed/pull/2561): tensor-parallel experts (TP8 with EP1) on Iris collectives.

<a id="reference-5"></a>[5] [lightseekorg/tokenspeed#3120](https://github.com/lightseekorg/tokenspeed/pull/3120): fused decode layer boundaries.

<a id="reference-6"></a>[6] [lightseekorg/tokenspeed#3683](https://github.com/lightseekorg/tokenspeed/pull/3683) and [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675): fused gather to 320 rows; in-kernel output gate and the TP4 Lamport two-shot all-reduce.

<a id="reference-7"></a>[7] [lightseekorg/tokenspeed#3693](https://github.com/lightseekorg/tokenspeed/pull/3693): owned attention output by all-to-all.

<a id="reference-8"></a>[8] [lightseekorg/tokenspeed#2567](https://github.com/lightseekorg/tokenspeed/pull/2567): Gluon decode GEMMs for TP8.

<a id="reference-9"></a>[9] [lightseekorg/tokenspeed#3711](https://github.com/lightseekorg/tokenspeed/pull/3711): BF16 skinny GEMM for the pre-expert projection.

<a id="reference-10"></a>[10] [lightseekorg/tokenspeed#3712](https://github.com/lightseekorg/tokenspeed/pull/3712): FP8 QKV projection in decode.

<a id="reference-11"></a>[11] [lightseekorg/tokenspeed#3678](https://github.com/lightseekorg/tokenspeed/pull/3678): MXFP4 route tiles.

<a id="reference-12"></a>[12] [lightseekorg/tokenspeed#3777](https://github.com/lightseekorg/tokenspeed/pull/3777): 32-route expert tiles.

<a id="reference-13"></a>[13] [lightseekorg/tokenspeed#3759](https://github.com/lightseekorg/tokenspeed/pull/3759): multi-request FP8 extend launches.

<a id="reference-14"></a>[14] [lightseekorg/tokenspeed#3233](https://github.com/lightseekorg/tokenspeed/pull/3233): Muse Spark decode monokernels.

<a id="reference-15"></a>[15] [lightseekorg/tokenspeed#3280](https://github.com/lightseekorg/tokenspeed/pull/3280): two requests a launch.

<a id="reference-16"></a>[16] [lightseekorg/tokenspeed#3763](https://github.com/lightseekorg/tokenspeed/pull/3763): `--prefill-interval-min-decoding`.
