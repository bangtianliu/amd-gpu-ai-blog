# Optimizing Muse Spark Inference on AMD Instinct MI355X GPUs with TokenSpeed

> **Provisional results.** The table and Figure 1 below are written for the
> published InferenceX results of
> [#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211). Until that
> sweep publishes, the TokenSpeed values are stand-ins from our own runs
> ([`data/results.json`](data/results.json)) and must not be quoted as
> SemiAnalysis results. Remove this note when the values are replaced.

On an eight-GPU Muse Spark server, at one decode row, every GPU used to read
the same 67 MB weight to compute the same output row, and then launch a second
kernel to normalize it. Splitting that projection across the GPUs and moving
their exchange inside the kernel cut that region of a layer from **15.39 to
7.57 µs**. [[1]](#reference-1)

That pattern runs through this work. Muse Spark Open is an 816B-parameter
mixture-of-experts model, and one decoder layer exchanges data with the other
GPUs several times per token. Agentic serving adds a second constraint: users
wait on every generated token, in conversations hundreds of thousands of
tokens long. Much of the time we recovered was between kernels: launches,
values written to memory only to be read back, collectives that waited for a
kernel to finish before they could start.

On InferenceX's AgentX benchmark, the TokenSpeed recipes on MI355X are ahead of
the SGLang recipes on interactivity at all six matched points, and on
throughput per GPU at four of them, with the other two within 0.5 %.
[[2]](#reference-2)

| GPUs | Concurrent sessions | Interactivity, TokenSpeed vs SGLang (tokens/s per user) | Throughput, TokenSpeed vs SGLang (tokens/s per GPU) |
|---:|---:|---:|---:|
| 8 | 6 | **642.3** vs 500.0 (+28.5 %) | **5,815** vs 5,275 (+10.2 %) |
| 8 | 10 | **490.7** vs 373.1 (+31.5 %) | **9,132** vs 8,774 (+4.1 %) |
| 8 | 28 | **228.8** vs 219.8 (+4.1 %) | **22,299** vs 21,793 (+2.3 %) |
| 4 | 28 | **125.7** vs 122.7 (+2.4 %) | 40,939 vs 40,946 (−0.02 %) |
| 4 | 36 | **99.7** vs 97.1 (+2.7 %) | **46,486** vs 44,513 (+4.4 %) |
| 4 | 40 | **77.2** vs 72.5 (+6.4 %) | 48,190 vs 48,418 (−0.5 %) |

![Interactivity against throughput per GPU for TokenSpeed and SGLang at matched GPU count and concurrency, in two panels: 8 GPUs and 4 GPUs.](figures/frontier.svg)

*Figure 1. TokenSpeed and SGLang recipes at the same GPU count and
concurrency. Interactivity is 1000 / p90 full-response inter-token latency in
milliseconds; throughput counts input and output tokens. The two panels have
independent axes, and the lines only join measured points.*

*Source for the table and Figure 1: SemiAnalysis InferenceX, AgentX benchmark,
Muse Spark Open MXFP4 on AMD Instinct MI355X (SGLang: published snapshot of
2026-11-11; TokenSpeed: see the note at the top). SemiAnalysis independently
measured and published these results; they are not AMD internal testing.*

**Measurement scope:** the two engines run their own submitted recipes. On
eight GPUs they place the experts differently (SGLang splits them across the
GPUs; TokenSpeed shards each one, see below). The benchmark's throughput runs
use synthetic draft acceptance from its reference curve; its accuracy evals
verify for real. The component numbers in the rest of this article are our own
kernel, decode-step or serving measurements from the pull request that made
each change, on MI355X unless stated. A kernel speedup is not an end-to-end
speedup, and the changes were measured against different baselines.

## The workload, the model, and two ways to place it

AgentX replays multi-turn coding-agent sessions. Each turn appends tool
output to a long conversation and asks for the next action, so the server
mostly *extends* a cached prompt by a few thousand tokens (prefill) and then
generates (decode) while the user waits.

Muse Spark Open has 62 decoder layers, each with attention and a
mixture-of-experts block of 256 routed experts, eight of which run per token,
and a native context of 1,048,576 tokens. [[3]](#reference-3) The checkpoint
we serve, `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`, quantizes the routed
experts of layers 1–60 to MXFP4; the experts of the first and last layer, the
attention weights and the dense projections are BF16. We store the KV cache in
FP8.

A draft model, DFlash2, reads the target's hidden states at a few layers and
proposes seven tokens per step; the target checks them in one pass. A full
verification pass therefore carries **eight rows per request**: the current
token plus seven candidates, so 16 requests are 128 rows. On the first 200
GSM8K questions at 16 concurrent requests, accuracy is 96.5 % with and without
the draft, at 4.94 accepted tokens per step. [[4]](#reference-4)

Two terms recur below. *Tensor parallelism* (TP) splits each weight across
GPUs, so every GPU computes a slice of every layer; each participating GPU
process is a *rank*. *Expert parallelism* (EP) instead gives each GPU a subset
of whole experts.

Agentic serving asks for two different things. With a handful of sessions,
the goal is the shortest possible decode step. With dozens, it is tokens per
GPU at a per-user speed people still accept. We serve the two with different
placements of the same model.

![The eight-GPU latency layout shards every expert across all GPUs; the four-GPU throughput layout keeps 64 whole experts on each GPU.](figures/serving-layouts.svg)

*Figure 2. The two serving layouts. Schematic: four of the 256 expert slices
are drawn per GPU on the left.*

On the latency path we shard *every* expert across all eight GPUs: each holds
a 512-wide slice of each expert's 4,096-wide intermediate dimension, nothing
is dispatched between GPUs for the experts, and the eight partial outputs are
summed before the per-route RMSNorm. Against splitting the experts eight
ways, decode time per token is **3–5 % lower at 1–8 sessions**, at the price
of about 35 % more time to first token. [[5]](#reference-5)

The throughput path uses four GPUs with 64 whole experts each. Every GPU
evaluates the routes that land on its own experts and the GPUs combine their
contributions; attention stays tensor-parallel.

## Communication belongs inside the kernels

Every layer exchanges data between GPUs several times: the attention output,
the gather of the sharded pre-expert projection, the expert sums, the
post-expert projection. The straightforward implementation makes each
exchange its own collective between two compute kernels. At eight rows that
structure dominates: gathering the pre-expert shards and normalizing them
took 17.1 µs as two steps and 7.2 µs as one. [[6]](#reference-6)

TokenSpeed's Iris layer allocates a symmetric heap on every GPU, so a buffer
has the same offset on every rank, and a kernel can store straight into a
peer's memory and poll its own. The one-shot exchanges below mark an empty
mailbox slot with a reserved bit pattern, so a consumer knows a value has
arrived without a separate flag or a lock. (The one payload that could collide
with it, a negative zero, is sent as zero.)

That lets a compute kernel *be* the collective. The pre-expert boundary shows
the shape of it:

![Routing and the pre-expert activations as two chains of two launches each, then as two launches that each hold one stage of both chains.](figures/fused-boundary.svg)

*Figure 3. The pre-expert boundary on eight GPUs at 8–16 decode rows
(schematic). The router's programs run beside the pre-expert projection, and
the per-row top-k programs join the launch that gathers, normalizes and
quantizes.*

- **The post-expert tail.** Each rank projects only its own output columns,
  pushes them to every rank's mailbox, and the last program applies the
  post-norm, the gated residual and the next layer's input norm: 15.39 →
  7.57 µs for that region at one row in graph replay, with the same output
  bits apart from the negative-zero case. In a fixed 8k-input, 1k-output
  serving test, throughput at one session rose 8.8 %. [[1]](#reference-1)
- **The pre-expert boundary.** Four launches become two: 22.5 → 13.1 µs per
  layer at eight rows on eight GPUs. [[6]](#reference-6) The fused
  gather-normalize-quantize launch later grew from 172 to 320 rows, tested
  equal to the separate gather and quantize. [[7]](#reference-7)
- **Prefill attention output** (opt-in). Instead of a partial output
  projection on every rank followed by a reduce-scatter, each rank sends its
  attention heads to the GPU that owns the row, and the owner runs one full
  projection. On four GPUs, with 16 uncached prompts of 98k–216k tokens, time
  to first token per 24,576 prompt tokens fell from 842.2 to 763.6 ms. It
  costs about 7.75 GiB per GPU for the full projection and changes the
  summation order. [[8]](#reference-8)

How each fusion was validated depends on what it changes. Several reproduce
the bits of the kernels they replace and are tested with exact equality (the
post-expert tail, the 320-row gather, the all-reduce and attention changes
below). Others move a rounding point or a summation order within a stated
bound, such as one BF16 unit in the last place for the fused BF16 gather and
norm, and were checked with accuracy evals instead.

## Kernels for the shapes decode actually hits

With eight rows per request, decode multiplies a few dozen rows by weights of
tens of megabytes. The weight read dominates, and a GEMM tuned for large
batches leaves memory bandwidth unused.

**Dense projections.** On the latency path, the QKV (query, key and value),
output, pre-expert and router projections moved from library GEMM chains to
Gluon kernels. For 1–16 rows the router's summation order depends only on the
reduction dimension, so routing does not change with the batch size in that
window. [[9]](#reference-9) On the throughput path, a "skinny" GEMM for 33–128
rows streams each slab of the weight through shared memory once for all rows,
splits the inner dimension across programs, and rounds once at the end. For
the pre-expert projection at 33 rows, in graph replay over cold weights, it
takes 8.06 µs against 10.91 µs for the default hipBLASLt path.
[[10]](#reference-10) The QKV and output-gate projection of 33–128 decode rows
goes one step further and runs in FP8, with per-row activation scales and
per-channel weight scales, in decode only. Measured with dummy weights, the
decode step is 0.39–0.86 ms shorter at 48–128 rows; in a separate real-weight
test on MI350X, GSM8K (1,319 questions, 16 concurrent) scored 1,253 correct
against 1,252 for BF16, a difference inside the 95 % interval of −0.64 to
+0.79 points. [[11]](#reference-11)

**Experts.** With whole experts on four GPUs, the number of routes an expert
receives grows with the batch, and each extra tile of routes reads the
expert's weights again. Grouping an expert's routes into tiles cut a deferred
MoE decode call from 281 to 197 µs at 32 rows and from 333 to 272 µs at 128,
with byte-equal outputs. [[12]](#reference-12) Because popular experts exceed
16 routes from about 96 rows, the 96–256-row schedule now uses 32-route tiles:
3–12 µs less per call at 96–128 rows, and in a serving comparison at 40
sessions, 70.0 → 72.3 tokens/s per user. [[13]](#reference-13)

**Attention.** In decode, for 64-wide heads with BF16 output, the output gate
runs in the store that writes the attention output, and a draft block's rows
read their shared keys once. [[7]](#reference-7) Agentic prefill is mostly
*extend*, with very different cached lengths in one batch. For FP8
full-attention extend, the launcher now allows two work-groups per compute
unit once the grid supplies at least four per unit, so new work-groups start
as earlier ones finish: 7.3–10.2 % less kernel time in the measured cases,
with bit-identical output. [[14]](#reference-14)

![Horizontal bars of the time remaining after each change relative to before, from 42 % to 94 %, with the measured before and after values.](figures/component-gains.svg)

*Figure 4. Individual changes, each measured in isolation by its own pull
request. Units, shapes and baselines differ per row, so each bar compares a
change with its own baseline, not with the other rows. The values are in
[`data/components.json`](data/components.json).*

**What bounds the throughput path.** At dozens of sessions on four GPUs, two
things set the result, and neither is launch count. The first is memory
bandwidth: each decode step reads the weights of every expert that receives a
route, and with whole experts per GPU that read grows with how many distinct
experts the batch touches, not with how many rows it has. Larger tiles and
fewer passes over a weight help; a faster multiply does not. The second is
admission. Every prompt that prefills pauses the decoding requests, and every
request that waits to prefill is not generating, so throughput and per-user
speed are traded against each other by the scheduler, which is where the last
section picks up.

## One launch per layer

After all of that, a decode step for one or two requests is still a long
sequence of short kernels per layer, 62 layers deep. What is left is the
space between them.

A decode monokernel runs a whole layer's decode step as **one persistent
launch**. [[15]](#reference-15) Every stage of the layer becomes a set of
tasks pinned to fixed work-groups. Stages hand values to each other through
mailboxes in a scratch buffer, so a stage can start streaming its weights
while the stages before it are still computing.

![An illustrative sequence of launches for the regular decode path, and the monokernel as one launch containing the same stages.](figures/monokernel.svg)

*Figure 5. One decoder layer's decode step. Illustrative: the regular path's
boxes stand for launches, not their exact grouping or durations.*

Three rules keep this safe:

- **Tags instead of clearing.** Small hand-offs are (payload, tag) pairs
  stored as one atomic 64-bit word; bulk hand-offs store plain words and then
  raise one tagged flag. The tag encodes the step and the layer, so a value
  left over from an earlier layer can never satisfy a poll, and the scratch is
  never cleared.
- **Deadlock freedom from the plan.** Every work-group is resident and runs
  its tasks in plan order, and a stage only waits on regions an earlier stage
  writes. The plan checks this when it is built.
- **Two copies across GPUs.** The scratch lives on the Iris heap; regions
  shared between GPUs hold two copies that alternate every launch, so a GPU
  one launch ahead cannot overwrite what a slower one still reads.

The monokernel covers layers 1–60 (the first and last layer keep the regular
kernels) for decode steps of one request, or two requests of equal width.
Larger batches, unequal widths and prefill fall back to the regular path,
which works because both paths share the layer interface and the cache
layouts. It follows the regular path's numerics stage by stage, but it does
not reproduce its bits: some FP32 partial sums add in a different order, so
greedy text can diverge from the regular path's after a few dozen tokens. The
accuracy evals we ran on both paths agree.

Serving two requests in one 16-row launch, where the earlier build fell back
to the regular path, shortened the decode step from 9.394 to 8.869 ms at 8k
context and from 9.720 to 9.323 ms at 200k. [[16]](#reference-16)

## Scheduling for agentic traffic

The last piece is not a kernel. The scheduler interleaves prefill chunks with
decode rounds: with an interval of N it runs up to N decode rounds after each
prefill chunk, which protects the users who are mid-answer. But when only a
few requests are decoding, the same wait mostly delays the next session's
prompt.

The rule we added owes the interval only while enough requests are ready to
decode. Below that threshold waiting prompts prefill at once, and a cap on
consecutive prefill rounds still forces a decode round in between.
[[17]](#reference-17)

![Two timelines of prefill and decode rounds: without the threshold there are 256 decode rounds between prefills; with it, one decode round separates the first two prefills.](figures/interval-rule.svg)

*Figure 6. The prefill interval with and without a decode-count threshold
(schematic).*

In our one-hour comparison at 28 sessions on eight GPUs, adding the cap and
the threshold traded 1.1 % of throughput for **11 % more interactivity**
(206.2 → 228.8 tokens/s per user). The longest decode stall dropped from
25.2 s to 1.9 s, while p90 time to first token rose from 9.43 to 12.50 s. At
36 sessions on four GPUs the threshold added 2.1 % throughput at essentially
the same per-user speed (99.8 → 99.7).

The latency recipes make one more scheduling choice: from 2 to 16 sessions
they run at most two requests at a time (one at 6 sessions), so every decode
step takes the monokernel and further sessions queue. That lowers time per
token at the cost of time to first token, a trade specific to these recipes
and this benchmark's metrics.

## What did not work

Not every idea survived measurement. Three that looked right on paper:

- **Splitting a decode batch into two overlapped halves.** Running half the
  rows while the other half's weights stream in hides latency, but each half
  reads the weights again, and at these shapes the second read costs more than
  the overlap hides.
- **Prefetching weights ahead of the kernel that needs them.** The kernels
  already stream their weights at close to what the memory system delivers, so
  an earlier prefetch had almost nothing left to save.
- **Sharding the post-expert projection by columns at larger batches.** It
  wins at one row, where it removes a redundant weight read on every GPU. As
  the batch grows, the gather it adds grows with it and overtakes the saving.

The common thread is the same as for the changes that worked: at these batch
sizes the weight read is the budget, and anything that adds a pass over a
weight, or an exchange that scales with rows, has to buy more than it costs.

## What carried over

Three habits did most of the work, and none is specific to this model:

- **Count launches, not only FLOPs.** At decode batch sizes a large share of
  the time is between kernels. Fusing a collective into its producer and
  consumer, or a whole layer into one launch, was worth as much as making any
  one GEMM faster.
- **Know which bits you keep.** A fusion that reproduces the summation order
  and rounding of what it replaces can be tested with exact equality. One
  that does not needs its own accuracy evidence, and the stack needs it again
  as a whole.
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
- **Workload:** InferenceX AgentX, multi-turn agentic sessions. Throughput
  runs use synthetic draft acceptance from the benchmark's DFlash2 reference
  curve with the greedy sampler; accuracy evals use real speculative sampling
  and verification.

Per-concurrency serving settings of the TokenSpeed recipe:

| Layout | Sessions | Running-request cap | Prefill/decode interval | Max consecutive prefill rounds | Decode threshold | Stream interval | Decode monokernel | Host KV store |
|---|---|---:|---:|---:|---:|---:|---|---|
| 8 GPUs, TP8 / EP1 | 1 | 1 | 0 | – | – | default | on | off |
| 8 GPUs, TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | – | – | default | on | off |
| 8 GPUs, TP8 / EP1 | 6 | 1 | 384 | – | – | 50 | on | off |
| 8 GPUs, TP8 / EP1 | 10 | 2 | 384 | – | – | 40 | on | off |
| 8 GPUs, TP8 / EP1 | 28 | 8 | 256 | 1 | 5 | 20 | on (1–2 running) | off |
| 4 GPUs, TP4 / EP4 | 28 | 13 | 96 | 1 | 7 | 20 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 36 | 20 | 80 | 1 | 6 | 20 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 40 | 80 | 48 | 1 | 2 | 20 | off | 360 GB per GPU |

The complete recipe, with the server command and pinned package hashes, is in
the InferenceX submission. [[2]](#reference-2) `figures/render.py` regenerates
every figure; Figures 1 and 4 read their values from `data/`, and the other
four are schematics defined in the script.

## References

<a id="reference-1"></a>[1] [lightseekorg/tokenspeed#2633](https://github.com/lightseekorg/tokenspeed/pull/2633): fused GEMV, Lamport all-gather and post-expert norm.

<a id="reference-2"></a>[2] SemiAnalysis InferenceX, AgentX benchmark, Muse Spark Open MXFP4 on MI355X. SGLang: [published snapshot of 2026-11-11](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open&date=2026-11-11&exact=true), recipe in [InferenceX#4983](https://github.com/SemiAnalysisAI/InferenceX/pull/4983). TokenSpeed: recipe in [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211). Values are in [`data/results.json`](data/results.json).

<a id="reference-3"></a>[3] [AMD model card](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4#model-overview) for `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`.

<a id="reference-4"></a>[4] [lightseekorg/tokenspeed#2891](https://github.com/lightseekorg/tokenspeed/pull/2891): serving Muse Spark with a DFlash2 draft.

<a id="reference-5"></a>[5] [lightseekorg/tokenspeed#2561](https://github.com/lightseekorg/tokenspeed/pull/2561): tensor-parallel experts (TP8 with EP1) on Iris collectives; measured with 8k input and 1k output tokens.

<a id="reference-6"></a>[6] [lightseekorg/tokenspeed#3120](https://github.com/lightseekorg/tokenspeed/pull/3120): fused decode layer boundaries.

<a id="reference-7"></a>[7] [lightseekorg/tokenspeed#3683](https://github.com/lightseekorg/tokenspeed/pull/3683) and [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675): fused gather to 320 rows; in-kernel output gate and the TP4 Lamport two-shot all-reduce.

<a id="reference-8"></a>[8] [lightseekorg/tokenspeed#3693](https://github.com/lightseekorg/tokenspeed/pull/3693): owned attention output by all-to-all.

<a id="reference-9"></a>[9] [lightseekorg/tokenspeed#2567](https://github.com/lightseekorg/tokenspeed/pull/2567): Gluon decode GEMMs for TP8.

<a id="reference-10"></a>[10] [lightseekorg/tokenspeed#3711](https://github.com/lightseekorg/tokenspeed/pull/3711): BF16 skinny GEMM for the pre-expert projection.

<a id="reference-11"></a>[11] [lightseekorg/tokenspeed#3712](https://github.com/lightseekorg/tokenspeed/pull/3712): FP8 QKV projection in decode.

<a id="reference-12"></a>[12] [lightseekorg/tokenspeed#3678](https://github.com/lightseekorg/tokenspeed/pull/3678): MXFP4 route tiles.

<a id="reference-13"></a>[13] [lightseekorg/tokenspeed#3777](https://github.com/lightseekorg/tokenspeed/pull/3777): 32-route expert tiles.

<a id="reference-14"></a>[14] [lightseekorg/tokenspeed#3759](https://github.com/lightseekorg/tokenspeed/pull/3759): multi-request FP8 extend launches.

<a id="reference-15"></a>[15] [lightseekorg/tokenspeed#3233](https://github.com/lightseekorg/tokenspeed/pull/3233): Muse Spark decode monokernels.

<a id="reference-16"></a>[16] [lightseekorg/tokenspeed#3280](https://github.com/lightseekorg/tokenspeed/pull/3280): two requests a launch.

<a id="reference-17"></a>[17] [lightseekorg/tokenspeed#3763](https://github.com/lightseekorg/tokenspeed/pull/3763): `--prefill-interval-min-decoding`.
