# Muse Spark on AMD Instinct MI355X: Faster Agentic Inference with TokenSpeed

> **Draft only: provisional results.** The benchmark values for TokenSpeed in
> Figure 1 and the appendix table are stand-ins until SemiAnalysis publishes the
> results of [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211)
> ([`data/results.json`](data/results.json)). This note must not reach
> production; see [`PUBLISH-PLAN.md`](PUBLISH-PLAN.md).

On SemiAnalysis InferenceX's AgentX benchmark, which replays real coding-agent
sessions, Muse Spark Open on AMD Instinct™ MI355X GPUs with TokenSpeed
delivers **up to 31 % faster per-user generation** than SGLang on the same
GPUs. It is ahead at all six matched concurrency points, with higher throughput
per GPU at four points and within 0.5 % at the other two.¹ The largest gains
are on eight GPUs at low concurrency; on four GPUs the two engines are within
a few percent.

**Key takeaways**

- **The result.** Up to 31 % higher interactivity (tokens per second per
  user) at matched GPU count and concurrency, with throughput per GPU higher
  at four points and within 0.5 % at the other two.¹
- **How.** Four ideas: place the experts so no token has to travel, move the
  communication between GPUs inside the kernels that compute, run a whole
  decoder layer as one kernel launch, and schedule prefill around what agents
  actually do.
- **Built on open source.** AMD engineers developed these optimizations and
  contributed them upstream to
  [TokenSpeed](https://github.com/lightseekorg/tokenspeed). All kernels
  described here are written in [Triton](https://triton-lang.org) and its
  [Gluon](https://triton-lang.org/main/gluon/) dialect, and the multi-GPU
  communication uses AMD's open-source [Iris](https://github.com/ROCm/iris)
  library.

![Throughput per GPU against interactivity for TokenSpeed and SGLang on MI355X, one curve per engine through six matched points, with the four-GPU points magnified in an inset.](figures/frontier.svg)

*Figure 1. Muse Spark Open on MI355X, AgentX: throughput per GPU against
per-user speed, TokenSpeed and SGLang at the same GPU count and concurrency. On eight GPUs TokenSpeed reaches 642 tokens/s per user at concurrency 6
(SGLang: 500) and 491 at concurrency 10 (SGLang: 373). The exact values and the
per-point differences are in the [appendix](#benchmark-results-in-full).¹*

¹ *Source: SemiAnalysis InferenceX™, AgentX benchmark, Muse Spark Open MXFP4
on AMD Instinct MI355X. SemiAnalysis independently measured and published
these results; they are not AMD internal testing. Interactivity is 1000 / p90
full-response inter-token latency in milliseconds; throughput counts input and
output tokens. Each engine runs its own submitted recipe. See
[Endnotes](#endnotes).*

## Why agentic serving is hard

A coding agent returns to the same conversation again and again: it appends
a tool result, asks for the next action, and waits. Each such conversation is
a session, and the benchmark's *concurrency* is the number of sessions running
at once. Three things follow.

- **Per-token speed is what the user feels.** An agent makes many short
  calls in a row, and each one waits for the last token of the one before.
  The benchmark's interactivity metric is strict about it: the p90 gap
  between tokens, not the average.
- **Contexts are long and mostly cached.** A turn adds a few thousand tokens
  to a conversation of hundreds of thousands. The server mostly *extends* a
  cached prompt, and that work competes with the users who are mid-answer.
- **Time to first token and time per token pull against each other.** Start a
  new prompt immediately and everyone else stalls; make it wait and that
  session starts late.

Muse Spark Open makes this demanding in a specific way. It is an
816B-parameter mixture-of-experts model with 62 layers and 256 experts per
layer, and it needs four to eight GPUs. Every layer therefore exchanges data
between GPUs several times per token. MI355X fits it well: 288 GB of HBM per
GPU holds the 816B MXFP4 checkpoint on four GPUs with room for long contexts,
extended by a host-memory KV store, and the GPU runs MXFP4 matrix operations
natively.

We serve it with a draft model (DFlash2) that proposes seven tokens per step,
which the main model verifies in one pass. A decode step is therefore small
and frequent: eight rows per request against weights of tens of megabytes. At
that size, much of the time is not arithmetic.

## Idea 1: place the experts so nothing has to travel

A mixture-of-experts model is usually spread over GPUs by giving each GPU a
subset of whole experts. The experts' inputs and results then have to move
between GPUs. With a handful of sessions that exchange is pure latency.

On eight GPUs TokenSpeed instead shards *every* expert across all of them:
each GPU holds one eighth of each expert, nothing is dispatched for the
experts, and the eight partial results are summed. Against splitting the
experts eight ways, decode is **3–5 % faster per token** at concurrency 1–8.²
On four GPUs each GPU keeps 64 whole experts, evaluates the routes that land
on them, and the GPUs combine their results.

![The eight-GPU latency layout shards every expert across all GPUs; the four-GPU throughput layout keeps 64 whole experts on each GPU.](figures/serving-layouts.svg)

*Figure 2. The two serving layouts (schematic).*

## Idea 2: put the communication inside the kernels

The straightforward way to run a model across GPUs alternates compute kernels
with collectives: project, gather, normalize, each its own launch. At decode
sizes the launches and the waits between them cost as much as the work.

[Iris](https://github.com/ROCm/iris), AMD's open-source Triton-based library
for multi-GPU programming, gives every GPU a buffer at the same address
offset, so a kernel can write straight into a peer's memory and poll its own.
That lets a compute kernel *be* the collective.

![Routing and the pre-expert activations as two chains of two launches each, then as two launches that each hold one stage of both chains.](figures/fused-boundary.svg)

*Figure 3. One boundary of a decoder layer, before and after (schematic).*

At the boundary in Figure 3, four launches become two, and that part of a
layer goes from **22.5 to 13.1 µs**.² The projection after the experts is an
even clearer case. Every GPU used to read the same 67 MB weight to compute
the same output row, then launch a second kernel to normalize it. Now each
GPU computes only its own columns and pushes them to its peers, and the same
kernel normalizes the gathered row: 15.39 → 7.57 µs.²

## Idea 3: one launch per layer

Even with those fusions, a decode step for one or two requests is a long
sequence of short kernels in each of 62 layers. What remains is the space
between kernels.

A *decode monokernel* runs a whole layer's decode step as one persistent
launch. Each stage of the layer is a set of tasks pinned to fixed groups of
GPU threads, and stages hand values to each other through tagged mailboxes
instead of kernel boundaries, so a stage can start streaming its weights
while earlier stages are still computing.

![An illustrative sequence of launches for the regular decode path, and the monokernel as one launch containing the same stages.](figures/monokernel.svg)

*Figure 4. One decoder layer's decode step (illustrative).*

At concurrency 1 on eight GPUs, on a recorded agentic workload, the time per
output token fell from **2.485 to 2.081 ms (−16 %)** with the monokernel
switched on, at the same task accuracy.² It serves one request, or two
together in one launch. On eight GPUs this is a major
contributor to the gains in Figure 1: at low concurrency every decode step
takes this path.

The monokernel, like the fused kernels above, is written in
[Gluon](https://triton-lang.org/main/gluon/), Triton's lower-level,
layout-explicit dialect. Stating layouts and memory movement explicitly is
what gives near-hardware performance on the MI355X's CDNA4 architecture from
kernel source that is still Python.

## Idea 4: schedule for what agents do

The scheduler interleaves prompt processing with generation. A fixed rule,
"after each chunk of prompt, generate for N rounds", protects users who are
mid-answer. But when only a few requests are generating, the same wait mostly
delays the next session.

TokenSpeed now applies the wait only while enough requests are generating.
Below that threshold a waiting prompt starts at once, with a cap so
generation is never starved.

![Two timelines of prefill and decode rounds: without the threshold there are 256 decode rounds between prefills; with it, one decode round separates the first two prefills.](figures/interval-rule.svg)

*Figure 5. The prompt-processing interval with and without the threshold
(schematic).*

At concurrency 28 on eight GPUs this gave **11 % more interactivity** for 1.1 %
less throughput, and the longest stall in generation fell from 25.2 s to
1.9 s. The price is a later start for some sessions: p90 time to first token
rose from 9.4 to 12.5 s.²

## The four-GPU throughput path

On four GPUs the two engines are close: TokenSpeed is 2–6 % ahead on per-user
speed, and on throughput it is 4 % ahead at one point and within half a
percent at the other two. This is where the next work is. The limits also change. With
dozens of requests in a batch, launch count matters less than memory
bandwidth: each step reads the weights of every expert the batch touches. So
the work there is about reading each weight once and making each read count:
kernels that stream a weight through the GPU a single time for all rows of a
batch, expert kernels whose tiles are sized to how many tokens an expert
actually receives, and an FP8 path for one projection in decode. The other
limit is admission, which is where the scheduling rule above earns its
throughput: at concurrency 36 it added 2.1 % at the same per-user speed.²

## Configured for latency, and configurable

These recipes are latency-optimized configurations. On eight GPUs, from concurrency 2 to 16 they run at most two requests at a time, so every decode step
takes the fastest path while further sessions queue. Sharding every expert
across all GPUs lowers time per token and raises time to first token.
Deployments that prioritize time to first token can raise the
running-request cap or choose the other expert placement; both are serving
options, not code changes.

## Try it yourself

- **Engine:** [TokenSpeed on GitHub](https://github.com/lightseekorg/tokenspeed);
  model recipes are in
  [`docs/recipes/models.md`](https://github.com/lightseekorg/tokenspeed/blob/main/docs/recipes/models.md).
- **Start a server.** This is the eight-GPU MI355X launch from the TokenSpeed
  recipe documentation, with the DFlash2 draft and an FP8 KV cache:

  <details>
  <summary><code>ts serve</code> command</summary>

  ```bash
  DEBUG_HIP_FORCE_GRAPH_QUEUES=1 DEBUG_HIP_GRAPH_BATCH_SIZE=1 ts serve \
      --model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
      --served-model-name muse-spark \
      --tp 8 \
      --moe-tp-size 8 \
      --ep-size 1 \
      --dtype bfloat16 \
      --quantization mxfp4 \
      --moe-backend gluon \
      --kv-cache-dtype fp8_e4m3 \
      --max-model-len 1048576 \
      --max-num-seqs 2 \
      --prefill-decode-interval 192 \
      --max-prefill-tokens 8192 \
      --chunked-prefill-size 8192 \
      --cudagraph-capture-sizes 1 2 3 4 5 6 8 12 16 32 64 \
      --max-cudagraph-capture-size 64 \
      --disable-prefill-graph \
      --gpu-memory-utilization 0.92 \
      --sampling-backend triton \
      --disable-kvstore \
      --kvstore-ratio 0.0 \
      --speculative-algorithm DFLASH \
      --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
      --speculative-draft-model-quantization fp8_weight_only \
      --speculative-num-steps 7 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 8 \
      --enable-speculative-sampling \
      --host 127.0.0.1 \
      --port 8000
  ```

  </details>

- **The benchmark recipe.** The benchmark's settings differ from that launch:
  they add `--decode-monokernel`, serve the draft in BF16, and set the
  running-request cap and prefill interval per concurrency (see the
  [settings table](#system-configuration)). The exact recipe, with the pinned
  nightly packages by URL and SHA256, is in
  [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211).
- **Model:** [`amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4)
  with the `RadixArk/Muse-Spark-Open-DFlash2` draft.

## Key lessons

- **Count launches, not only FLOPs.** At decode batch sizes a large share of
  the time is between kernels. Fusing a collective into its producer and
  consumer, or a whole layer into one launch, was often worth more than tuning a
  single matrix multiply.
- **Know which bits you keep.** A fusion that reproduces the summation order
  and rounding of what it replaces can be tested with exact equality. One
  that does not needs its own accuracy evidence, and the stack needs it again
  as a whole.
- **Size kernels to the workload's shapes.** Eight rows per request, experts
  that fill unevenly, prompts that are mostly cached: each of those decided a
  tile, a split or a schedule.

## What's next

The four-GPU throughput path has the most room left. Its expert kernels do
not yet use all the memory bandwidth the GPU can deliver, and several
collectives in a layer are still separate launches that can be fused the way
the others were. That work is under way upstream.

## Acknowledgements

This work is by AMD engineers, contributed upstream to TokenSpeed. Thanks to
the AMD Triton team for Gluon, AMD RAD for Iris,
the AMD Quark team for the MXFP4 checkpoint, the TokenSpeed maintainers for
their reviews, the authors of Muse Spark Open and of the DFlash2 draft model,
and SemiAnalysis for building and running InferenceX.

## Endnotes

¹ SemiAnalysis InferenceX, AgentX benchmark, Muse Spark Open MXFP4 on AMD
Instinct MI355X. SGLang:
[published snapshot of 2026-11-11](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open&date=2026-11-11&exact=true),
image `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`, recipe in
[InferenceX#4983](https://github.com/SemiAnalysisAI/InferenceX/pull/4983).
TokenSpeed: recipe in
[InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211).
Results are SemiAnalysis's, as published on the snapshot date; they may change
as either recipe is updated. The two recipes differ in more than the engine
(on eight GPUs they place the experts differently), so the comparison is
between tested recipes at matched GPU count and concurrency. The benchmark's
throughput runs use synthetic draft acceptance from its reference curve.

² TokenSpeed team measurement on AMD Instinct MI355X; setup for each number
in [Under the hood](#appendix-under-the-hood). Kernel and decode-step
measurements are not end-to-end results, and each change was measured against
its own baseline.

*[AMD performance endnotes and disclaimer: format to be supplied by legal
before publication.]*

---

## Appendix: Under the hood

This appendix gives the mechanism and the measurement setup behind each claim
above, with links to the pull requests. All numbers here are TokenSpeed team
measurements (endnote 2).

### Benchmark results in full

| GPUs | Concurrency | Interactivity, TokenSpeed vs SGLang (tokens/s per user) | Throughput, TokenSpeed vs SGLang (tokens/s per GPU) |
|---:|---:|---:|---:|
| 8 | 6 | **642.3** vs 500.0 (+28.5 %) | **5,815** vs 5,275 (+10.2 %) |
| 8 | 10 | **490.7** vs 373.1 (+31.5 %) | **9,132** vs 8,774 (+4.1 %) |
| 8 | 28 | **228.8** vs 219.8 (+4.1 %) | **22,299** vs 21,793 (+2.3 %) |
| 4 | 28 | **125.7** vs 122.7 (+2.4 %) | 40,939 vs 40,946 (−0.02 %) |
| 4 | 36 | **99.7** vs 97.1 (+2.7 %) | **46,486** vs 44,513 (+4.4 %) |
| 4 | 40 | **77.2** vs 72.5 (+6.4 %) | 48,190 vs 48,418 (−0.5 %) |

![Paired bars of TokenSpeed's change in interactivity and in throughput per GPU relative to SGLang at six matched points on MI355X.](figures/benchmark-gains.svg)

*Figure A1. The same six points as differences: TokenSpeed relative to SGLang
on each axis. Source: endnote 1.*

### The model and its two placements

Muse Spark Open has 62 decoder layers, each with attention and 256 routed
experts, eight of which run per token, and a native context of 1,048,576
tokens. [[2]](#reference-2) The checkpoint quantizes the routed experts of
layers 1–60 to MXFP4; the experts of the first and last layer, the attention
weights and the dense projections are BF16. The KV cache is FP8. With the
DFlash2 draft, a full verification pass carries eight rows per request (the
current token plus seven candidates). On the first 200 GSM8K questions at 16
concurrent requests, accuracy is 96.5 % with and without the draft, at 4.94
accepted tokens per step. [[3]](#reference-3)

*Tensor parallelism* (TP) splits each weight across GPUs; each participating
GPU process is a *rank*. *Expert parallelism* (EP) gives each GPU a subset of
whole experts.

On eight GPUs (Figure 2) every expert is sharded across all GPUs: each holds a 512-wide
slice of each expert's 4,096-wide intermediate dimension, nothing is
dispatched between GPUs for the experts, and the partial outputs are summed
before the per-route RMSNorm. Against splitting the experts eight ways, decode
time per token is 3–5 % lower at concurrency 1–8 with about 35 % more time to
first token (8k input, 1k output tokens). [[4]](#reference-4) On four GPUs
each GPU holds 64 whole experts, evaluates the routes that land on them, and
the GPUs combine their contributions.

### Communication inside the kernels

Iris, AMD's open-source Triton-based multi-GPU library, allocates a symmetric
heap on every GPU. The one-shot exchanges TokenSpeed builds on it mark an
empty mailbox slot with a reserved bit pattern, so a consumer knows a value
has arrived without a separate flag; the one payload that could collide with
it, a negative zero, is sent as zero.

- **Post-expert tail.** 15.39 → 7.57 µs for that region of a layer at one row
  on eight GPUs, in graph replay, with the same output bits apart from the
  negative-zero case. In a fixed 8k-input, 1k-output serving test, throughput
  at concurrency 1 rose 8.8 %. [[1]](#reference-1)
- **Pre-expert boundary** (Figure 3). Four launches become two: 22.5 →
  13.1 µs per layer at eight rows on eight GPUs; the BF16 layers' gather and
  RMSNorm, 17.1 → 7.2 µs. [[5]](#reference-5) The fused
  gather-normalize-quantize launch later grew from 172 to 320 rows, tested
  equal to the separate gather and quantize. [[6]](#reference-6)
- **Prefill attention output** (opt-in). Each rank sends its attention heads
  to the GPU that owns the row, and the owner runs one full projection. On
  four GPUs with 16 uncached prompts of 98k–216k tokens, time to first token
  per 24,576 prompt tokens fell from 842.2 to 763.6 ms. It costs about
  7.75 GiB per GPU and changes the summation order. [[7]](#reference-7)

Several of these reproduce the bits of the kernels they replace and are
tested with exact equality. Others move a rounding point or a summation order
within a stated bound (one BF16 unit in the last place for the fused BF16
gather and norm) and were checked with accuracy evals.

### Kernels for decode shapes

- **Dense projections on eight GPUs.** The QKV (query, key, value), output,
  pre-expert and router projections moved from library GEMM chains to Gluon
  kernels. For 1–16 rows the router's summation order depends only on the
  reduction dimension, so routing does not change with the batch size in that
  window. [[8]](#reference-8)
- **A skinny GEMM on four GPUs.** For 33–128 rows it streams each slab of the
  weight through shared memory once for all rows and rounds once at the end:
  8.06 µs against 10.91 µs for the default hipBLASLt path at 33 rows, in
  graph replay over cold weights. [[9]](#reference-9)
- **FP8 QKV in decode.** The QKV and output-gate projection of 33–128 decode
  rows runs in FP8 with per-row activation and per-channel weight scales.
  With dummy weights the decode step is 0.39–0.86 ms shorter at 48–128 rows.
  In a separate real-weight test on MI350X, GSM8K (1,319 questions, 16
  concurrent) scored 1,253 correct against 1,252 for BF16 (95 % interval of
  the difference: −0.64 to +0.79 points). [[10]](#reference-10)
- **Expert tiles.** Grouping an expert's routes into tiles cut a deferred MoE
  decode call from 281 to 197 µs at 32 rows and from 333 to 272 µs at 128,
  with byte-equal outputs. [[11]](#reference-11) The 96–256-row schedule then
  moved to 32-route tiles: 3–12 µs less per call at 96–128 rows, and 70.0 →
  72.3 tokens/s per user in a serving comparison at concurrency 40.
  [[12]](#reference-12)
- **Attention.** For 64-wide heads with BF16 output, the output gate runs in
  the store that writes the attention output. [[6]](#reference-6) For FP8
  full-attention extend, the launcher allows two work-groups per compute unit
  once the grid supplies at least four per unit: 7.3–10.2 % less kernel time
  in the measured cases, bit-identical output. [[13]](#reference-13)

![Horizontal bars of the time remaining after each change relative to before, from 42 % to 94 %, with the measured before and after values.](figures/component-gains.svg)

*Figure A2. Individual changes, each measured in isolation. Units, shapes and
baselines differ per row: the bars compare each change with its own baseline
and cannot be added up. Values are in
[`data/components.json`](data/components.json).*

### The decode monokernel

[[14]](#reference-14) Three rules keep one launch per layer safe:

- **Tags instead of clearing.** Small hand-offs are (payload, tag) pairs
  stored as one atomic 64-bit word; bulk hand-offs store plain words and then
  raise one tagged flag. The tag encodes the step and the layer, so a stale
  value can never satisfy a poll, and the scratch is never cleared.
- **Deadlock freedom from the plan.** Every work-group is resident and runs
  its tasks in plan order, and a stage only waits on regions an earlier stage
  writes.
- **Two copies across GPUs.** Regions shared between GPUs hold two copies
  that alternate every launch, so a GPU one launch ahead cannot overwrite
  what a slower one still reads.

It covers layers 1–60 for decode steps of one request, or two of equal width;
larger batches, unequal widths and prefill use the regular kernels, which
share the layer interface and cache layouts. It follows the regular path's
numerics stage by stage but does not reproduce its bits: some FP32 partial
sums add in a different order, so greedy text can diverge after a few dozen
tokens. At concurrency 1 on a recorded multi-turn agentic workload (1,800 s,
same build, only the switch different), time per output token was 2.485 ms on
the regular path and 2.081 ms with the monokernel, the decode step 7.82 and
6.43 ms, and accuracy the same on both (AIME26 28.0 of 30, NIAH 9 of 9).
[[14]](#reference-14) The two-request
numbers (9.394 → 8.869 ms at 8k context, 9.720 → 9.323 ms at 200k) compare a
build where a two-request step fell back with one where it launches.
[[15]](#reference-15)

### Scheduling

The threshold counts requests ready to decode; below it the interval is
waived, and the cap on consecutive prefill rounds still forces a decode
round. [[16]](#reference-16) The concurrency-28 comparison (one hour per arm,
eight GPUs) added the cap and the threshold together: throughput −1.1 %,
interactivity 206.2 → 228.8 tokens/s per user, longest decode stall 25.2 →
1.9 s, p90 time to first token 9.43 → 12.50 s. At concurrency 36 on four GPUs:
throughput +2.1 %, interactivity 99.8 → 99.7.

### System configuration

- **Hardware:** AMD Instinct MI355X; eight or four GPUs per server.
- **Software:** TokenSpeed `0.1.1.post20261125` with kernel
  `0.1.5.post20261125` (ROCm 7.2), kernel-amd `0.1.4.post20261125` and engine
  `0.1.1.post20261125`, built from upstream
  [`974777a4`](https://github.com/lightseekorg/tokenspeed/commit/974777a431c317bfcf3b6e6d4929e0ac6869d9cf);
  `tokenspeed-scheduler` `0.1.58`.
- **Models:** `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` with the
  `RadixArk/Muse-Spark-Open-DFlash2` draft (seven draft tokens, BF16), FP8 KV
  cache, 1M context.
- **Workload:** InferenceX AgentX. Throughput runs use synthetic draft
  acceptance with the greedy sampler; accuracy evals use real speculative
  sampling and verification.

| Layout | Concurrency | Running-request cap | Prefill/decode interval | Max consecutive prefill rounds | Decode threshold | Stream interval | Decode monokernel | Host KV store |
|---|---|---:|---:|---:|---:|---:|---|---|
| 8 GPUs, TP8 / EP1 | 1 | 1 | 0 | – | – | default | on | off |
| 8 GPUs, TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | – | – | default | on | off |
| 8 GPUs, TP8 / EP1 | 6 | 1 | 384 | – | – | 50 | on | off |
| 8 GPUs, TP8 / EP1 | 10 | 2 | 384 | – | – | 40 | on | off |
| 8 GPUs, TP8 / EP1 | 28 | 8 | 256 | 1 | 5 | 20 | on (1–2 running) | off |
| 4 GPUs, TP4 / EP4 | 28 | 13 | 96 | 1 | 7 | 20 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 36 | 20 | 80 | 1 | 6 | 20 | off | 360 GB per GPU |
| 4 GPUs, TP4 / EP4 | 40 | 80 | 48 | 1 | 2 | 20 | off | 360 GB per GPU |

`figures/render.py` regenerates every figure; Figures 1, A1 and A2 read their
values from `data/`, and the others are schematics defined in the script.

### References

<a id="reference-1"></a>[1] [lightseekorg/tokenspeed#2633](https://github.com/lightseekorg/tokenspeed/pull/2633): fused GEMV, Lamport all-gather and post-expert norm.

<a id="reference-2"></a>[2] [AMD model card](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4#model-overview) for `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`.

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
