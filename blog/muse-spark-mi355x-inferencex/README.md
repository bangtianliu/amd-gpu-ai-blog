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
(SGLang: 500) and 491 at concurrency 10 (SGLang: 373). The exact values are in the
[appendix](#benchmark-results-in-full).¹*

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
in the [appendix](#how-each-number-in-the-article-was-measured). Kernel and decode-step
measurements are not end-to-end results, and each change was measured against
its own baseline.

*[AMD performance endnotes and disclaimer: format to be supplied by legal
before publication.]*

---

## Appendix: Under the hood

Everything below is detail the main text leaves out: the exact benchmark
values, how each quoted number was measured, further kernel work, and the
configuration. Numbers other than the benchmark table are TokenSpeed team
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

Source: endnote 1.

### How each number in the article was measured

| Number | Setup | Source |
|---|---|---|
| Expert placement: decode 3–5 % faster per token | Eight GPUs, concurrency 1–8, 8k input and 1k output tokens, against splitting the experts eight ways. Time to first token is about 35 % higher. | [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561) |
| Pre-expert boundary: 22.5 → 13.1 µs | One layer, eight GPUs, eight decode rows. Router logits agree within a small relative tolerance. | [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120) |
| Post-expert projection: 15.39 → 7.57 µs | One layer, eight GPUs, one decode row, graph replay. Same output bits, except that a negative zero reaches the norms as zero. | [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633) |
| Monokernel: 2.485 → 2.081 ms per output token | Eight GPUs, concurrency 1, recorded multi-turn agentic workload, 1,800 s, same build with only the switch different. Decode step 7.82 → 6.43 ms. Accuracy the same (AIME26 28.0 of 30, NIAH 9 of 9). | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| Scheduling: +11 % interactivity, −1.1 % throughput | Eight GPUs, concurrency 28, one hour per arm; the cap on consecutive prefill rounds and the threshold added together. Interactivity 206.2 → 228.8; longest decode stall 25.2 → 1.9 s; p90 time to first token 9.43 → 12.50 s. | [#3763](https://github.com/lightseekorg/tokenspeed/pull/3763) |
| Scheduling: +2.1 % throughput | Four GPUs, concurrency 36, one hour per arm. Interactivity 99.8 → 99.7. | [#3763](https://github.com/lightseekorg/tokenspeed/pull/3763) |

### More about the monokernel

Three rules keep one launch per layer safe:

- **Tags instead of clearing.** Small hand-offs are (payload, tag) pairs
  stored as one atomic 64-bit word; bulk hand-offs store plain words and then
  raise one tagged flag. The tag encodes the step and the layer, so a stale
  value can never satisfy a poll, and the scratch is never cleared.
- **Deadlock freedom from the plan.** Every group of threads is resident and
  runs its tasks in plan order, and a stage only waits on regions an earlier
  stage writes.
- **Two copies across GPUs.** Regions shared between GPUs hold two copies
  that alternate every launch, so a GPU one launch ahead cannot overwrite
  what a slower one still reads.

It covers layers 1–60 for decode steps of one request, or two of equal width
([#3280](https://github.com/lightseekorg/tokenspeed/pull/3280)); larger batches, unequal widths and prompt processing use the
regular kernels, which share the layer interface and cache layouts. It follows
the regular kernels' numerics stage by stage but does not reproduce their
bits: some FP32 partial sums add in a different order, so greedy text can
diverge after a few dozen tokens, with the same task accuracy.

### Further kernel work

Changes the main text does not cover, each with its own measurement:

- **Dense projections on eight GPUs** moved from library GEMM chains to Gluon
  kernels; for 1–16 rows the router's summation order no longer depends on
  the batch size. [#2567](https://github.com/lightseekorg/tokenspeed/pull/2567)
- **A weight-streaming GEMM on four GPUs** for 33–128 rows: 8.06 µs against
  10.91 µs for the default hipBLASLt path at 33 rows, cold weights. [#3711](https://github.com/lightseekorg/tokenspeed/pull/3711)
- **FP8 for one projection in decode** (query, key, value and output gate,
  33–128 rows): the decode step is 0.39–0.86 ms shorter at 48–128 rows with
  dummy weights. On MI350X with real weights, GSM8K scored 1,253 of 1,319
  against 1,252 for BF16. [#3712](https://github.com/lightseekorg/tokenspeed/pull/3712)
- **Expert tiles sized to their routes:** a four-GPU expert call went from
  281 to 197 µs at 32 rows and from 333 to 272 µs at 128, byte-equal
  ([#3678](https://github.com/lightseekorg/tokenspeed/pull/3678)); 32-route tiles then moved interactivity at concurrency 40
  from 70.0 to 72.3 tokens/s per user ([#3777](https://github.com/lightseekorg/tokenspeed/pull/3777)).
- **Attention on unequal requests:** extending cached prompts of different
  lengths in one batch takes 7.3–10.2 % less kernel time, bit-identical.
  [#3759](https://github.com/lightseekorg/tokenspeed/pull/3759)
- **Prompt-processing attention output** (opt-in): time to first token per
  24,576 prompt tokens fell from 842.2 to 763.6 ms on four GPUs with 98k–216k
  token prompts, for about 7.75 GiB more memory per GPU. [#3693](https://github.com/lightseekorg/tokenspeed/pull/3693)
- **Larger fused gather and in-kernel output gate.** [#3683](https://github.com/lightseekorg/tokenspeed/pull/3683), [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675)

### System configuration

- **Hardware:** AMD Instinct MI355X; eight or four GPUs per server.
- **Software:** TokenSpeed `0.1.1.post20261125` with kernel
  `0.1.5.post20261125` (ROCm 7.2), kernel-amd `0.1.4.post20261125` and engine
  `0.1.1.post20261125`, built from upstream
  [`974777a4`](https://github.com/lightseekorg/tokenspeed/commit/974777a431c317bfcf3b6e6d4929e0ac6869d9cf);
  `tokenspeed-scheduler` `0.1.58`.
- **Model:** [`amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4#model-overview):
  62 layers, 256 routed experts per layer with eight active per token,
  1,048,576-token context. The routed experts of layers 1–60 are MXFP4; the
  first and last layers' experts, attention and the dense projections are
  BF16; the KV cache is FP8.
- **Draft:** `RadixArk/Muse-Spark-Open-DFlash2`, seven draft tokens, BF16. On
  the first 200 GSM8K questions at 16 concurrent requests, accuracy is 96.5 %
  with and without it, at 4.94 accepted tokens per step. [#2891](https://github.com/lightseekorg/tokenspeed/pull/2891)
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

TP is tensor parallelism (each weight split across GPUs) and EP is expert
parallelism (whole experts per GPU). `figures/render.py` regenerates every
figure; Figure 1 reads its values from `data/results.json`.
