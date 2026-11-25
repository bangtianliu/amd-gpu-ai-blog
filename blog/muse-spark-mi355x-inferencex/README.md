# Advancing Muse Spark Open Agentic Inference on AMD Instinct MI355X GPUs with TokenSpeed

> **Draft.** The benchmark results are the ones SemiAnalysis published on
> InferenceX on November 25, 2026, after
> [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211)
> merged. Figure 1 compares hardware from several vendors and needs legal
> review before external publication. See `PUBLISH-PLAN.md`.

*645 output tokens/s per user at concurrency 6 on eight MI355X GPUs and
48,868 total tokens/s per GPU at concurrency 40 on four MI355X GPUs on the
InferenceX AgentX workload.¹*

On SemiAnalysis InferenceX's
[AgentX](https://inferencex.semianalysis.com/infx/agentx) benchmark, TokenSpeed
establishes a new measured throughput–interactivity frontier for Muse Spark Open on
AMD Instinct™ MI355X GPUs, from latency-first serving on eight GPUs to
throughput-first serving on four. The result comes from co-designing expert
placement, multi-GPU communication, fused Gluon kernels and agent-aware scheduling
as one serving system.¹

## The result: a new AgentX frontier on MI355X

Agentic inference is not a single throughput number. A coding agent returns to a
long conversation again and again, adds a tool result, and waits for the next
action. A useful serving system has to process that combined workload efficiently
without making each user wait through long gaps between tokens. InferenceX captures
the trade-off by plotting how much work the hardware delivers against
interactivity: output tokens per second per user, calculated as the reciprocal of
the 90th-percentile full-response inter-token latency. Figure 1 is its chart for
Muse Spark Open. Its vertical axis is total tokens per $1 of total cost of
ownership (TCO), which is total token throughput divided by InferenceX's
estimate of what the hardware costs to own and run, and its horizontal axis is
P90 interactivity.

![InferenceX chart for Muse Spark Open: agentic total tokens per $1 of external total cost of ownership against P90 interactivity, with curves for MI355X with TokenSpeed, B200, B300, GB200 NVL72, GB300 NVL72, H200 and TPU7x.](figures/inferencex-muse-spark-open-agentx-external-tco-2026-11-25.png)

*Figure 1. Muse Spark Open agentic total tokens per $1 of total cost of
ownership (TCO) versus P90 interactivity, as charted by InferenceX on its
External TCO basis and updated November 25, 2026. The MI355X curve is
TokenSpeed; the B200, B300, GB200 NVL72, H200 and TPU7x curves are SGLang and
the GB300 NVL72 curve is Dynamo with SGLang. The InferenceX TCO model assumes,
per chip-hour when owning at large hyperscaler volume, $1.50 for MI355X, $1.73
for B200, $2.26 for B300, $1.86 for GB200, $2.31 for GB300, $1.22 for H200 and
$1.21 for TPU7x. InferenceX marks the TPU7x curve as an official preview whose
results may change. GPU count, concurrency and other settings differ between
points. The vertical axis is tokens per dollar, a different metric from the
throughput per GPU used in the [appendix table](#benchmark-results-in-full).*

*Source: [SemiAnalysis InferenceX™](https://inferencex.semianalysis.com/infx/inference/muse-spark-open),
AgentX, chart of November 25, 2026, reproduced unmodified. SemiAnalysis ran
and published these benchmarks and the TCO model; they are separate from AMD
internal measurements. Cross-hardware comparison: for legal review before
external publication.¹*

**Highlights**

- **A new MI355X frontier.** TokenSpeed is ahead of the published baseline on both
  interactivity and total throughput per GPU at all six matched operating points:
  by 2.5–30% on interactivity and by 0.5–13% on throughput.¹

- **High interactivity at low concurrency.** On eight MI355X GPUs, TokenSpeed
  reaches 645 output tokens/s per user at concurrency 6 and 485 at concurrency
  10.¹

- **High throughput with more interactivity.** On four GPUs at concurrency 40,
  TokenSpeed processes 48,868 total tokens/s per GPU at 79 output tokens/s per user,
  about 8% higher interactivity than the matched baseline.¹

- **Optimizations span the stack.** Tensor-parallel experts avoid expert token
  dispatch in the latency-oriented layout. Fused collectives, a persistent kernel
  for each eligible decode layer, and agent-aware scheduling reduce overhead across
  the serving path.

- **Open source.** AMD engineers developed these optimizations and contributed them
  upstream to [TokenSpeed](https://github.com/lightseekorg/tokenspeed); they build
  on [Triton](https://triton-lang.org/)/Gluon, and AMD’s open-source
  [Iris](https://github.com/ROCm/iris) library.

*Benchmark numbers in these highlights: SemiAnalysis InferenceX™, AgentX. They are
SemiAnalysis’s own testing, separate from AMD internal measurements.¹*

## Agentic workload characteristics

An agent session is a multi-turn conversation: each turn appends a tool result to
the history and asks the model for the next action. Most of each prompt is a prefix
that is already in the KV cache, so prefill runs as an *extend*, in which the GEMMs
process only the new tokens while attention reads the full cached context. Prefix
reuse avoids re-projecting the cached tokens, while attention still reads the cached
keys and values.

Once the prompt is processed, decode time is what the agent sees. Its calls are serialized, so each step
starts only after the last token of the previous one, and per-user token latency,
including its tail, determines how fast a task completes. AgentX, which replays
recorded coding-agent sessions, reflects this by scoring interactivity at the 90th
percentile of inter-token latency. The same metric exposes the main source of tail
latency: new turns arrive while other sessions are generating, and every extend
scheduled between decode steps delays the next token of the running requests.
Serving agents well therefore requires two things: short decode steps, and control
over when extends may interrupt them.

How short a decode step can be depends on the model and on speculative decoding.
Muse Spark Open is a mixture-of-experts (MoE) model with 816B total and 42B active
parameters. Its 62 layers are all MoE layers with 256 routed experts and top-8
routing, and its grouped-query attention uses a 2,048-token sliding window in 46
layers and full attention in the other 16. On four or eight MI355X GPUs, the routed
experts in layers 1–60 use MXFP4. Experts in the first and last layers and the
remaining checkpoint weights use BF16.

Decode uses the DFlash2 draft model, which proposes seven tokens per step; the
target model verifies them together with the current token in one forward pass. A
full verification step therefore contributes eight logical rows per request. At this
size the GEMMs run far below the compute-to-bandwidth ratio of MI355X: the 67 MB
BF16 post-expert projection performs about 8 FLOP per weight byte. Decode time is
instead set by weight reads, kernel launch overhead and inter-GPU latency. The
following sections reduce these costs in turn, starting with how the model is split
across GPUs, and then return to the scheduling of extends.

## Parallelism strategy

An MoE layer can be split across GPUs in two ways. With expert parallelism (EP),
each GPU owns whole experts. On four GPUs with EP4, each GPU holds 64 of the 256
experts. In the tested replicated decode path, each GPU computes the routes for its
own experts, and the GPUs reduce the resulting contributions.

With tensor parallelism (TP) for the experts, each GPU holds a slice of every
expert. With attention TP8 and MoE TP8/EP1 on eight GPUs, each GPU keeps a 512-wide
slice of each expert’s 4,096-wide intermediate dimension. Sharding every expert
eliminates expert token dispatch. Every GPU computes a partial result for each of a
token’s eight routes, and the eight partial results are summed with an all-reduce.

At low concurrency, a decode step has few rows and small exchanges can be
latency-bound. Tensor-parallel experts combine the partial expert outputs with an
all-reduce. With attention TP8 on eight GPUs, MoE TP8/EP1 lowers time per output
token by 3–5% at concurrency 1–8 versus MoE TP1/EP8. At concurrency 16, time per
token is similar and the EP8 recipe processes 2.9% more total tokens per second
(Figure 2).

![Time per output token for TP8 with EP8 and TP8 with EP1 at concurrency 1 to 16.](figures/word-draft/expert-parallelism-decode.png)

*Figure 2. Decode speed of the two eight-GPU layouts, 8k input and 1k output tokens,
median of three runs. Measured on the build of that change with fixed-length
requests; absolute times are not comparable with the later figures.²* Source: [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561)

Sharding every expert has a cost in prefill. A prompt chunk has thousands of rows,
and with expert TP every GPU originally reduced the expert outputs of all of them.
Owned-row prefill instead reduce-scatters each token’s routes to a single owner GPU,
so each GPU completes the reduction for one eighth of the tokens. This reduced time
to first token by 40% compared with reducing every token on every GPU; it remains
about 35% higher than with EP8 (Figure 3).

![Time to first token for TP8 with EP8, TP8 with EP1 summing every token, and TP8 with EP1 with owned-row prefill.](figures/word-draft/owned-row-prefill.png)

*Figure 3. Time to first token of the two eight-GPU layouts, with and without
owned-row prefill. Same benchmark setup as Figure 2.²* Source: [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561)

The eight-GPU recipes use attention TP8 and MoE TP8/EP1. At concurrency points from
2 to 16, the running-request cap is two, or one at concurrency 6. That lets eligible
decode steps take the monokernel while additional sessions queue. Changing
`--max-num-seqs` or choosing EP8 trades some decode speed for earlier admission or
shorter prefill time.

Some recipes also set a stream interval, so the server sends output tokens in
chunks instead of one at a time, which lowers streaming overhead: 50 tokens at
concurrency 6, 40 at concurrency 10, and 20 at concurrency 28 and on four GPUs.
With a cap of one and an interval of 50, the concurrency-6 recipe favours token
rate over admission. It has the highest interactivity of the sweep, above
concurrency 1, whose recipe keeps the default interval, and its p90 time to first
token is 5.8 s against 0.4 s at concurrency 1
([appendix](#benchmark-results-in-full)).

The four-GPU throughput recipes use attention TP4 and MoE TP1/EP4, with
running-request caps of 13, 20 and 80 at concurrency 28, 36 and 40. At larger batch
sizes, weight bandwidth matters more because each step reads the expert weights the
batch selects. The kernel section below describes how the EP4 path makes those reads
more efficient. [InferenceX
recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/tokenspeed/mi355x-fp4)

TP8 introduces a collective after every MoE layer, in addition to the collectives of
attention. At decode, each of these moves only a few kilobytes per row, yet the
initial implementations took 10 µs or more per call. The gather that feeds the
experts, for example, spent about 17 µs per call on two rounds of cross-GPU
synchronization to move 8 KB per row.

## Low-latency collectives with Iris

The cost of a collective this small is mostly launch and synchronization latency. A conventional implementation launches a
separate collective between compute kernels, and each one waits for the previous
kernel, synchronizes all GPUs and only then moves the data.

[Iris](https://github.com/ROCm/iris), AMD’s open-source Triton-based library for
multi-GPU programming, allocates buffers on a symmetric heap, so a kernel on one GPU
can store directly into a peer’s memory. TokenSpeed builds Lamport mailboxes on this
heap (Figure 4). Every slot starts with a sentinel, a negative-zero bit pattern;
senders write any negative zero as positive zero, so data never matches it. The
sender stores its results directly into the receiver’s slots; the receiver polls
until no sentinel remains, consumes the data and restores the sentinel. The stored
data doubles as the readiness signal, so the receiver polls the data slots directly.

![Four steps of an Iris Lamport mailbox transfer: initialize with sentinels, write to peer memory, poll, then consume and reset.](figures/word-draft/iris-mailbox.png)

*Figure 4. One transfer through a Lamport mailbox on the Iris symmetric heap. S
marks a sentinel slot, x0–x3 data. GPU A stores into GPU B’s slots (step 2); GPU B
polls until no sentinel remains (step 3), then consumes the data and restores the
sentinels (step 4).*

Mailboxes let compute kernels send their own results, which removes separate
collective launches at the layer boundaries (Figure 5). In the post-expert
projection, each GPU computes one eighth of the output columns, pushes them to all
peers and applies the norms in the same launch, instead of every GPU running the
full 67 MB GEMV followed by a norm kernel. The step drops from 15.39 to 7.57 µs per
layer. Before the experts, the router and the pre-expert projection now share two
launches instead of four, which brings that boundary from 22.5 to 13.1 µs. The
standalone BF16 all-reduce also runs on mailboxes and drops from 12.7 to 4.8 µs at
eight rows.

![Before and after timings for the pre-expert boundary, post-expert projection, and TP8 all-reduce.](figures/word-draft/collective-latency.png)

*Figure 5. Collective and layer-boundary latency per layer, eight MI355X GPUs, graph
replay.²* Source: [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120),
[#2633](https://github.com/lightseekorg/tokenspeed/pull/2633),
[#2900](https://github.com/lightseekorg/tokenspeed/pull/2900)

Even after these changes, each layer still ran about twenty kernels, and the gaps
between them add up across 62 layers.

## Decode monokernel in Gluon

A *decode monokernel* runs each eligible layer’s decode step as one persistent
launch (Figure 6). The layer is split into stages: attention, the output projection
and its reduce-scatter, the norms, routing, the MXFP4 experts and the layer
boundary. Each stage runs as tasks on a fixed set of workgroups. Stages pass values
to each other through tagged mailboxes in GPU memory, so a stage can start streaming
its weights while earlier stages are still computing. The last stage also computes
the next layer’s query, key and value projections on workgroups that are idle after
the experts, so the next launch can start attention immediately.

![An illustrative regular decode sequence and its stages combined within a persistent monokernel launch.](figures/word-draft/decode-monokernel.png)

*Figure 6. Decode step of one decoder layer (illustrative). The regular path runs
about 20 kernels; the monokernel runs the same stages in one persistent launch,
connected by tagged mailboxes.*

A persistent layer kernel raises issues that separate kernels do not have. The code
of one launch is 92–100 KB, larger than the 64 KB instruction cache, so a short task
at the start of each launch prefetches the code into the L2 cache of every XCD.
Expert weights are read once per step with non-temporal loads, so they do not evict
the code, the KV cache and other reused data from L2 and the last-level cache. A GPU
that waits on an unresponsive peer could hang the whole group, so a poll that waits
more than about 59 seconds records what it was waiting for and terminates the
process with a GPU error. The appendix lists the rules that keep the stages free of
deadlock.

At concurrency 1 on eight GPUs, on a recorded agentic workload, time per output
token fell from 2.485 to 2.081 ms (−16%), with the monokernel switch as the only
difference (Figure 7). Accuracy was unchanged: 28.0 of 30 on AIME26 and 9 of 9 on a
needle-in-a-haystack test.

![Time per output token at concurrency 1: 2.485 ms on the regular path and 2.081 ms with the monokernel.](figures/word-draft/monokernel-tpot.png)

*Figure 7. Monokernel against the regular path, concurrency 1, eight GPUs.²* Source: [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233)

A follow-up change lets one launch serve two requests of equal length, which lowered
time per output token by 1.4–5.2% at concurrency 2 to 16.²
[#3280](https://github.com/lightseekorg/tokenspeed/pull/3280) Larger batches,
requests of unequal length, prefill, and the first and last layers, whose experts
stay in BF16, use the regular kernels. The monokernel follows the regular kernels’
math stage by stage but adds some FP32 partial sums in a different order. Greedy
outputs can therefore diverge after a few dozen tokens, with the same task accuracy.

The monokernel, like the fused kernels above, is written in
[Gluon](https://triton-lang.org/main/gluon/), Triton’s lower-level, layout-explicit
dialect. Stating data layouts and memory movement explicitly in the kernel source is
what gives near-hardware performance on the CDNA4 architecture of MI355X from kernel
source that is still Python.

## Kernel optimizations

With launch overhead removed, most of the remaining decode time is memory traffic:
the KV cache in attention and the expert weights in the MoE. Agent traffic gives
both an unusual shape, which the initial kernels did not handle efficiently.

**Attention over long cached prefixes.** Agent sessions keep long histories, so
attention time is dominated by KV page reads. The initial decode kernel copied one
64-token page into LDS, waited for it and consumed it before copying the next, so
every page paid a full memory round trip with nothing else in flight. The K and V
page loads are now software-pipelined four deep, and the maximum number of decode
splits rose from 32 to 64. One decode request over 131k tokens went from 84.2 to
23.5 µs per layer, and in agentic trace replay, output tokens per second per user
rose 16–25% at concurrency 1 to 8.

Speculative decoding introduced a second inefficiency. The verify step checks eight
tokens per request, and the kernel launched one workgroup per query token, so each
KV page was read eight times. A workgroup now processes all eight query tokens of a
request for every query head that shares a KV head, 64 rows in one tile, and reads
each page once. For 16 requests over 8k tokens, full attention went from 74.2 to
20.2 µs per layer.

Batches in agent serving mix long and short sessions. When every request received
the same number of KV splits, a few long requests among short ones ran on a small
fraction of the CUs. A small scheduling kernel now sizes the splits from the actual
lengths in each step. With nine requests at 190k tokens in a batch padded to 16,
attention went from 276 to 165 µs per layer. Figure 8 summarizes these changes.

![Attention kernel times before and after pipelined page loads, packed verification rows, and balanced splits.](figures/word-draft/attention-kernel-latency.png)

*Figure 8. Attention kernel time per layer on MI355X, graph replay.²* Source: [#2723](https://github.com/lightseekorg/tokenspeed/pull/2723),
[#2894](https://github.com/lightseekorg/tokenspeed/pull/2894),
[#2898](https://github.com/lightseekorg/tokenspeed/pull/2898)

One change addressed accuracy. With an FP8 KV cache, the kernels rounded attention
probabilities at or below 2⁻¹⁰ of the row maximum to zero in FP8 but still counted
them in the row sum. In an adversarial case, one dominant key among 4,096 small
ones, the output error reached 50%. The kernels now scale the probabilities by 256
before the FP8 cast and remove the factor afterwards. The error in that test fell
below 0.2% against an FP32 reference.²
[#2897](https://github.com/lightseekorg/tokenspeed/pull/2897)

**MoE at small batch sizes.** At a handful of rows, the MXFP4 expert kernel is bound
by weight reads. It now prefetches weight tiles ahead of use and groups the routes
of each expert inside the kernel. At 16 rows on eight GPUs, the expert call went
from 57.6 to 37.9 µs.² [#3121](https://github.com/lightseekorg/tokenspeed/pull/3121)
On four GPUs with EP4, the number of routes per expert varies from step to step. The
kernels now group each expert’s routes into tiles sized to the routes it actually
receives. That cut the expert call by 18–30% at 32 to 128 rows (Figure 9). Using
32-route tiles from 96 rows raised interactivity at concurrency 40 from 70.0 to 72.3
tokens/s per user.² [#3777](https://github.com/lightseekorg/tokenspeed/pull/3777)

![MXFP4 MoE call time on four GPUs at 32, 64 and 128 rows before and after route tiling.](figures/word-draft/moe-route-tiles.png)

*Figure 9. MXFP4 expert call time on four GPUs (EP4).²* Source: [#3678](https://github.com/lightseekorg/tokenspeed/pull/3678)

**JIT compilation off the serving path.** Triton compiles a kernel the first time it
encounters a new combination of compile-time values. During serving, that compile
runs on the forward thread and stalls the decode step; in one case it cost 0.6 s on
every GPU. Because interactivity is measured at the 90th percentile, a few such
stalls affect the score. Token and request counts are now runtime arguments wherever
the kernel allows it, and every remaining variant is compiled at startup. On eight
GPUs no attention kernel compiles while serving, in the cited test. On four GPUs,
startup now compiles 220 kernels per GPU instead of 288.²
[#2895](https://github.com/lightseekorg/tokenspeed/pull/2895),
[#3704](https://github.com/lightseekorg/tokenspeed/pull/3704)

## Prefill–decode scheduling

Fast decode steps help only as long as prefill does not interrupt them. Outside
mixed prefill–decode batches, every scheduler round that ran a prompt chunk stalled
all running decodes, so prompts arriving back to back could interrupt decode every
other round. The prefill–decode interval addresses this: after a prompt chunk, the
scheduler owes the running requests N decode rounds before the next chunk, and a
bound limits the added wait of any one prompt to N rounds.

The interval protects requests that are mid-generation, but it also applies when
only a few are running. With two or three requests decoding, a waiting prompt sat
behind hundreds of decode rounds that benefited only those few users. The interval
now applies only while at least T requests are decoding. Below that threshold the
scheduler waives the interval. A cap on consecutive prefill rounds still forces a
decode round when prefill has held one back (Figure 10).

![Prefill and decode schedules for three prompts with and without a decode-count threshold.](figures/word-draft/prefill-decode-scheduling.png)

*Figure 10. Prefill–decode interval of 256 with a threshold of 5, for prompts A, B
and C arriving while three requests decode. P: prefill chunk; D: decode round. With
the threshold, B starts after one decode round; once B joins, five requests decode
and the interval applies again.*

At concurrency 28 on eight GPUs, over one hour per run, interactivity rose from
206.2 to 228.8 tokens/s per user (+11%) for 1.1% lower throughput, and the longest
decode stall fell from 25.2 to 1.9 seconds. The trade-off is a later start for some
sessions: p90 time to first token rose from 9.43 to 12.50 seconds. At concurrency 6
and 10 both numbers improved, and on four GPUs at concurrency 36 throughput rose
2.1% while interactivity moved from 99.8 to 99.7 tokens/s per user.²
[#3763](https://github.com/lightseekorg/tokenspeed/pull/3763)

The threshold must be tuned per operating point. On four GPUs at concurrency 40, a
threshold of 10 reduced throughput by 9.5%, so the benchmark recipe uses 2 at that
point.² [#3763](https://github.com/lightseekorg/tokenspeed/pull/3763)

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

  The two `DEBUG_HIP_*` variables give each captured graph its own HIP queue,
  which keeps the speculative decode graph off the runtime's slower per-node
  launch path.

- **The benchmark recipe.** The benchmark's settings differ from that launch:
  they add `--decode-monokernel`, serve the draft in BF16, and set the
  running-request cap and prefill interval per concurrency. The exact recipe, with the pinned
  nightly packages by URL and SHA256, is in the InferenceX repository under
  [`musespark/tokenspeed/mi355x-fp4`](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/tokenspeed/mi355x-fp4)
  (merged as [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211)).

## Acknowledgements

Thanks to OpenAI and the broader ecosystem for Triton/Gluon, AMD RAD for Iris, the
AMD Quark team for the MXFP4 checkpoint, the TokenSpeed maintainers for their
reviews, the authors of Muse Spark Open and of the DFlash2 draft model, and
SemiAnalysis for building and running InferenceX.

## Endnotes

¹ SemiAnalysis InferenceX, AgentX benchmark, Muse Spark Open MXFP4 on AMD
Instinct MI355X. SGLang:
[published snapshot of 2026-11-11](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open&date=2026-11-11&exact=true),
image `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`, recipe in
[InferenceX#4983](https://github.com/SemiAnalysisAI/InferenceX/pull/4983).
TokenSpeed:
[published results of 2026-11-25](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open&date=2026-11-25&exact=false),
recipe in [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211)
(merged 2026-11-25), source run 45482286727; the four-GPU concurrency-28 point is the run's second
attempt, because the first attempt's measured hour crossed 00:00 UTC, which
changes the date in the model's system prompt and invalidates cached contexts.
Interactivity is the P90 interactivity InferenceX displays: 1000 / p90
full-response inter-token latency, with the latency rounded to 0.01 ms; throughput counts input and output tokens. Results are as
published on the snapshot date and may change as either recipe is updated. The two recipes differ in more than the engine
(on eight GPUs they place the experts differently), so the comparison is
between tested recipes at matched GPU count and concurrency. The benchmark's
throughput runs use synthetic draft acceptance from its reference curve.

Figure 1 is InferenceX's own chart for this model, from
[inferencex.semianalysis.com/infx/inference/muse-spark-open](https://inferencex.semianalysis.com/infx/inference/muse-spark-open),
updated November 25, 2026 and reproduced unmodified. It uses InferenceX's
External TCO basis and plots total tokens per $1 of TCO; the chip-hour rates
in the caption are the ones printed on the chart. The published rows behind
it are in the [InferenceX API](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open&date=2026-11-25&exact=false).
The appendix table reports throughput per GPU, which does not depend on the
TCO model.

² TokenSpeed team measurement on AMD Instinct MI355X; setup for the main numbers in the
[appendix](#how-the-main-numbers-were-measured), for the others in the cited pull
requests. Kernel and decode-step
measurements are not end-to-end results. Each change was measured against its own
baseline, on the build and workload of its pull request, so absolute values from
different measurements, or from the published benchmark, are not comparable.

*[AMD performance endnotes and disclaimer: format to be supplied by legal before
publication.]*

---

## Appendix: Under the hood

Everything below is detail the main text leaves out: the exact benchmark values, how
the main numbers were measured, and further kernel work. Numbers other than the
benchmark table are TokenSpeed team measurements (endnote 2).

### Benchmark results in full

*Source: SemiAnalysis InferenceX™, AgentX benchmark. These results are
SemiAnalysis's own testing, as published by SemiAnalysis; they are separate from AMD
internal measurements. Throughput here is total tokens per second per GPU, not
the tokens per $1 of TCO that Figure 1 plots.¹*

| GPUs | Concurrency | Interactivity, TokenSpeed vs SGLang (tokens/s per user) | Throughput, TokenSpeed vs SGLang (tokens/s per GPU) |
|---:|---:|---:|---:|
| 8 | 6 | **645.2** vs 500.0 (+29.0%) | **5,976** vs 5,275 (+13.3%) |
| 8 | 10 | **485.4** vs 373.1 (+30.1%) | **9,034** vs 8,774 (+3.0%) |
| 8 | 28 | **225.2** vs 219.8 (+2.5%) | **22,373** vs 21,793 (+2.7%) |
| 4 | 28 | **125.8** vs 122.7 (+2.5%) | **41,140** vs 40,946 (+0.5%) |
| 4 | 36 | **101.4** vs 97.1 (+4.5%) | **45,880** vs 44,513 (+3.1%) |
| 4 | 40 | **78.5** vs 72.5 (+8.2%) | **48,868** vs 48,418 (+0.9%) |

All eleven published TokenSpeed points (\* marks the seven that no other
TokenSpeed point beats on both axes):

| GPUs | Concurrency | Interactivity (tokens/s per user) | Throughput (tokens/s per GPU) | Time to first token, p50 / p90 (s) | Requests measured |
|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 598.8 | 3,810 | 0.20 / 0.4 | 332 |
| 8 | 2 | 531.9 | 3,989 | 0.23 / 0.8 | 539 |
| 8 | 4 | 495.0 | 4,991 | 0.17 / 1.7 | 728 |
| 8 | 6* | 645.2 | 5,976 | 0.31 / 5.8 | 1,047 |
| 8 | 8 | 469.5 | 7,818 | 0.62 / 4.0 | 1,392 |
| 8 | 10* | 485.4 | 9,034 | 1.67 / 5.4 | 1,574 |
| 8 | 16* | 440.5 | 12,475 | 4.54 / 12.7 | 2,391 |
| 8 | 28* | 225.2 | 22,373 | 2.70 / 12.9 | 4,018 |
| 4 | 28* | 125.8 | 41,140 | 1.57 / 6.9 | 3,873 |
| 4 | 36* | 101.4 | 45,880 | 2.31 / 9.9 | 4,260 |
| 4 | 40* | 78.5 | 48,868 | 1.84 / 6.5 | 4,592 |

The four-GPU concurrency-28 point is the run's second attempt; the eight-GPU
concurrency-10 hour crossed 00:00 UTC and was not re-run (endnote 1).

### How the main numbers were measured

| **Number** | **Setup** | **Source** |
|----|----|----|
| Expert placement: decode 3–5% faster per token | Eight GPUs, concurrency 1–8, 8k input and 1k output tokens, against splitting the experts eight ways. Time to first token is about 35% higher. | [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561) |
| Pre-expert boundary: 22.5 → 13.1 µs | One layer, eight GPUs, eight decode rows. Router logits agree within a small relative tolerance. | [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120) |
| Post-expert projection: 15.39 → 7.57 µs | One layer, eight GPUs, one decode row, graph replay. Same output bits, except that a negative zero reaches the norms as zero. | [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633) |
| Monokernel: 2.485 → 2.081 ms per output token | Eight GPUs, concurrency 1, recorded multi-turn agentic workload, 1,800 s, same build with only the switch different. Decode step 7.82 → 6.43 ms. Accuracy the same (AIME26 28.0 of 30, NIAH 9 of 9). | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| Scheduling: +11% interactivity, −1.1% throughput | Eight GPUs, concurrency 28, one hour per arm; the cap on consecutive prefill rounds and the threshold added together. Interactivity 206.2 → 228.8; longest decode stall 25.2 → 1.9 s; p90 time to first token 9.43 → 12.50 s. | [#3763](https://github.com/lightseekorg/tokenspeed/pull/3763) |
| Scheduling: +2.1% throughput | Four GPUs, concurrency 36, one hour per arm. Interactivity 99.8 → 99.7. | [#3763](https://github.com/lightseekorg/tokenspeed/pull/3763) |

### More about the monokernel

Three rules keep one launch per layer safe:

- **Tags instead of clearing.** Small hand-offs are (payload, tag) pairs stored as one atomic 64-bit word; bulk hand-offs store plain words and then raise one tagged flag. The tag encodes the step and the layer, so a stale value can never satisfy a poll, and the scratch is never cleared.
- **Deadlock freedom from the plan.** Every group of threads is resident and runs its tasks in plan order, and a stage only waits on regions an earlier stage writes.
- **Two copies across GPUs.** Regions shared between GPUs hold two copies that alternate every launch, so a GPU one launch ahead cannot overwrite what a slower one still reads.

It covers layers 1–60 for decode steps of one request, or two of equal width
([#3280](https://github.com/lightseekorg/tokenspeed/pull/3280)); larger batches,
unequal widths and prompt processing use the regular kernels, which share the layer
interface and cache layouts.

### Further kernel work

Changes the main text does not cover, each with its own measurement:

- **Dense projections on eight GPUs** moved from library GEMM chains to Gluon kernels; for 1–16 rows the router's summation order no longer depends on the batch size. [#2567](https://github.com/lightseekorg/tokenspeed/pull/2567)
- **A weight-streaming GEMM on four GPUs** for 33–128 rows: 8.06 µs against 10.91 µs for the default hipBLASLt path at 33 rows, cold weights. [#3711](https://github.com/lightseekorg/tokenspeed/pull/3711)
- **FP8 for one projection in decode** (query, key, value and output gate, 33–128 rows): the decode step is 0.39–0.86 ms shorter at 48–128 rows with dummy weights. On MI350X with real weights, GSM8K scored 1,253 of 1,319 against 1,252 for BF16. [#3712](https://github.com/lightseekorg/tokenspeed/pull/3712)
- **Expert tiles sized to their routes:** a four-GPU expert call went from 281 to 197 µs at 32 rows and from 333 to 272 µs at 128, byte-equal ([#3678](https://github.com/lightseekorg/tokenspeed/pull/3678)); 32-route tiles then moved interactivity at concurrency 40 from 70.0 to 72.3 tokens/s per user ([#3777](https://github.com/lightseekorg/tokenspeed/pull/3777)).
- **Attention on unequal requests:** extending cached prompts of different lengths in one batch takes 7.3–10.2% less kernel time, bit-identical. [#3759](https://github.com/lightseekorg/tokenspeed/pull/3759)
- **Prompt-processing attention output** (opt-in): time to first token per 24,576 prompt tokens fell from 842.2 to 763.6 ms on four GPUs with 98k–216k token prompts, for about 7.75 GiB more memory per GPU. [#3693](https://github.com/lightseekorg/tokenspeed/pull/3693)
- **Larger fused gather and in-kernel output gate.** [#3683](https://github.com/lightseekorg/tokenspeed/pull/3683), [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675)
