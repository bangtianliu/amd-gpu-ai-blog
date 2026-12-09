# AMD GPU AI Blog Drafts

Technical articles about AI inference on AMD Instinct GPUs: serving
performance, kernel and communication optimization, and how each gain was
measured. Each article is developed on its own branch so its prose, benchmark
artifacts and review history stay independent. Reviewed drafts are
squash-merged into `main`, which acts as the collected index.

## Articles

| Draft | Development branch | Review |
|---|---|---|
| [Muse Spark on AMD Instinct MI355X: Faster Agentic Inference with TokenSpeed](blog/muse-spark-mi355x-inferencex/README.md) (draft) | `main` | results from [InferenceX#5211](https://github.com/SemiAnalysisAI/InferenceX/pull/5211) |
| [State-of-the-Art FlashAttention Backward on AMD Instinct MI350 Series GPUs with TLX](blog/tlx-fa-backward-mi350/README.md) (draft) | `blog/tlx-fa-backward-mi350` | results from [facebookexperimental/triton](https://github.com/facebookexperimental/triton) pull requests |

## Branch model

`main` contains the collected drafts. New work starts from `main` on a branch
named `blog/<slug>`. That branch owns one article and all material needed to
review or reproduce it.

```text
main
  README.md
  .gitignore
  templates/article.md
  blog/<slug>/...

blog/<slug>
  blog/<slug>/README.md     # the article
  blog/<slug>/figures/      # optional: figures, with the script that renders them
  blog/<slug>/bench/        # optional: harness, with a README on how to run it
  blog/<slug>/data/         # optional: retained results every number comes from
```

Draft PRs provide line-level review without coupling unrelated articles. Each
branch should be based directly on `main`, should not depend on another draft
branch, and is squash-merged when ready. `templates/article.md` is a starting
skeleton for a serving-performance article.

## Evidence standards

Performance claims should include:

* exact hardware, engine, kernel-package and compiler versions;
* model, quantization, parallelism (TP / EP), concurrency and workload shape;
* the baseline engine and its version, run on the same host;
* correctness gates before timing (accuracy or bitwise checks, as applicable);
* GPU exclusivity and clock checks;
* how many runs were retained and how they are aggregated; and
* explicit caveats when rows come from separate campaigns.

Speedups come with the absolute numbers they are computed from. Kernel
micro-benchmarks are useful evidence, but served end-to-end measurements remain
the acceptance gate for serving claims.

## Quoting third-party benchmarks

End-to-end results from a public third-party benchmark (such as InferenceX
AgentX) are quoted only as the benchmark's publisher reports them, with a
footnote that names the publisher and says the results are theirs, not internal
testing. Our own runs of such a benchmark support the engineering sections but
are not presented as its results. Comparisons against competing hardware need
a legal review before publication; drafts here make none.

## Public information only

Drafts here may become public. Keep out internal host names, private dates,
unreleased plans and links to private repositories.
