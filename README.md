# AMD GPU AI blog

Drafts of technical articles on AI inference on AMD Instinct GPUs: the
optimizations behind them, the measurements and the reproduction steps.

The repository is private. A post becomes public only after a review that
confirms it holds public information only.

## Layout

```
posts/<yyyy>-<slug>/
  index.md        the article
  figures/        charts and diagrams (with the script or data that made each one)
  data/           the result files every number in the article comes from
  repro.md        server commands, versions and the benchmark client
templates/
  article.md      the article skeleton
```

## Rules for every post

- Every number names its shape, concurrency, hardware, baseline and the
  baseline's version, and comes from a file in `data/`.
- Speedups come with the absolute times (`10.5 -> 5.2 us`, not only `2x`).
- Each figure has a `Figure N:` caption and is referenced from the text.
- Public information only: no internal host names, private dates, unreleased
  plans or private repositories.
