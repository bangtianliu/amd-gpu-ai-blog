# Publish plan for the Muse Spark article

The article's benchmark table and Figure 1 must show only results that
SemiAnalysis has published for the TokenSpeed recipe. The TokenSpeed values
now come from the sweep of InferenceX#5211 (run 45482286727), which InferenceX
shows as an unofficial run until the pull request merges. All six compared
points are ahead on both axes in that run. The draft carries a "results
pending publication" note that must never reach production.

## When InferenceX#5211's results publish (the normal path)

1. Replace the six TokenSpeed rows in `data/results.json` with the published
   values (same metric as SGLang: 1000 / p90 full-response ITL; total tokens/s
   per GPU) and record the snapshot date and link.
2. Run `python figures/render.py`; remove the "unofficial run" wording from the
   source line in `figures/render.py`.
3. Recompute the table and recheck every claim against the numbers: the
   headline line (644 and 48,868), "ahead on both ... at all six", "29–30 %",
   "3–13 %", "8 %", the Figure 1 caption, and the title. If a 4-GPU point is behind on
   throughput, say "within X %"; do not say "beats".
4. Delete the note at the top of the article; add the snapshot date to
   endnote 1; add the AMD endnotes and disclaimer in legal's format.

## If the results have not published by the publication date

- **Option A: publish with official numbers only.** Keep only the points
  SemiAnalysis has already published for TokenSpeed on this model and
  hardware; show the other rows as "submitted, results pending" with no
  values, and drop them from Figure 1. The headline is rewritten around
  the published points. Check first which TokenSpeed points are on the public
  dashboard: results from a pull request's own test sweep (#5191, #5211) are
  not published results and cannot be credited to SemiAnalysis.
- **Option B: slip the article by a day** (or until the results publish).
  Nothing in the article changes.

Recommendation: Option B, unless the date is fixed. Option A weakens the
headline (the eight-GPU low-concurrency points carry it) and needs a second
edit when the remaining points publish.

## Third-party data rules (from the publication guidance)

- The article uses the published SemiAnalysis InferenceX results directly.
- Every third-party chart, table or data point carries a visible source note
  beside it: SemiAnalysis's own testing, separate from AMD internal
  measurements. Today that is the lead paragraph, Figure 1, the four-GPU
  paragraph and the appendix table. Keep the note when any of them changes.
- The article compares TokenSpeed and SGLang on MI355X only. Adding any
  result on competing hardware (for example NVIDIA) needs a full legal review,
  typically a few business days: decide that before fixing a publication date,
  because it rules out both a same-day publish and Option B's one-day slip.

## Open items before publication, either way

- Legal: AMD performance endnotes and disclaimer format; confirm the
  TokenSpeed-vs-SGLang comparison on MI355X needs no further review. No other
  vendor's hardware appears in the article.
- Confirm the two MI355X statements with product marketing: 288 GB HBM per
  GPU, and native MXFP4 matrix operations.
- "Try it yourself" links to the TokenSpeed repository and recipe docs; add an
  install or container line if one is published by then.
- Acknowledgements: confirm names for the Muse Spark Open and DFlash2 authors.
