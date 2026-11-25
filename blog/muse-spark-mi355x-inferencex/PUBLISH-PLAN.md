# Publish plan for the Muse Spark article

InferenceX#5211 merged on 2026-11-25 and SemiAnalysis published its results the
same day: eleven TokenSpeed MI355X points, with all six points that have an
SGLang match ahead on both interactivity and throughput per GPU. The article's
numbers are those published values. Figure 1 is the InferenceX chart for
Muse Spark Open on its External TCO basis (total tokens per $1 TCO against P90
interactivity), updated that date and used verbatim; its SHA-256 is recorded
in `data/results.json`. The appendix table uses a different metric, throughput
per GPU.

## Before publication

1. Legal review of Figure 1. It is InferenceX's own chart and shows hardware
   from several vendors (AMD MI355X; NVIDIA B200, B300, GB200, GB300, H200;
   Google TPU7x, marked as an official preview), so it is a cross-hardware
   comparison, and its vertical axis depends on SemiAnalysis's TCO model.
   Allow a few business days.
2. Remove the draft note at the top of the article.
3. If the publication date is later than a new InferenceX update, download the
   chart again and recheck the numbers against the API
   (`data/results.json` records the source).
4. Add the AMD endnotes and disclaimer in legal's format.

## Third-party data rules (from the publication guidance)

- The article uses the published SemiAnalysis InferenceX results directly.
- Every third-party chart, table or data point carries a visible source note
  beside it: SemiAnalysis's own testing, separate from AMD internal
  measurements. In this draft, that covers the lead, Figure 1, Highlights and
  the appendix table. Keep the note when any of them changes.
- The appendix compares the two MI355X serving recipes on throughput per GPU.
  Figure 1 is InferenceX's chart of total tokens per $1 TCO against P90
  interactivity; it compares MI355X with B200, B300, GB200, GB300, H200 and
  TPU7x (an InferenceX official preview). The cross-hardware figure requires
  full legal review before external publication.

## Open items before publication, either way

- Legal: AMD performance endnotes and disclaimer format, and review of the
  cross-hardware comparison.
- "Try it yourself" links to the TokenSpeed repository and recipe docs; add an
  install or container line if one is published by then.
- Acknowledgements: confirm names for the Muse Spark Open and DFlash2 authors.
