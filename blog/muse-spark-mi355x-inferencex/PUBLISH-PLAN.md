# Publish plan for the Muse Spark article

InferenceX#5211 merged on 2026-11-25 and SemiAnalysis published its results the
same day: eleven TokenSpeed MI355X points, with all six points that have an
SGLang match ahead on both interactivity and throughput per GPU. The article's
numbers are those published values, and Figure 1 is the chart downloaded from
the InferenceX dashboard on that date.

## Before publication

1. Legal review of Figure 1. It is InferenceX's own chart and shows hardware
   from several vendors (AMD, NVIDIA, Google), so it is a cross-hardware
   comparison. Allow a few business days.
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
- The appendix compares the two MI355X serving recipes. The draft Figure 1
  compares MI355X with B200, B300, GB200 and GB300. The cross-hardware figure
  requires full legal review before external publication.

## Open items before publication, either way

- Legal: AMD performance endnotes and disclaimer format, and review of the
  cross-hardware comparison.
- "Try it yourself" links to the TokenSpeed repository and recipe docs; add an
  install or container line if one is published by then.
- Acknowledgements: confirm names for the Muse Spark Open and DFlash2 authors.
