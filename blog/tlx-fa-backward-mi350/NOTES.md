# Internal notes for the TLX FA backward post

Not part of the post; kept from the draft's "Before publication" section.

Internal notes; remove before publishing. Every performance number is from a
landed pull request; the accuracy and ISA evidence comes from compile-only and
correctness runs.

- Title: keep "MI350X", which is what was measured.
- Confirm the System Configuration block matches the host at measurement time.
- Point *Try it* at an `fbtriton` release that contains these kernels once one
  exists.
- Add the byline and acknowledgements; check that naming HipKittens and AITER
  results is acceptable for the venue.
- Noncausal kernels spill outside the loop at the Figure 8 commit, and GQA 2K
  inside it (`data/isa.json`); the Figure 7 numbers came from an earlier
  compiler. Re-time on current `main` before quoting numbers for it.
- Optional: measure HipKittens' causal kernel to support a causal
  state-of-the-art claim beyond AITER.

Optional follow-ups: a noncausal AITER and causal HipKittens comparison,
MI355X runs, and rocprofv3 ATT timelines for the causal MHA gap.
