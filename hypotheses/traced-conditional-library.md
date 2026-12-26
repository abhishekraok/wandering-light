# Can each problem activate a small part of a learned library?

## Before restricting only learned functions, 2026-12-25 Pacific

[Pruning the whole language](traced-open-search.md#first-screens)
lost rare but necessary actions. Removing just the learned
functions [also loses solutions](traced-open-search.md#do-the-new-functions-have-to-remain-executable).
Keep all original operations. A learned function is an
alternative way to build a program. Enable it when that
shortcut is likely to pay on the current request.

* Keep the full price normalization and base operations.
  Restrict execution to the top 8, 16, 32 or 64 learned
  functions, selected by conditional probability, increase
  over the marginal logit, or estimated savings. Define
  savings as the predicted price of the expanded body,
  including the minimum read cost for repeated variables,
  less the price of the learned call. Try weighting positive
  savings by predicted use and keeping every call with
  positive savings. In the first pilot use price 160 for
  inactive functions, the chart limit. Check actual uses.
  Include unconditional ranking, no new calls, full library
  and shuffled scores. Log identity for full activation.
* Begin with the corrected student and the ungraded learner
  with self-generated rules from the [stream](traced-learning-without-requests.md).
  Only use the predefined seed 0 for screening the latter.
  Run 10k and 50k on tune, lazy, cached, lifted and 10%
  joins. If the solver spends more attempts after restricting
  the library, measure actual CPU and elapsed and charge
  all ranking. Use a lighter implementation for a survivor
  if preparing unused operations dominates. No training or
  selection on dev.
* Expect a narrow useful range. Require 10% lower solver
  CPU with both total clocks improving, at most half a
  point lost on either cap and no loss on longer tasks
  when reinvesting the savings. Alternatively require
  a point gain and positive 4+ at one budget and at most
  half a point lost on the other. Give the cheaper control
  or treatment 25%, 50% or 100% more attempts as needed
  to cover both clocks. Measure the first covered comparison.
  Compare to static and shuffled choices to credit learning.
  Confirm on held-out training groups before registering
  any dev check, with source-paired intervals and independent
  grading. Compare to broad vocabulary pruning separately
  for a promising result.

Private experiments under `checkpoints/learning-value-20261221/`
in the main checkout.
