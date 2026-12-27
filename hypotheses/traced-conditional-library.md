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

## A small active set works better with the question but saves little time

**Keep the full vocabulary.** On tune, conditional
probability picks a more useful set than a fixed or
shuffled ranking. That advantage largely disappears
against simply allowing all learned calls. Neither
the point of solve improvement nor the 10% search CPU
criterion with the other safeguards was met.

| Learned calls available | Corrected 10k | Corrected 50k | Ungraded 10k | Ungraded 50k |
|---|---:|---:|---:|---:|
| All | 71.48% | 73.88% | 68.38% | 72.51% |
| None | 65.64% | 68.73% | 67.01% | 70.10% |
| Most likely 16 | 70.79% | 73.54% | 68.38% | 72.16% |
| Most likely 8 | 70.45% | 73.20% | 68.38% | 72.85% |
| Fixed 16 by prior | 69.42% | 72.16% | 68.04% | 71.48% |
| Shuffled 16 | 66.32% | 69.76% | 67.01% | 70.45% |
| Savings weighted by probability, 16 | 71.82% | 74.23% | 68.38% | 72.85% |

* The ungraded learner saves 7.29% search CPU at 50k
  by keeping the most likely eight. Whole-job CPU and
  elapsed fall 6.2% and 7.1%, with 4+ improving from
  64.60% to 65.49%. Applying the same restriction to
  the corrected solver saves 0.20% search CPU and
  loses 0.69 points overall.
* Expected savings at width 16 gained 0.34 points
  across both corrected budgets. On the 50k run it
  took 0.7% more search CPU, 1.2% more job CPU and
  1.3% more elapsed. Single timings are noisy. With
  all functions allowed the adapter reproduced the
  original answers and attempts but its 50k search
  CPU differed by 7.1% on the corrected solver.

Used the corrected student with handwritten backward
steps and `zm0-proj.npz` with discovered steps. No
submitted program used an inactive call. Independent
grades agree. See `launch/scoped.py`, `conditional-sca.log`,
`conditional-scb.log`, `sca{10,50}-proof.json`,
`scb{10,50}-proof.json` and `audit-sc*.json`.
No dev or test. 2026-12-26 Pacific.
