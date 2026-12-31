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

## Before using a separate decision for availability

[Training with a larger vocabulary than deployment](traced-training-with-extra-functions.md#the-smaller-menu-leads-at-covered-cost-with-an-uncertain-gain)
looked promising at matched cost. Can the
small set depend on the problem? [DeepCoder](https://arxiv.org/pdf/1611.01989)
uses predicted functions to grow a search
language. Here we keep a single search, all
original operations and the full model's
prices. Choose the learned functions once for
each incoming request. A high probability call
can already be cheap to try. The point of
selection is to save enough effort elsewhere
to solve harder problems.

* Freeze [the previous fits](learning-from-overlapping-solutions.md)
  and use **compressed** action prices for
  everything including subqueries. Primary
  keeps the smallest set covering 90% of
  predicted probability conditional on a learned
  call. Compare equal coverage by marginal
  prior and applying a different request's
  selection. Compare selecting by the separate
  model that credits all matching calls.
* Also use fixed capacities of 24 and 48 out
  of 96. Try probability, log probability
  gain over prior, marginal prior, and original
  rank by saved code. Keep the caller's
  original order within any selection, all
  original prices and the same stopping rule.
  Full, no learned calls, and the fixed 48
  are important controls. Compare to choosing
  the same functions for every request.
  Reproduce full answers and check activated
  paths against the selected sets. Track
  how often the selected set would have
  covered the successful full solver's visible
  learned calls.
* Trial at 175k on training tune with ordinary
  practice and each prior updated teacher.
  Predict at least 10% fewer executions with
  a gain of 0.25 points over full. Advance
  if ordinary gains at least 0.25 points or
  ties at 10% fewer executions, with no loss
  on ordinary 4+, no loss on average over
  updated teachers, and no more than 0.25
  points more wrong for either comparison.
  For evidence of useful conditioning require
  improvement in average solve over the
  corresponding prior and the fixed 48.
  Check these gates for alternatives, too.
  Pair by generating source. Before dev,
  compare on excluded sources including the
  cost of making and using each selection.
  No dev or locked test. Files under
  `checkpoints/learning-value-20261221/`,
  prefix `d28vy`. 2026-12-30 Pacific.

## A quarter of the library covers most successful paths

![Which functions a solver needs on each problem](../reports/learning-value-20261221/how-many-functions-need-to-be-active.png)

**The active set can be small. Search still
costs about as much.** Covering 90% of demand
kept 33.32% of functions and covered 98.38%
of correct paths with visible learned calls.
It tied full deployment at 77.32% for the
ordinary teacher with 0.68% fewer executions.
No method passed the screen for cost testing.

| Selection | Active | Covered | Ordinary solve | Updated solve | Mean solve | Mean 4+ | Executions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 100% | 100% | 77.32% | 75.88% | 76.12% | 67.70% | — |
| Cover 90% of predicted demand | 33.32% | 98.38% | 77.32% | 76.15% | 76.35% | 68.29% | −2.70% |
| Cover 90% by prior | 77.26% | 93.02% | 76.63% | 75.74% | 75.89% | 67.11% | −0.78% |
| Another request's predicted set | 33.32% | 49.03% | 75.95% | 74.98% | 75.14% | 66.67% | +6.13% |
| Cover from all matching labels | 35.20% | 96.43% | 76.98% | 76.29% | 76.40% | 68.88% | +0.60% |
| First half by savings | 50% | 67.05% | 75.95% | 75.60% | 75.66% | 67.11% | +2.33% |
| Top quarter by prior | 25% | 52.44% | 75.26% | 75.19% | 75.20% | 66.22% | +3.58% |
| Top quarter by prediction | 25% | 95.29% | 77.32% | 76.29% | 76.46% | 69.03% | −2.89% |
| No learned calls | 0% | 0% | 73.20% | 72.58% | 72.68% | 61.65% | +20.81% |

* Updated averages the teachers whose prices
  change over practice. Mean gives each teacher,
  including ordinary, the same weight on the
  same training tune requests. Coverage pools
  successful paths that expose learned calls
  and requires every such call in a path.
  Indexed subqueries hide their calls.
  Executions compare mean work to full.
* Against full, the primary mean change was
  +0.23 points [−0.06, +0.68]. The predicted
  top quarter gained 0.34 [−0.35, +1.26].
  With ordinary practice alone it tied overall
  with +0.88 on 4+ and 1.86% fewer executions.
  Intervals pair whole sources. These data
  agree with the [earlier fixed-width study](#a-small-active-set-works-better-with-the-question-but-saves-little-time).
* Reproduced full submissions and work,
  checked all set choices and visible uses,
  replayed stopping decisions and regraded.
  No timing, dev or locked test. Registration
  `1cef9130`, moved here at `c6ec40f0`.
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`,
see `d28vy-frozen.json`, `d28vy-choices.pkl`,
`d28vy-results.json`, `launch/d28vygrid.py`
and `launch/d28vyscore.py`.

## Before growing the library at fixed active capacity

The previous comparison suggests room to grow
a solver's knowledge while keeping search
small. The risk is dilution. Expanding a
vocabulary changes the model's targets and
the price of each old action. Can the extra
calls pay for that shift? Earlier [retrieval
from individual lessons](traced-retrieving-rare-functions.md)
kept the original prices but found little gain
from directly executing rare calls.

* Fit from the same verified solutions with
  limits 96, 192 and 384, taking fewer if
  positive savings run out. Use the same
  compression algorithm, PCG regularization
  and stopping rule. Check that old definitions
  remain an exact prefix. Keep all operations
  in the fit and normalization. In each case
  select the most likely 24, or 96, learned
  functions for the current request. Keep
  all primitives and use the usual subqueries
  and 175k limit.
* Separate more knowledge from a different
  fit. Restrict each larger model to selecting
  from its original 96. Also compare the first
  24, full deployment, and using the original
  policy unchanged for shared operations and
  original functions, while still estimating
  all prices for the new functions with the
  larger fit. Rank a mixture by the unrounded
  negative log probabilities under the
  corresponding full models, no renormalization.
  The mixture is a diagnostic that needs
  both fits. Check work, submissions and
  grades against the existing endpoints.
* Primary comparison uses up to 384 with 24
  active versus 96 with 24 active. Expect gains
  of at least half a solve point on ordinary
  training tune and on average over the
  updated teachers. Require these, no loss
  against full 96 with either set of teachers,
  no 4+ loss in the overall mean and no more
  than 0.25 points more wrong or 5% more
  executions in that mean. Check the other
  sizes and price choices by the same rule
  at their respective active widths. Count how
  often a correct answer uses an extra function
  and improves over restricting the same fit.
  Require a gain over that restriction for
  evidence of useful access to new knowledge.
  Check total cost on excluded sources before
  any dev run. No dev or locked test.
  Prefix `d28vz`, 2026-12-30 Pacific.
