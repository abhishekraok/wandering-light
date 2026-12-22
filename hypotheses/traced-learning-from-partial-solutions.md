# Can the solver learn from close calls on the current problem?

## Before observing partial fits, 2026-12-21 Pacific

Instead of waiting until after a solution, use evidence
available in an unsuccessful prefix of a search. A procedure
that already works on part of the input set may contain
useful calls. If all it did was return a common answer by
chance, boosting it can be harmful. Try measuring how much
better it did than expected from its own search distribution.

[Probe](https://arxiv.org/abs/2010.08663) learns a grammar from
partial solutions. The [credit experiment](traced-operator-credit.md)
rewarded new values regardless of the goal. Try to learn which
feedback predicts the final program on top of the existing
trained policy, using the same operations and no hand-coded
closeness for any particular type. Unlike the
[selector](traced-behavioural-evidence.md), change which
programs get tried before the first answer. No invented
output labels, reference code or grades at deployment.

* First use an eager prefix of 256, 1024 or 4096 forward
  attempts at the prices predicted for this request.
  Submit a full match immediately. For the rest, measure
  how often proposals containing an operation match a subset
  of the desired examples. Track distinct operations in
  the program and the final operation separately, including
  complete constant columns. Also measure matches against
  shifted answers as a control for outputs that are easy
  to hit. Record cheapest witnesses for different matched
  subsets. Never use the grading pairs to compute these
  features.
* Check whether the prefix helps predict the words of a
  verified solution. Use only the mining archive of the
  [corrected model](traced-counterexample-teacher.md). On
  tune, use the corresponding program targets when the
  ordinary continuation found a verified solution. Any
  target without an ordinary expression tree needs separate
  treatment and does not enter this diagnostic. Measure
  paired change in log loss relative to the starting model.
  Compare a common logit bonus for any calls in the best
  partial fits with a contrast against the shifted targets
  and a shared learned linear correction. Try bounded
  discounts of 1, 2 or 4 cost units or attenuate the fitted
  correction by half. Avoid re-learning the popularity of
  the most frequently attempted operations. Compare to just
  learning from visitation and word prices, including
  controls that ignore which answers matched. Keep the
  dictionary fixed. Use the original starting prices in
  any control for which the prefix supplies no evidence.
* Test promising rules at 10k and 50k total attempts on
  tune. The prefix comes out of the same budget. Include
  repricing, restarts, prefix work and verification in the
  timed cells. Use the unchanged delayed execution and
  10% joins for the remainder. Compare the original,
  the identical restart at original prices and updates
  using partial credit. Check full solves and longer
  problems separately. Include the cost of the prefix
  even when a restart repeats work. Where a simpler rule
  is cheaper, give it 25%, 50%, then 100% extra work as
  needed to cover CPU and elapsed. Keep process, native
  binary and clock controls the same. Recheck close or
  noisy timing comparisons in both orders.
* Predict a reduction in log loss for the real signal.
  Stop the supervised variant if it cannot outperform
  the price and visitation baseline on tune. Regardless
  of proxy quality run at least the unsupervised rules.
  For advancement require at least a point above the
  covered ordinary and restart controls on one budget
  with a positive change at 4+ steps, no more than
  half a point lost at the other cap, or 15% lower
  CPU and elapsed with no solve loss. Attribute a gain to
  partial solves only if it beats ignoring the matches.
  Verify any gain on excluded training groups with
  disjoint fits and a paired source interval before
  planning a dev comparison. Do not fit on tune, dev or
  test. Keep raw evidence, provenance and pilot sources
  in `checkpoints/learning-value-20261221/`.

A broader reason to try this is that a system which can
extract feedback from its own unsuccessful exploration
can adapt even on the first encounter with a new task.
It cannot assume that every partial agreement is progress.

## The best partial fits carry information

On tune, restrict the diagnostic to verified 50k paths
missed by the prefix. Compare mean per-program word log
loss, normalizing by operation count. Prices use the same
integer rounding and clipping as deployment before
converting them to probabilities. The real and rotated
versions both count the first cheapest program for each
subset of shown pairs it matches. Prefer operations that
occur in a witness for any of the largest matched subsets.
The contrast omits operations also preferred by the
rotated control. The fitted rules use a shared logit
correction with L2 penalty 16, fitted only on mining
paths still missing after the prefix. The existing price
learner saw these mining paths, so this residual may not
transfer to a new distribution of misses.

| Change in log loss | 256 | 1024 | 4096 |
|---|---:|---:|---:|
| Visitation and price fit, half strength | +1.62% | +0.75% | +1.00% |
| Also match histograms, half strength | +0.91% | −0.56% | −1.70% |
| Also rotated histograms, half strength | +0.83% | −0.79% | −1.66% |
| Largest subset, two price units | −2.18% | −2.17% | −4.11% |
| Largest subset, four units | −2.55% | −2.03% | −5.80% |
| Rotated subset, four units | +1.71% | +1.83% | +3.25% |
| Contrast, four units | −1.94% | −1.47% | −5.32% |

**The untrained rule is strongest here.** At 4096 the
diagnostic still includes 18.60% of verified tune paths.
It does not tell us how often adaptation will change the
first answer. Try the ordinary and shifted best partial
fits with the matched discount, the contrast, and the
half-strength fitted predictor and visitation control.
At 256 and 4096 take the four-unit discount, at 1024 use
two units. Keep both ordinary and same-prefix restart
controls. The supervised fit at 256 loses to the starting
model, so drop it there.

See `launch/{local-src/,local.py,partial-signal.sh,lc-prep.py,lc-fit.py}`,
`lc-prefix.npz`, `lc-prep.log` and `lc-fit.json`.

## More predictive information can leave too little search

Traced tune, with the prefix charged inside the budget.
The word discount is four price units for 256 and 4096
attempts and two units for 1024. The fitted corrections use
half strength. The columns marked 4+ include longer tasks only.

| Rule | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% |
| Restart at 256 | 71.48% | 59.29% | 73.88% | 64.60% |
| Best at 256 | 72.16% | 60.18% | 74.57% | 65.49% |
| Contrast at 256 | 72.51% | 61.06% | 74.57% | 65.49% |
| Contrast at 1024 | 71.48% | 59.29% | 74.23% | 64.60% |
| Contrast at 4096 | 71.13% | 59.29% | 73.54% | 63.72% |
| Fitted at 4096 | 69.76% | 55.75% | 73.54% | 63.72% |

The strongest change in the diagnostic came from longer
prefixes. Their effect on full search was neutral or negative.
The strongest solve result comes from very early feedback.

Reordering and repeating the comparison, the contrast at
256 has median overheads of 12.75% CPU and 21.87% elapsed
at 10k, 4.28% CPU and 10.55% elapsed at 50k. The original
policy at 25% more attempts gives 71.82% and 74.57%.
This already cuts the advantage below a point. Extend to
the remaining cost controls before interpreting speed.
The final 50k restart timing in the reverse order was
interrupted, with no memory kill in the unit log.
Preserved the partial output, reran it under the same
cap and counted only the completed run. The replicated
paths, grades and charges agree with the original cells.
Independent replay agrees throughout.

See `launch/{local-tune,repeat-local,finish-local}.sh`,
`launch/{lc-check,lc-rotcheck}.py`, `lc{10,50}-proof.json`,
`lr-proof.json`, `interrupted-lr-3-50_256restart/` and
`audit-{lc10,lc50,lr}.json`.

### Completing the cost controls

The first clear covering runs in the longer block give
15k vs 10k and 75k vs 50k. Repeating with the contrast as
a common timing reference, ordinary search uses 23.25%
more CPU and 17.26% more elapsed at 15k than at 10k.
The contrast uses 7.16% and 14.78% more. The original and
restart both score 72.16% at 15k and 74.57% at 75k.
At double the original budgets these become 72.85% and
75.26%. No promotion. The contrast gains at most 0.35 points
at covered cost and at 50k it loses 0.88 points on 4+ to
the 75k control. Replay checks passed for every cell.
See `launch/cover-local.sh`, `audit-lx.json`, `lx-proof.json`.
The CPU cost measured at equal attempts also argues for
ways to use partial results without a restart.
