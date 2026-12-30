# Does an exception teach more than its frequency?

## Before emphasizing counterexamples in the question

A relation can hold almost everywhere, yet
a single exception rules out an explanation.
For example, one output containing a new
value rules out picking elements without
changing them. Does the learner discover
how to use such exceptions from search?
[Max pooling in PointNet](https://arxiv.org/pdf/1612.00593)
suggests asking which observations establish
the bounds of a set. Here keep both bounds,
including on continuous measurements.

* Retain every existing feature of a single
  example and the pooling over arguments.
  Change the observation across examples
  given to the price learner. Primary rule
  uses minimum and maximum for each feature.
  In the diversity coordinate divide the
  number of distinct outputs by the number
  of distinct pairs. Repetition alone should
  never change these prices. Compare the
  [present mean and standard deviation](../experiments/traced_fragments/policy.py),
  those moments on distinct pairs, midpoint
  and half range, mean and half range, and
  mean plus or minus one standard deviation.
  Include midpoint and half range mixed
  equally with mean and standard deviation.
  Keep width, PCG, regularization, vocabulary,
  training examples and stopping rule fixed.
* Reuse [the full solver comparison](learning-for-a-search-budget.md)
  and source exclusions. Measure new solves,
  broken successes, errors and executions
  at 10k and 50k with 20k practice, then
  200k with 100k practice, all using verified
  early exits. Check the original models,
  submissions and grades. Freeze before
  independent grading. Pair by generating
  source. Measure the fraction of prices
  changed when just the first pair is repeated
  until it has one extra copy per original
  pair. No search on the modified questions.
  This only checks invariance.
* At either practice length look for at
  least +0.50 points overall and +0.75 on
  4+, averaging deployment limits within
  practice length, with no individual loss
  over 0.25, at most +0.50 wrong and at
  most 5% extra executions. For timing
  prioritize the primary, then the largest
  qualifying gain above both the original
  and the mean plus or minus deviation.
  Compare any candidate at covered cost
  with practice, fitting and grading included
  before going beyond training. No dev or
  test. Prefix `d28sq`. 2026-12-30 Pacific.

## Keeping the extremes loses longer solutions

![Changing how a question is summarized](../reports/learning-value-20261221/one-exception-or-a-frequency.png)

**Keep the ordinary moments.** At 200k
minimum and maximum dropped the 4+ score
from 64.89% to 63.06%, a loss of 1.83
points [0.57, 3.16]. Overall the change
was −0.15 [−0.90, +0.62]. It used 4.34%
more executions. No pooling rule qualified.

* Among 4+ requests at 200k, the new rule
  repaired 0.56% and
  spoiled 1.83%. Another 0.56% lost their
  correct submission with no replacement.
  No previous blank became a solve.
* At 10k the extremes gained 0.34 overall
  [−0.44, +1.16] and 0.56 on 4+. At
  50k this became +0.10 [−0.58, +0.78]
  and −0.42. Keeping the mean alongside
  the half range reached 77.45% overall
  at 200k but still lost 0.56 on 4+.
* Repeating the first example changed
  48.84% of prices after 100k practice.
  The minimum and maximum rule prevented
  any change. So did simply removing
  duplicates before averaging. The latter
  kept 100.00% of submissions at every
  limit on the original requests. Stability
  alone offers no advantage here.
* Excluded training sources, 95% intervals
  paired by generating program. Kept the
  original stopping model throughout.
  Checked permutation and duplicate behavior,
  fit and submission parity with the original
  models and all grades independently. The
  repeated price fractions average over folds.
  Early attempts failed before search on
  dictionary indexing, then looking up a
  model by search limit instead of pooling
  method. Fixed both and reran from scratch.
  Registration `ae36130c`. 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sq-frozen.json`, `d28sq-results.json`,
`d28sq.log`, `d28sqrun.log`, `d28sqrepeat.log`
and `d28sqscore.log`. The final code is in
`launch/d28sqdata.py`, `launch/d28sqrepeat.py`
and `launch/d28sqscore.py`.
