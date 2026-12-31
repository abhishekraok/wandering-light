# How much larger than the problem should an intermediate result be?

## Before learning a scale from solved problems

A [limit on the cost of a single call](traced-pricing-execution.md#scaling-a-call-limit-by-the-request-misses-expensive-solutions)
lost expensive correct programs. Search also pays a
different cost. Making a large value available as an
input can invite many more large calculations.
Can the learner keep expensive steps and still
avoid these branches? Look at what actually went
between the inputs and the output of a solved problem.

* Replay the verified programs from 100k practice
  after compression with 96 learned functions.
  Check each step and the expanded program against
  the visible examples. Ignore reads, literal calls
  and the root. For each shown pair compare a list's
  tree size with the largest endpoint tree in that
  pair. Compare an integer's absolute value with
  the largest absolute integer leaf **or tree
  size** at either end, with a minimum scale of
  one. For each program take each maximum ratio
  over all its steps and examples with a floor of
  one. Learn the 95th percentile separately for
  the two kinds, rounding up on the training ranks.
* In the [combined solver](traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
  with compiled loops, discard a computed
  intermediate column if it exceeds either
  corresponding limit on any example. Exempt reads,
  literal calls and direct final matches. Apply
  the same rule to generated questions, recomputing
  their scale. Keep all proposal charges. Do not
  try to bound the work inside a function.
* Compare to the 90th and 99th percentiles,
  no growth allowed, an absolute 95th percentile
  without dividing by the scale, and the 95th
  rule on each kind alone. Require identical
  submissions and work with filtering disabled.
  Freeze results, verify early choices, regrade,
  and compare attempts, executions, costs,
  accuracy, wrong answers and 4+ at 10k and
  175k on training tune. Report the cost of
  replay separately.
* Predict 10% less search CPU at 175k with
  at most 0.35 points lost at either limit
  and no more than a point lost at 4+ at 175k.
  Also repeat for a gain of a point at either
  limit with a positive 4+ change there and
  the same overall tolerance at the other.
  Repeat qualifying rules and simple controls
  with rotated order before advancing. Compare
  to the absolute threshold and no growth before
  crediting the learned scale. Require excluded
  training sources, full CPU and elapsed cost
  including practice and learning, and positive
  lower bound by generating program at covered
  cost before dev. No locked test. Evidence
  prefix `d28ug` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Limiting intermediates removes useful programs

![Cost and solves when reuse is limited by output size](../reports/learning-value-20261221/the-size-of-an-intermediate-result.png)

**Keep large intermediates.** At 175k the
95th percentile saved 15.83% of VM calls but
lost 3.09 points of solves [−5.80, −0.68]
on training tune. Wrong answers went up by
4.12 points. The lighter 99th percentile
changed 4.12% of submissions and missed
both screens.

| Limit | 10k solved | 175k solved | 4+ | Wrong | Attempts | Search CPU |
|---|---:|---:|---:|---:|---:|---:|
| Original | 73.20% | 77.32% | 69.03% | 17.87% | 100.00% | 100.00% |
| 99th percentile | 72.51% | 76.98% | 68.14% | 18.90% | 105.67% | 95.13% |
| 95th percentile | 71.13% | 74.23% | 65.49% | 21.99% | 112.37% | 90.65% |
| 90th or no growth | 70.45% | 73.20% | 64.60% | 22.68% | 115.94% | 86.04% |
| Absolute 95th | 71.13% | 75.26% | 66.37% | 19.93% | 117.04% | 87.96% |
| Lists only, 95th | 71.82% | 75.95% | 66.37% | 18.90% | 108.29% | 98.06% |
| Numbers only, 95th | 72.51% | 75.60% | 68.14% | 20.62% | 106.97% | 98.27% |

* The last four columns use 175k. Attempts
  and CPU are relative to the original.
  The main rule allowed no growth for lists
  and a factor of 1.5 for numbers. The two
  limits together covered 92.28% of verified
  practice programs. Even no growth covered
  90.33%. The 99th percentiles were 2.8 and
  about 7.06 respectively.
* The main rule saved just 1.54% of full
  deployment CPU and 1.10% elapsed. Single
  timings exclude practice and the 4.38 CPU
  seconds spent replaying and checking paths.
  Disabled filtering and both equivalent
  limits agreed on all decisions and work.
  Independent regrading agreed throughout.
  No repeat or dev. Registration `b835d11b`,
  2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28ug-learn.json`, `d28ug-frozen.json`,
`d28ug-results.json`, `audit-d28ug10000.json`
and `audit-d28ug175000.json`. Under `launch/`
see `d28uglearn.py`, `d28uggrid.py`,
`d28ugcreate.py`, `d28ugcpp.hpp`, `d28ugentry.py`,
`d28ugcell.sh` and `d28ugscore.py`.
