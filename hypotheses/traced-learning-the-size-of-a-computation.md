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
