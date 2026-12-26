# Can action prices learn from the work they cause?

## Before matching action frequencies, 2026-12-26 Pacific

A solver can learn that a step is common in successful
paths and still spend too much time trying it. An action
combining two earlier values can have many more possible
calls than one consuming a single input. Conversely,
some highly useful actions rarely get a turn. Count
what the policy actually tries and feed back that
discrepancy at its next update.

This takes the idea of comparing feature counts from
[maximum entropy inverse reinforcement learning](https://cdn.aaai.org/AAAI/2008/AAAI08-227.pdf).
Here there is no expert, trajectory distribution or
likelihood gradient. Use the search's own submissions.
[Operation credit](traced-operator-credit.md) limited the
fuel of a call in the same search. [Failure prices](traced-fragment-search.md#training-on-the-remaining-tasks-and-using-failed-fits)
used external grades. This rule observes only attempts
and actions in a submitted path.

* For each request with a submitted program count the
  primitive actions in its chosen path and in all attempted
  applications, successful or otherwise. Exclude reads
  and newly invented calls from **both**. Keep the
  existing learner unchanged, including its ordinary
  expansion of learned calls. Normalize the attempt
  histogram to the length of that primitive path. Sum
  the two histograms over earlier batches, obtaining
  use U and effort E in common units. Leave the original
  conditional logits and new functions alone. Add
  `0.5 log((U+8)/(E+8))` to the primitive logits.
  The smoothed ratio is one when they match. The
  additional state is two numbers per primitive.
* Run the [forward stream](traced-learning-without-requests.md#order-zero-first-submissions-and-frozen-transfer)
  at 50k with equal starting prices and the standard
  growing ridge learner. First answers only, no grade
  in training. Try the reverse sign, full and quarter
  strength, shuffling the correction inside argument
  signatures, pooling by signature and using the
  conditional model's frequency prior again as a
  sharpening control. Compare to the uninstrumented
  learner and the new recorder with correction off.
  Check original answers and work, independently
  regrade, and replay the statistics. Report how
  different the actions used are from those tried.
* Expect half strength to help more than sharpening,
  especially on long questions. Screen on order zero.
  Repeat the primary and any strength adding 0.5 points
  overall with higher 4+ or saving 10% on both clocks
  for at most 0.5 points lost. Include controls at
  50k, 62.5k, 75k, 100k then double for coverage.
  Keep orders together in source-paired 95% intervals.
  Count the whole stream including learning, prediction,
  instrumentation and grading.
* Also test the same statistic on both [typed list
  streams](search-learning-across-machines.md) with
  the type heuristic, 1024 calls, order zero, no
  backward steps or added functions. Group by input
  and output type for the controls. Keep the same
  screen. Here one result has many alternative paths
  but there is no Cartesian product of argument
  choices. A reversal would narrow the explanation.
  Require positive lower bounds over ordinary learning
  at covered cost and a gain on 4+ for any claim of a
  solve advantage. No dev. Do not use the locked test.

Evidence under `checkpoints/learning-value-20261221/`
in the main checkout. Prefixes `xp` and `xt`.
