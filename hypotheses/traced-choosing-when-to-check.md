# Can a learner decide when to look for an early answer?

## Before predicting the value of a check from the request alone

The [combined solver](traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves)
learns which **answers to accept**. It still pays
for a backward check after a fifth of forward
search on every request that gets that far.
If experience teaches which questions merit the
interruption, the solver can decline a check
before doing the work. In particular, predicting
a useful answer differs from estimating a risk
after seeing a candidate.

* Use the already paired 200k deployments from
  the excluded training comparisons (`d28mf`).
  They use the same practice, learned operations,
  price model, generated questions and limits.
  The choice is between making the early check
  with the trained stopping rule or waiting
  entirely. Verify that the practice and prices
  agree. Read the grades and timing records
  only after freezing the predictions.
* In each exclusion use only the corresponding
  100k practice search with fixed prices.
  For each request where the early check
  made attempts, label whether it produced
  a verified correct early answer. A second
  learner predicts whether any answer was
  offered. Fit ordinary ridge with the existing
  question features, a free intercept, the
  same variance floor and regularization of
  16. No program or trace features at inference.
  Set the threshold for checking the highest
  70% of the relevant training requests and
  inspect 40% and 90% separately. Also try
  training on every practice request, shorter
  questions first, waiting everywhere, checking
  everywhere and a random policy matched to
  the realized share of check opportunities.
  Compare ranking and downstream consequences.
* Measure solve rate on all and 4+ requests,
  the share of useful early exits retained,
  wrong answers, attempts and the costs of
  selected searches in the prior timing
  rotations. Pair by source. For diagnosis
  report the perfect choice of outcome,
  ignoring differences in work. Regrade the
  underlying answers and check equality of
  repeated rows aside from timing. This replay
  leaves out fitting and invoking the new
  predictor. Do not claim an end-to-end saving.
* Expect a more accurate forecast than length
  but little room to improve the whole job.
  Require at least 5% lower median search CPU
  and elapsed with a saving in each rotation
  and losses of at most 0.10 points overall
  and 0.25 on 4+, or at least 0.50 points
  more solves overall without higher cost or
  lost longer solves. Require an advantage
  over random and the length control before
  timing a learned policy. No dev or test.
  Evidence under `checkpoints/learning-value-20261221/`,
  prefix `d28qd`. 2026-12-30 Pacific.
