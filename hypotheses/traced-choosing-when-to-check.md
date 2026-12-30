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

## A useful forecast still makes search slower

![Paired replay of whether to look for an early exit](../reports/learning-value-20261221/decide-whether-to-check.png)

**Keep checking whenever search reaches the
checkpoint.** The learned rule discarded 24.40%
of check opportunities. It kept 94.57% of the
correct early returns. Missing the rest proved
expensive, with CPU up 5.22% and elapsed up
5.04% before paying for the forecast. Checking
or waiting changed success on only 0.15% of
requests. Even perfect selection could raise
77.30% to just 77.35%.

| Selection rule at 200k | Checks taken | Correct exits kept | Solved | Solved at 4+ | Wrong | Attempts | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Check whenever reached | 100% | 100% | 77.30% | 64.89% | 18.31% | 100% | 100% | 100% |
| Predict success | 75.60% | 94.57% | 77.30% | 64.89% | 18.31% | 102.80% | 105.22% | 105.04% |
| Predict any offer | 76.92% | 94.57% | 77.30% | 64.89% | 18.31% | 101.77% | 104.81% | 104.67% |
| Train on all requests | 76.13% | 94.57% | 77.30% | 64.89% | 18.31% | 103.02% | 105.03% | 104.85% |
| Short request first | 68.97% | 78.26% | 77.35% | 65.03% | 18.31% | 106.66% | 108.65% | 108.59% |
| Random at matched rate | 75.60% | 75.18% | 77.29% | 64.88% | 18.34% | 106.50% | 105.72% | 105.63% |
| Always wait | 0% | 0% | 77.25% | 64.89% | 18.41% | 126.31% | 122.56% | 122.23% |

* Opportunities are requests where the early
  check spent attempts, 18.36% of all requests.
  The existing stopping rule actually returned
  a correct early program on 4.48%. Among
  opportunities the success predictor ranked
  a correct early candidate above an absence or
  a wrong one 77.70% of the time with half credit
  on ties. Request length scored 59.42%.
  Predicting any offer instead scored 68.83%.
* Thresholds from 70% of practice opportunities.
  The matched random control is an expectation
  inside each exclusion. Against it, predicting
  success gained 0.01 points [−0.02, 0.06],
  versus −0.05 [−0.15, 0.00] against length.
  The perfect choice gained 0.05 [0.00, 0.15]
  over always checking. Intervals are paired
  95% by generating source. At 40% and 90%
  training thresholds the main predictor
  still solved 77.30%. Both took longer.
* Summed search times per rotation and compared
  medians. These are replay estimates. No new
  fitting, grade or startup cost enters them.
  Verified common training, learned words,
  price arrays, model digests, repeated rows,
  predictions and grades. A first fit attempt
  looked for a row digest in the run summary.
  Used the model's training digest instead.
  An unavailable statistics import stopped
  the first analysis. Replaced it with direct
  pair comparisons. Neither attempt supplied
  results.
* Registration `f8a4e1b6`. In
  `checkpoints/learning-value-20261221/` see
  `d28mf-results.json`, `d28qd-frozen.json`,
  `d28qd-results.json`, `launch/d28qdfix.py`
  and `launch/d28qdread.py`. Training only.
  2026-12-30 Pacific.
