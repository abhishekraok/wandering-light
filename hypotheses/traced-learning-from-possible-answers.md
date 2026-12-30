# Would a possible next observation change the search policy?

## Before estimating how much the learner could change

Suppose a particular instruction appears in
the answer to the current question. How much
could it then raise its own probability?
An initially unlikely instruction might be
easy to reconcile with the previous lessons
or it might contradict them. This is an
approximation inspired by [predictive
normalized maximum likelihood using influence
functions](https://arxiv.org/abs/2011.10334).
An earlier [unfamiliarity test](traced-uncertain-predictions.md)
shrunk every logit on a question together.
Here the possible improvement varies by action.

* Keep the practice, solutions, vocabulary,
  fitted coefficients, early stopping rule
  and budgets of the [shared policy](traced-roles-across-examples.md#changing-shared-training-explains-the-single-input-loss).
  Standardize as before. Rotate into the
  feature basis of the [price fit](../experiments/price_fit.py).
  For feature j and action a, take the diagonal
  curvature of the regularized likelihood
  at the fitted weights. This is 16 plus
  the sum over lessons of mass times
  xⱼ² pₐ(1−pₐ). No evaluation examples enter
  this calculation.
* For a new standardized and rotated question
  x, hₐ is the sum of xⱼ² over those respective
  curvatures. For each possible action y,
  take one step on the hypothetical observation
  y using the inverse diagonal curvature.
  Score y by its own softmax probability
  after changing logit a by
  η hₐ (1[a=y] − pₐ). Normalize all these
  self scores and charge the usual clipped
  rounded prices. No actual update persists.
  Compute all scores with a single shared
  denominator and one correction per action.
  Verify against independent explicit updates.
* Use η = 1/8 primarily. In the absence of
  data, a standardized row with squared norm
  near 200 would then move a rare logit by
  about 1.56. Check a full observation and
  1/32 for scale. At 1/8 average h over
  actions on each question, or over practice
  questions separately for each action.
  Also match the entropy of the primary
  predictions per question by changing
  the temperature of the original prediction.
  Compare a fixed permutation of h across
  actions. Seed 193273. Check top choices,
  price changes, and actual submissions.
* Average 100k and 200k on excluded training
  sources, pairing by generator. Expect a
  larger gain at the short limit. Require
  at least 0.50 points with positive lower
  95% limits over original and matched
  entropy, better 4+, at most 0.50 points
  more wrong and at most 5% more executions
  to advance to a paid run. This screen
  reuses fits, so cannot establish cost.
  No dev or locked test. Prefix `d28oj`.
  2026-12-30 Pacific.

## Targeting exploration by the hypothetical update did not help

![Possible next actions against a temperature control](../reports/learning-value-20261221/pricing-possible-next-actions.png)

**Keep the original prices.** The main rule
changed the highest probability action on
4.34% of questions, 53.75% of rounded prices
and 4.77% of submissions including blanks.
The solve change was 0.00 percentage points
[−0.42, +0.44] against original and −0.17
[−0.56, +0.21] against changing temperature
to match entropy. On 4+ it cost 0.49 points
[−1.41, +0.42] against original.

| Step or control | 100k | 200k | Mean | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|
| Original | 76.57% | 77.30% | 76.94% | 63.97% | 18.14% |
| 1/8 | 76.52% | 77.35% | 76.94% | 63.48% | 18.10% |
| 1/32 | 76.28% | 77.20% | 76.74% | 63.48% | 18.44% |
| Full | 72.92% | 73.55% | 73.23% | 58.29% | 20.00% |
| Average over actions | 76.67% | 77.30% | 76.98% | 63.48% | 18.05% |
| Average over training | 76.52% | 77.40% | 76.96% | 63.62% | 18.17% |
| Shuffle | 76.62% | 77.06% | 76.84% | 63.55% | 18.22% |
| Match entropy | 76.72% | 77.50% | 77.11% | 63.83% | 17.85% |

* The mean leading probability fell from
  21.89% to 18.39%, or to 3.18% for a full
  observation. That large update lost 3.70
  points [−4.89, −2.56] and required 27.79%
  more executions. The main update used
  0.43% fewer executions. No timing claim.
* Checked the curvature formula and compared
  normalization with independent explicit
  per-action updates on a systematic subset.
  Matched the entropy per question. Verified
  the fits, deployment controls, stopping
  decisions and grades. Paired 95% intervals
  across generating sources. No dev or test.
  The first driver passed an extra argument
  before deployment. Removed that argument
  and ran from the start.
* Registration `b19600b6`. In
  `checkpoints/learning-value-20261221/` see
  `d28oj-results.json`, `d28oj.log`,
  `d28ojfix.log`, `d28oj-cells.log`,
  `launch/d28ojgrid.py`, `launch/d28ojfix.py`,
  `launch/d28ojcore.py`, `launch/d28ojentry.py`
  and `launch/d28ojcell.sh`. 2026-12-30 Pacific.
