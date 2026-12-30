# When has the learner made a solution cheap enough?

## Before fitting to a search budget

[Better prediction can cost solutions](learning-by-refitting-search-prices.md).
Cross-entropy rewards improving the odds of a
program even when the solver already finds it
cheaply. Try giving it less attention **as it
becomes affordable during training**. This differs
from [fixed lesson weights](traced-learning-progress.md)
and from [optimizing the volume of search](traced-pricing-search-volume.md).
[Levin tree search](https://ijcai.org/proceedings/2023/624)
motivates training on a model of search work.
Here the target is finding each program by a
specific limit. The effort model is empirical.

For a verified forward solution from practice,
let N be the observed attempts, C the program's
price including reads, and t and z the slope
and intercept of the [tree count bound](../experiments/traced_fragments/volume.py)
at practice prices. Compute T and Z the same
way using the new library and **marginal**
rounded prices. Keep those fixed as the policy
changes. Write L for the negative log probability
of the actions in the recoded answer, R for
the price of its remaining reads. Approximate
the new log effort by

    u = log N + (T (2 L + R) + Z − t C − z) / 2.

This uses the [earlier square root rule](traced-predicting-search-changes.md#reprice-the-computation-when-the-language-changes).
Use the ordinary recoding throughout and continuous
prices in L. For limit B try minimizing

    log(1 + exp(u − log B)) / T.

The derivative with respect to L is the ratio
of forecast effort to forecast effort plus B.
The loss is convex in the price logits. It is
equivalent up to scaling to negative log success
under a logistic model of uncertainty in log
work. There is no claim that search itself obeys
that model. Leave the original log loss on
solutions found by reverse search or without a
positive attempt. They have no calibrated effort
estimate.

* Keep the [stack comparisons](learning-by-refitting-search-prices.md#before-checking-which-decisions-matter-in-expression-search)
  and the actual deployment cap for B. Normalize
  gradients by a constant so the initial weighted
  action mass matches the ordinary fit. Try full
  adjustment then average with ordinary loss.
  Compare static weights set at the marginal
  predictor, static weights from practice attempts
  alone, permuting the intercepts u − TL between
  eligible requests with seed 0, and unweighted
  fitting with penalty matched to final effective
  label mass. Keep the vocabulary, center, scale
  and prior fixed. Start from the same prices.
* Keep penalty 16 except for that control and
  use the same preconditioned solver. Check
  derivatives, price and effort reconstruction,
  departure of the final weights from the initial
  ones, and optimization error. Reproduce base
  submissions and work. Regrade independently
  after freezing. Compare search attempts,
  executions, solves, wrong answers and 4+
  solves with paired intervals by training source.
* Expect most improvement at 10k. Take a rule to
  timing if it beats ordinary by 0.50 points or
  more with positive paired 95% lower bound,
  improves 4+ there, and loses at most 0.25
  points elsewhere. Also consider a saving of
  10% of executions with at least the same solves
  and that same tolerance elsewhere. Prefer
  a simpler fixed rule within 0.20 points of
  the best qualifying one. Require beating
  the static weights, permutation and penalty
  controls to credit the moving estimate. If
  this misses, distinguish changes in finding
  a program from changes in which answer wins.
  No dev or locked test. Prefix `d28rp` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## A mixture helps at the shortest limit

![Search-budget training](../reports/learning-value-20261221/effort-versus-budget.png)

**Time the equal mix at 10k.** It moved solves
from 72.04% to 72.63%, 4+ from 53.51% to
54.49%, and wrong submissions from 16.07% to
15.68%. New solves from blanks outweighed
losses to blanks by 0.34 points. Correcting a
wrong answer outweighed spoiling a correct
one by 0.24 points. It used 0.28% more attempts
and 0.24% fewer executions. The 95% intervals
below resample paired training sources. These
are screens on reused folds.

| Change vs ordinary, points | 10k | 50k | 200k |
|---|---:|---:|---:|
| Mix | +0.58 [+0.09, +1.11] | −0.15 [−0.67, +0.35] | +0.10 [−0.34, +0.53] |
| Mix on 4+ | +0.98 [0.00, +2.07] | +0.14 [−0.96, +1.23] | −0.56 [−1.54, +0.41] |
| Full | −1.36 [−2.39, −0.35] | −1.80 [−2.83, −0.80] | −1.27 [−2.29, −0.25] |
| Full on 4+ | −2.81 [−4.84, −0.84] | −3.37 [−5.30, −1.54] | −4.07 [−6.01, −2.24] |

* At 10k forward solutions supplied 74.00% of
  ordinary action mass. After weighting at
  initialization, they supplied 27.68% in the
  full rule and 61.75% in the mix. In the mix
  the normalized weights changed by more than
  0.10 on 21.61% of the action mass during
  fitting. The final gradient weights totaled
  93.78% of ordinary. The model forecast every
  eligible practice solution within budget at
  the end. That forecast has no independent
  calibration here.
* **The moving forecast gets no credit yet.**
  The mix beat the full-strength fixed initial
  weights by 1.12 points and permutation by
  1.90 points at 10k. Against practice weights
  it gained 0.49 [−0.28, +1.26] and against
  matching the full rule's final regularization
  it gained 0.15 [−0.34, +0.63]. These controls
  changed the treatment of reverse solutions
  more than the mix did.
* Checked gradients and curvature by finite
  differences, static fits with the ordinary
  optimizer, the growth equation, identity
  effort at old prices, original submissions,
  charges and grades. Quadrupling solver steps
  changed 1.00%, 3.34% and 2.72% of rounded
  prices on the held-out requests with the full
  loss, versus 0.09%, 0.10% and 0.07% with the
  mix, averaging folds. The full rule is also
  harder to optimize. The tighter fit was a
  price check only.
* No dev or test. Registration `6bb8e077`.
  See `d28rp-frozen.json`, `d28rp-results.json`,
  `d28rpcheck-accuracy.json`, `launch/d28rpcore.py`,
  `launch/d28rpgrid.py`, `launch/d28rpscore.py`,
  `launch/d28rpcheck.py` and
  `launch/plot-effort-versus-budget.py`.
  2026-12-30 Pacific.

## Before charging for the new loss

* Repeat 20k practice and the 10k equal mix on
  the same excluded training sources. Time the
  whole job including practice, fitting, solving
  and grading. Reuse practice inside a pair and
  charge it to each. Keep the same stopping and
  search, strip diagnostic checks from the timed
  fit and reproduce learned prices, submissions
  and charges. Use fresh processes, warm compiled
  code and rotated order.
* Compare median totals across folds for both
  CPU and elapsed time. From 10k, try ordinary
  at 10.25k, 10.5k, 11k, 12.5k, 15k, 20k, 25k,
  30k, 40k, 50k then double as needed, or
  decrease by 1k to 5k then halve. Freeze the
  first limit covering the mix on both clocks
  and the largest affordable one before
  regrading. Inspect sensitivity to rotation.
* Predict the extra fit cost eats into the
  short search gain. Take it to training tune
  if the gain against the covering limit reaches
  0.50 points with positive source-paired 95%
  lower bound and positive 4+ change. Keep the
  question of which training signals matter
  separate. No dev or test. Prefix `d28rq`.
  2026-12-30 Pacific.
