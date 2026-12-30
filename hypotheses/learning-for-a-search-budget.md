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

## The short search gain survives whole job timing

![Charging all stages](../reports/learning-value-20261221/paying-for-the-budget-loss.png)

**Advance to training tune.** After fresh practice
and independent grading the 10k mix solved 72.63%
against 72.04% for ordinary 10k. At that first
limit covering both median clocks the lead was
0.58 points [+0.09, +1.11]. At 4+ it was 0.98
[0.00, +2.07]. Wrong submissions changed by
−0.39 [−0.89, +0.10]. The 95% intervals are
paired by training source on the same requests
as the screen. This reproduces the same answers.

* Call time tied. Relative to ordinary 10k,
  median CPU for the fit rose 1.05% and
  elapsed rose 1.18%. Deployment cost 1.31%
  less CPU and 0.35% less elapsed. Median
  whole jobs cost 0.14% less CPU and 0.02%
  less elapsed. **Every** rotation had a
  different winner on CPU and elapsed. The
  median comparison is sensitive to noise.
  The cheaper ordinary 9k fit both clocks in
  every order and solved 71.94%. Against it
  the mix gained 0.68 points [+0.15, +1.23]
  and 1.12 [+0.13, +2.26] at 4+.
* Confirmed training source exclusion, checked
  weights and rounded prices against the
  untimed fit, matched submissions and charges,
  froze limits on times alone and regraded
  training and deployment. No tune, dev or
  test in this run. Registered in `1113898e`.
  See `d28rq-training.json`, `d28rq-frozen.json`,
  `d28rq-results.json`, `d28rq-every.json`,
  `launch/d28rqopt.py`, `launch/d28rqfit.py`,
  `launch/d28rqgrid.py`, `launch/d28rqscore.py`,
  `launch/d28rqsens.py` and
  `launch/plot-paying-for-the-budget-loss.py`.
  2026-12-30 Pacific.

## Before isolating the source of the gain

The search uses two ways to prove a solution.
The mix downweights the common forward route
but leaves the others alone. A simple form of
learning from search would be to pay more
attention to solutions the usual direction
failed to discover first.

* At the same limits, compare the equal mix to
  **half-strength** versions of initial weights,
  practice weights and permuted offsets. Match
  regularization to the mix's final effective
  mass. Include fixed weights 0.5 on eligible
  forward solutions and 1 elsewhere, then swap
  these weights. Also fit a constant per group
  that reproduces both final group masses from
  the mix, keeping the same penalty per unit
  of weight. This last diagnostic uses a second
  fit. Check the mix with quadruple optimizer
  steps. Reproduce ordinary and mixed decisions,
  freeze before grading, pair by training source.
* Expect the fixed forward discount to explain
  most of the gain. Credit the forecast only
  if it beats each matched control at 10k,
  including the group-mass control, by at least
  0.20 points with a positive paired 95% lower
  bound. Prefer a cheaper fixed rule if it
  qualifies under the initial timing screen
  and is within 0.20 points of the best. If
  none qualify, keep ordinary training. No
  tuning, dev or locked test. Prefix `d28rr`.
  2026-12-30 Pacific.

## Static weights recover nearly all the gain

![Matching the strength of each control](../reports/learning-value-20261221/matching-the-budget-weights.png)

**No evidence the forecast has to track individual
solutions.** The 10k mix tied shuffled offsets at
72.63%, a paired change of 0.00 points [−0.19,
+0.20]. It also tied matching the total weight
in each search direction [−0.20, +0.20]. Fixed
weights from the initial forecast and from
practice attempts both solved 72.58%.

* The mix ended with 51.01%, 50.23% and 50.12%
  as much weight per action for eligible forward
  solutions as for the rest, averaging folds at
  10k, 50k and 200k. Just halving forward
  weights gave +0.49 [−0.05, +1.03] against
  ordinary at 10k, missing the timing criterion.
  Halving the other weights gave −0.15
  [−0.63, +0.34]. The difference was +0.63
  [0.00, +1.27]. This is suggestive evidence
  for learning more from other routes.
* **Try the cheaper eligible rule.** On a
  forward practice solution costing N attempts,
  use weight 0.5 + 0.5 N / (N + B). Use 1
  elsewhere and normalize as before. Compared
  to ordinary the change was +0.54 [+0.10, +0.98],
  −0.24 [−0.73, +0.24] and +0.34 [−0.05, +0.74].
  At 4+ the respective changes were +0.56,
  0.00 and +0.14. These intervals are paired
  95% by source, on the same training folds.
* Reproduced base and mix decisions and charges.
  Confirmed static weights and relative masses.
  Quadrupling optimizer steps in the mix left
  the solve rates unchanged at every budget.
  Froze before regrading. No tune, dev or test.
  Registered in `58b47fd5`. See
  `d28rr-frozen.json`, `d28rr-results.json`,
  `launch/d28rrcore.py`, `launch/d28rrgrid.py`,
  `launch/d28rrscore.py` and
  `launch/plot-matching-the-budget-weights.py`.
  2026-12-30 Pacific.

## Before transferring the short search gain

* Fit on all ordinary mining sources at 20k.
  Use the same library learner and stopping rule.
  Evaluate the 10k equal mix and the
  simpler practice weights against ordinary
  on disjoint training-tune sources. Use the
  existing ordinary fit with weighted counts
  for the latter. Check agreement with the
  screen optimizer. Reuse
  practice per rotation, pay for it in each job
  and time fresh processes. Include ordinary
  9k, 10k, 10.5k, 11k and 12.5k for sensitivity
  to noise, extending outward to cover both
  median CPU and elapsed and find an affordable
  point on both. Freeze limits before independent
  grading. Check all repeat decisions and recover
  the price fits and training sources.
* Predict some improvement at 10k but expect
  uncertainty on this smaller split. Require
  at least 0.50 points over the first covering
  ordinary job and a positive 4+ change, with
  no loss against the same attempt limit, for
  a frozen dev comparison. Apply the rule
  separately to each method. Prefer the
  simpler method within 0.20 points. Require
  a paid fold check for the practice weights
  too if they qualify. Inspect 95% intervals
  paired by source and whether the gain survives
  at 10.5k. If this misses, retain the existing
  learner. No test. Prefix `d28rt`.
  2026-12-30 Pacific.

## The short search gain does not transfer to training tune

![Whole jobs on disjoint tune sources](../reports/learning-value-20261221/checking-practice-weights-on-tune.png)

**Keep ordinary training.** Neither rule
qualified for dev. On disjoint training tune,
ordinary at 10k solved 71.13%. The equal
mix fell to 70.45% and increased wrong
submissions from 17.18% to 18.56%. Practice
weights reached 71.48% with 17.87% wrong.
Ordinary 10.5k through 12.5k also solved 71.48%.

| Change in solve points | Mix | Fixed practice weights |
|---|---:|---:|
| vs ordinary 10k | −0.69 [−2.12, +0.67] | +0.34 [−0.71, +1.59] |
| vs affordable 12.5k | −1.03 [−2.62, +0.35] | 0.00 [−1.36, +1.39] |
| vs covering 15k | −2.06 [−3.96, −0.35] | −1.03 [−2.78, +0.71] |
| 4+ vs covering 15k | −5.31 [−9.73, −1.69] | −3.54 [−7.22, −0.83] |

* Relative to ordinary 10k, the mixed job
  took 2.05% more CPU and 2.76% more elapsed.
  Fixed practice weights took 1.43% and 2.28%
  more respectively. Deployment alone rose
  9.55% and 11.85% with the mix. At 12.5k
  ordinary was cheaper than both at the
  medians. This ordering sometimes reversed
  on CPU. At 15k both clocks cost more in
  every rotation. The bracket is coarse and
  the source-paired 95% intervals wide.
* Recovered source groups and confirmed disjoint
  training. The weighted counts with the existing
  optimizer reproduced the diagnostic optimizer's
  rounded prices. Checked decisions across orders,
  froze by cost and regraded. The terminal wrapper
  for grading ended with status 143. The separate
  service finished successfully, its measured
  process exited cleanly and all audits completed.
  No dev or test. Registered in `fb84fdd5`.
  See `d28rt-training.json`, `d28rt-frozen.json`,
  `d28rt-results.json`, `launch/d28rtfit.py`,
  `launch/d28rtgrid.py`, `launch/d28rtscore.py` and
  `launch/plot-checking-practice-weights-on-tune.py`.
  2026-12-30 Pacific.
