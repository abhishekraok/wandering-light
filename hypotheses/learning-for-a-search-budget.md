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
