# Can sampling deep searches recover what full practice teaches?

## Before fitting with randomly continued searches

**Give easy discoveries weight one and rare
discoveries the inverse chance of getting that
far.** [Shortening all practice searches](traced-when-to-stop-practice.md#deeper-practice-also-teaches-when-to-use-a-function)
preserved much of the useful library but lost
lessons about where to use it. [Predicting the
value of more practice](traced-predicting-practice-value.md)
proved difficult. Try an unbiased estimate of
the expensive teacher's action totals, using no
predictor. Compare its variance to the bias
from treating all observations the same.

This uses the [Horvitz–Thompson estimator](https://online.stat.psu.edu/stat506/Lesson03).
A connection with [active statistical inference](https://arxiv.org/abs/2403.03208)
is that we can afford some information on
every example, say the outcome of a cheap
search, and an exact label only on a subset.

* Use the earlier verified early-check teacher
  `d28z` on training sources. It makes an early
  proposal by searching backwards after 20% of
  its forward budget and checks the answer.
  Stop on accepted answers. On the rest take
  a fair coin flip per problem to decide
  whether to continue. Also try 25% and 75%
  continuation. Decide independently of all
  grades and program features. Reconstruct the
  outcome from saved attempts. Check overlap
  between training folds.
* For any **fixed** coding of the decisions,
  the expected sum of weighted action labels
  equals the full sum. This includes the
  cross-entropy gradient at fixed prices.
  It says nothing about the variance, the
  fitted model, or the effect of selecting a
  different library. Isolate this question
  using the same library discovered only on
  early successes within each fold. Compare
  unweighted, inverse probability, halfway
  between the two and a within-sample random
  permutation of the inverse weights. Include
  early alone and full. Normalize features
  and fit the ordinary frequency prior with
  the corresponding weights.
* Reuse the PCG fit and its regularization.
  Check the full fit. On the other sources
  compare the learned policy to full practice
  by KL divergence on priced actions and
  agreement of the rounded prices. Test
  prediction of real verified labels from the
  same teacher on excluded sources, especially
  4+ steps. Keep late and early labels separate.
  Repeat on independent continuation draws,
  pairing the competing fits. No tune, dev
  or locked test.
* Expect less bias on late lessons, but too
  much variance for the smallest sample. At
  50% predict that inverse or halfway weighting
  reduces mean divergence by 5% or more against
  no weighting and beats shuffled weights.
  Try actual solving if it also recovers at
  least half the lost log loss on long
  problems when a loss is present. Check
  coverage against the early-only baseline
  before proposing any reinvestment. This is
  a replay about learning. Charge actual
  compute before any efficiency claims.
  Prefix `d28iw` in `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## Inverse weighting helps on late problems and hurts the full policy

![Comparing what a sample of longer searches teaches](../reports/learning-value-20261221/sampling-deep-practice.png)

**Give observed lessons equal weight for
now.** At 50% continuation, doubling late
weights reduced excess loss on other late
solutions from 4.11% to 3.24%. It increased
KL divergence from the full policy by 16.41%
against equal weighting. Every draw went
in that direction. At 25% and 75% continuation
the corresponding increases were 22.86%
and 6.87%. The halfway adjustment recovered
more rounded prices yet also missed both
targets at 50%.

| Weights at 50% | KL recovered | Price agreement | All loss | Early loss | Late loss | 4+ loss |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 62.71% | 74.79% | +0.89% | +0.33% | +4.11% | +1.00% |
| Halfway | 61.63% | 77.58% | +0.98% | +0.54% | +3.49% | +1.02% |
| Inverse | 56.60% | 74.57% | +1.17% | +0.80% | +3.24% | +1.16% |
| Shuffled | 56.65% | 75.71% | +1.08% | +0.50% | +4.39% | +1.24% |

* KL recovered is the reduction in divergence
  from the full fit relative to using early
  answers alone. Prices and KL average equally
  across folds. Loss is excess held-source
  action log loss versus full practice,
  pooling action occurrences before averaging
  draws. The early library is fixed within
  each fold. Rebuilt every full rounded price
  with the ordinary learner. Checked the
  overlaps and early decisions.
* The teacher solved 63.57% early and 70.04%
  in all. Stopping early used 35.09% of
  attempts. Continuing half the time saves
  32.45% in expectation and retained 95.43%
  of verified lessons on average. Real time
  and solve rate after fitting remain unmeasured.
* Registration `255bf7de`. See `d28iw-results.json`,
  `launch/d28iwarchive.py`, `launch/d28iwcontrol.py`,
  `launch/d28iwfit.py`, `d28iwcontrol.log` and
  `d28iw.log`. 2026-12-29 Pacific.

## Before separating shared statistics from conditional lessons

The same random sample supplied an action
frequency, a distribution of solved questions
and lessons about which action to use in a
specific context. The last has many more
parameters. Could the learner correct only
its shared statistics?

* At 50% continuation, reuse the fixed libraries
  and draws above. Withhold the same sources.
  Cross ordinary or inverse weights for the
  frequency prior, feature center and scale,
  and conditional loss. Fit the same PCG model.
  Also adjust just the prior after fitting or
  project the correction onto the total weight
  alone, to isolate the change in effective
  regularization. Check both original endpoints.
* Predict that a corrected prior with unweighted
  conditional training will reduce KL to the full
  learner. Check it with either normalization.
  Use paired comparisons on the same draws.
  Require at least 5% less KL and a reduction
  of at least 25% in excess loss at 4+ relative
  to ordinary sampling, without increasing
  overall loss, before paying for new searches.
  In particular, check for gains that survive
  on early and late solutions separately.
  No changes to the teacher, tune, dev or test.
  Evidence prefix `d28ix`. 2026-12-29 Pacific.
