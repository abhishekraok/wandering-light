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
