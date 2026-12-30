# Can we predict a new search from the answers of earlier searches?

## Before hiding a family of policies

[Predicting the cost of a path](traced-predicting-search-changes.md)
does not tell us which solution another search
would submit. This matters when many programs
fit the visible examples and the earlier one
can be wrong. How far can we get with the
**actual competition** between programs already
found? The aim is a cheap way to evaluate or
train a new policy. No additional search would
be needed to try an update.

### Reconstruct a choice under new prices

* For each request take the distinct expanded
  programs and abstention seen under the old
  policies. Use each program's first logged
  construction. Assign energy E to a program
  under a policy by the [log bound on competing
  expressions](../experiments/traced_fragments/volume.py)
  at its rounded price. Use the same bound for
  terminal joins. Give a constant energy across
  policies to abstention, indexed answers and
  affine answers. Subtract each program's mean
  energy over the old policies.
* Fit one intercept b per program. Use
  P(program | policy) proportional to exp(b − E).
  Adjust intercepts until mean probabilities
  across the old policies match observed choice
  frequencies. This assumes the hard-to-model
  part of each program's accessibility stays
  approximately fixed when prices change.
  Evaluate at the hidden policy's prices.
  The adjustment is related to [reweighting
  across energy models](https://arxiv.org/abs/0801.1426).
  Search is deterministic. There is no
  equilibrium or unbiasedness claim here.
* Compare ordinary search's answer, vote
  fractions, nearest old policy by L1 distance
  of rounded prices and multiplying vote
  fractions by exp(−E) without fitting. Check
  half and double energy, reversing the change
  at prediction and cycling the hidden prices
  among the methods in that family. Verify
  normalization, calibration, invariance to
  program-specific shifts and identical prices.

### Test without running another search

* Take the audited 10k, 50k and 200k excluded
  training requests from [refitting
  prices](learning-by-refitting-search-prices.md#the-logistic-fit-still-works-well-on-stack-programs)
  (ridge, replace mass or local odds within
  argument types), [budget training](learning-for-a-search-budget.md)
  (moving, half and teacher) and [adaptive
  penalties](traced-learning-a-basis.md#before-learning-a-penalty-from-repeatable-updates)
  (agreement, 8, 32). Use ordinary as a common
  anchor. Hide all results for a family at once.
  Rebuild every policy using only its practice
  complement. Give the predictor only other
  families' answers, the anchor and the price
  vectors. Freeze before independently grading
  all choices. The earlier aggregate scores
  are known. These are retrospective estimates
  on training sources. No tune, dev or test.
* Report perfect choice over all policies and
  how much requires replacing a wrong submission.
  For a hidden policy report exact program
  coverage, coverage of actual gains and losses
  and top choice agreement. Measure changes in
  grade even when the program is new. Summing
  predicted probability on old correct answers
  gives a solve probability. Use squared error
  against the hidden outcome on **all** requests.
  Inspect both the total and the part on which
  earlier policies disagree in correctness.
  Compare predicted and actual solve ordering
  within each family, half credit on a predicted
  tie. Report the same comparisons for 4+.
* Predict most gains at 200k will require
  replacing a plausible answer. Expect the
  calibrated competition to improve on vote
  fractions. To pursue policy optimization
  require at least 10% less squared error
  overall at one limit with positive source-
  paired 95% lower bound, correct direction
  in every family, an advantage over cycling
  prices and at least 70% pairwise order
  accuracy there. Otherwise isolate whether
  the missing piece is unseen programs or
  predicting the choice among known ones.
  No time or solve gains claimed from replay.
  Prefix `d28sb` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
