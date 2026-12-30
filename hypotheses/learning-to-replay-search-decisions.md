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

## Repricing predicts outcomes but misses close decisions between policies

![Program coverage and prediction accuracy](../reports/learning-value-20261221/replaying-a-change-in-search.png)

**Use the logs for prediction. Avoid selecting
a solver just by adding up the predictions.**
At 200k the proposed replay cut squared
error by 24.32% [19.87%, 28.67%] relative
to voting. It improved on votes within each
family. Yet it ordered the solve rates of
the hidden policies correctly only 50.00%
of the time. The corresponding figures at
10k and 50k were both 44.44%. This misses
the threshold for policy optimization.

| Less squared error than votes | 10k | 50k | 200k |
|---|---:|---:|---:|
| Reprice with fitted intercepts | 19.11% | 18.59% | 24.32% |
| Same, on old grade conflicts | 34.90% | 31.24% | 43.94% |
| Double energy | 23.26% | 21.58% | 27.77% |
| Without fitting | 17.08% | 15.15% | 21.96% |
| Cycle the hidden prices | 3.79% | 3.21% | 6.45% |
| Ordinary grade alone | −23.79% | −25.84% | −14.62% |
| Nearest prices | −20.24% | −25.84% | −18.34% |

* At 200k a perfect choice among all searches
  could raise ordinary solves from 77.30% to
  81.20%. Of that potential gain **93.75%**
  needs replacing an apparently successful
  answer. At 4+ the ceiling rises from 64.89%
  to 68.54%, and replay cuts error by 22.62%.
  No ceiling includes costs.
* When the hidden search changed its answer
  at 200k, the archive included its exact
  choice 46.04% of the time. A top prediction
  from replay matched it 27.86% of the time
  vs 12.41% from votes. Coverage was 63.88%
  on new solves and 37.22% on lost ones.
  Cases without the hidden program accounted
  for 71.27% of remaining squared error.
  Those without even the correct grade in
  the archive accounted for 58.99%. Better
  selection among familiar answers alone
  cannot remove those errors.
* Matched all prior grades after freezing the
  family exclusions and predictions. Paired
  95% intervals resample generating sources,
  grouping all forecasts of the same request.
  Policy orders compare the small set of
  within-family pairs with unequal solve
  rates. The initial balancing iteration
  failed to converge on nearly separated
  choices before freezing. Solved the same
  equations by bisection or damped Newton
  updates. Calibration and invariance checks
  passed. No tune, dev or test.
* Registration `141b5095`. See
  `d28sb-frozen.json`, `d28sb-results.json`,
  `d28sb-audit.json`, `launch/d28sbfix.py`,
  `launch/d28sbbalance.py`, `launch/d28sbscore.py`
  and `launch/plot-replaying-a-change-in-search.py`.
  2026-12-30 Pacific.
