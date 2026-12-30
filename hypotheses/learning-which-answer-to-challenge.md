# Which answer should a learner challenge?

## Before choosing a second opinion from the first program

[Detecting suspicious answers](traced-agreement-across-searches.md#selecting-likely-errors-buys-expensive-reviews)
can send a second solver to expensive
problems where it makes the same mistake.
Ask instead **how hard it would be for a
different learner to find the same answer**.
This can use information already in the
first search. It needs no second search
until a challenge has been chosen.

### What is inexpensive to question?

* Use the ordinary solver and the nine changes
  in [the replay study](learning-to-replay-search-decisions.md)
  with their original practice folds. Use 200k
  first. Check 10k and 50k. Consider the
  first solver's ordinary and joined programs,
  including early joins. Leave abstentions,
  affine and indexed answers untouched.
  Score against all requests.
* For each answer p and each possible challenger
  measure the change D(p) in the log bound
  on the number of trees at that program's
  price, challenger minus first. Predict that
  re-finding p would take the old attempts
  plus one, multiplied by exp(D(p)/2) and
  capped at the search limit. The coefficient
  comes from [earlier effort forecasts](traced-predicting-search-changes.md#half-the-predicted-change-in-log-volume-works-better).
  Predict the chance of a useful disagreement
  by max(0, 1 − exp(−D(p)/2)). This heuristic
  treats only a slowdown as grounds for doubt.
* Pick the largest such chance per predicted
  attempt, adding 1% of the limit as a fixed
  overhead to the denominator. Choose at most
  one reviewer per question. Take the same
  priority order across questions, stopping
  at a predicted 5% extra attempts over the
  entire batch. Use the overhead for ranking
  only. Check 10%, 20% and unrestricted
  review. Compare the largest displacement,
  the most changed prices (L1), random ordering
  and cheaper re-finding first. Also compare
  ordering by displacement within the same
  set of reviewers as the primary method.

### Is there enough room to recover?

* Run a selected challenger to termination
  using the recorded search. Switch only if
  it finds a program with fewer attempts.
  Compare switching on every new answer,
  and using the [work estimate](../experiments/traced_fragments/volume.py)
  to compare the two answers at intermediate
  prices. For this last diagnostic add D(p)/4
  to the first log attempts and subtract
  D(q)/4 from the second log attempts, using
  log(1 + attempts). Exclude answers without
  a supported price from this last comparison.
* Freeze choices and the switches before joining
  earlier verified outcomes. Recheck original
  solve rates. Give the perfect choice between
  the first and selected answers as an upper
  bound. Report repairs, regressions, longer
  problems, actual extra executions and attempts,
  and 95% intervals paired by source program.
  Check whether a bigger slowdown predicts
  more disagreements on all eligible pairs.
* Expect better targeting than just choosing the
  most different prices. Require at least 0.5
  percentage points of actual solve gain with
  a positive lower bound, gains at 4+ and a
  lead over the controls for a live comparison.
  Look at selection further only for at least
  one point of possible improvement within
  10% extra executions and attempts. There
  are no time savings assumed from sharing
  a prefix. Deliberately omit costs of the
  extra fits and forecasts for this screen.
  Training exclusions only. No dev, tune or
  locked test. Prefix `d28sg` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
