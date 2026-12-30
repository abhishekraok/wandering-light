# Can one final result teach several decisions?

## Before removing the answer between two calls

A programmer can leave choices to a learner.
If a transformation is followed by a test,
neither choice alone determines whether the
result is right. Assigning credit independently
can reward incompatible combinations. Learn
from all combinations that succeed using only
the final result and the external inputs to
the fragment. This draws on [probabilistic
logic programming with learned
choices](https://arxiv.org/abs/1805.10872)
and [learning from unnamed operations](traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order).

* Reuse the verified fixed-price practice of
  that study. Hide operation names. Partition
  each computation in postorder, pairing each
  unpaired parent with its first unpaired
  non-read child when available. Keep remaining
  operations as singletons. Show the kind of
  each argument, wiring, external operands and
  final output of each group. Hide the result
  on the internal edge. No grade, reference
  or named action in a learner record. Keep
  full visible task features as before.
* Enumerate every well-typed choice for
  each site. For pairs, evaluate the child
  and pass the result to its parent. Keep
  exactly the assignments giving the requested
  result over the observations. Compare one
  seeded example per task and all shown pairs.
  Check that the original actions occur in
  the matches independently. Keep any unmatched
  site in coverage. Compare a sample to an
  independent exhaustive enumerator.
* Initially divide a vote among joint
  assignments uniformly. Reweight by the
  product of learned action frequencies, with
  one pseudo-count per action, for three
  updates. Fit the ordinary PCG predictor on
  the resulting expected counts. Compare
  dividing independently over the surviving
  actions at each site with identical updates,
  no updates, choosing a single solution by a
  shared random action order, and conditioning
  the updates on the full request. Use typed
  candidates alone and known action names as
  controls. Check that the marginals sum to
  one vote per inferred site.
* On training sources excluded from all
  fitting, measure action log loss on the
  original verified paths. Report retained
  improvement over the named frequency prior
  relative to the named conditional model,
  source-paired differences and prediction
  quality at coupled choices separately.
  Also check how often independently picking
  the preferred choices produces an impossible
  pair on the demonstrations.
* Expect at least 85% retention with full
  examples and 65% with one. Look for a
  reduction of at least 0.5% in action loss
  on coupled choices versus independent
  credit. Advance the cheapest informative
  setting to new tasks with no demonstrations
  if it meets its retention target. Count all
  teaching and inference costs in any efficiency
  claim. No dev or locked test. Seed 894191,
  prefix `d28id`. 2026-12-29 Pacific.
