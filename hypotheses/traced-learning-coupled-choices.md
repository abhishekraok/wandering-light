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

## A hidden value still lets an answer teach two choices

![Joint credit through a missing value](../reports/learning-value-20261221/credit-through-a-hidden-value.png)

**Joint credit retained 84.28% [81.65%,
86.97%] of the named learner's improvement
with one example and 98.22% [97.24%, 99.20%]
with all shown examples.** The improvement is
the reduction in action log loss over using
the named frequencies. It measures predictions
on excluded training sources, before search.

| How a demonstration votes | One example | All examples | Coupled, one example | Impossible pair, one example |
|---|---:|---:|---:|---:|
| Pick the first valid assignment in random order | 29.59% | 92.84% | −26.95% | 0.00% |
| Divide uniformly over assignments | 63.68% | 95.02% | 39.90% | 18.66% |
| Reweight sites separately | 79.87% | 97.82% | 64.85% | 36.81% |
| Reweight assignments jointly | 84.28% | 98.22% | 75.03% | 9.14% |
| Jointly with context | 79.93% | 94.85% | 65.55% | 4.59% |

* **What the learner does.** For each possible
  assignment of operations to the connected
  sites, run the resulting program. Give every
  successful assignment weight proportional
  to the product of its operations' frequencies.
  Divide by total successful weight. Each
  operation receives its share summed across
  assignments. Update frequencies from those
  votes with smoothing, then repeat. Fit the
  usual policy to the final votes. The
  context variant uses the fitted predictor
  during the updates too.
* An example makes choices coupled if
  individually feasible actions can be
  combined into an infeasible pair. Of all
  steps, 77.71% were paired. With one example,
  57.51% of pairs were coupled. With all
  examples, 9.33% were. Respectively 16.95%
  and 70.61% of pairs had a unique solution.
  The last column measures how often taking
  the most credited action at each site
  independently would fail the demonstration.
  Even joint training can do this. Decoding a
  whole valid assignment avoids it by design.
* With one example, joint frequency updates
  lowered loss by 1.37% [1.09%, 1.67%] over
  separate updates. On coupled choices the
  reduction was 2.16% [1.74%, 2.60%]. With all
  examples, the changes were 0.13% [−0.01%,
  0.28%] and 2.37% [1.43%, 3.45%]. Operand
  types alone lost 73.40% of the reference
  improvement relative to using the named
  frequencies alone.
* Compared the native matcher with separate
  probe calls for every observed wiring and
  signature combination on a sampled instance.
  The original assignment was in the matches
  100% of the time. Checked the derivative of
  the log probability of an accepted assignment
  by finite differences. All anonymous fits
  used the same shown task features, without
  the teacher key. Groups have observed
  boundaries and wiring. Costs and transfer
  to synthesis remain to be measured.
* Registration `1a3ef6f7`. See `d28id-anonymous.json`,
  `d28id-matches.json`, `d28id-replay.json`,
  `d28id-fit.json`, `d28id-results.json`,
  `launch/d28idteach.py`, `launch/d28idmatch.py`,
  `launch/d28idpair.cpp`, `launch/d28idcredit.py`,
  `launch/d28idlearn.py` and `launch/d28idscore.py`.
  2026-12-29 Pacific.

## Before solving new tasks from paired demonstrations

* Apply the frozen anonymous models directly.
  Restore only the public vocabulary names
  in their metadata. Use the same 10k and
  100k public searches on excluded sources
  as in [the operation boundary study](traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order).
  Same ordinary lifted vocabulary, 10% joins,
  lazy calls and price schedule. No inventions,
  trace or extra evidence for the new requests.
  Reproduce the fixed and fully named controls.
* Compare joint frequency updates, separate
  frequency updates and taking the first valid
  assignment at random, for both amounts of
  evidence. Also check equal assignment votes
  with one example. Use all requests for solve
  and wrong rates. Independently regrade.
  Measure retention of the solve gain between
  fixed prices and fully named learning. Also
  pair differences by source for requests with
  at least four generating steps.
* Expect the one-example learner to recover
  half the gain at 100k, and the full learner
  to recover 85%. Expect joint updates to beat
  first choice under sparse evidence. Require
  a positive lower 95% bound against separate
  updates and at least half a point gained on
  average to claim a solve benefit of coupling.
  To pursue a cheaper implementation require
  one retention target and gains over fixed
  prices at both budgets. These are frozen
  deployment comparisons. Include practice
  and teaching before any cost claim. No dev
  or test. Seed 894191, `d28ie`. 2026-12-29 Pacific.
