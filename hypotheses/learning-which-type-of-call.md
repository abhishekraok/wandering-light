# Can a learner choose an interface before choosing an operation?

## Before separating types and identities in the stack policy

The [Python search with hidden names](learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names)
made useful predictions without knowing exactly
which functions to call. Even with the names,
it may be easier to predict how often to call
an entire class of operations than to recover
this total by guessing each one. Borrow the
factorization from [class-based language models](https://aclanthology.org/J92-4003/).
Unlike [sharing between similar operations](traced-sharing-across-actions.md),
estimate the total directly and preserve the
competition for probability inside the group.

* Freeze the current named 100k practice and
  its verified library. Use the same features,
  scaling, PCG solver, regularization 16 and
  add-one priors. Group operations by argument
  types and the predicted result type from
  synthetic probes, including an unknown type.
  The prediction is allowed to be wrong.
  Every action remains available at its own
  computed price. Group priors are sums of
  the original priors.
* Fit the group probability to pooled counts
  and a separate conditional classifier in each
  group. Use the sum of their log probabilities
  before the usual rounding. Compare to the
  ordinary flat classifier, keeping its
  within-group predictions and replacing only
  its group totals, replacing only the
  conditional classifier, and using a uniform
  distribution or the prior within each group.
  Include grouping by argument types alone and
  shuffled group membership preserving group
  sizes with seed 943121. No changes to the
  stop rule, action menu or search limits.
* Check probability conservation and compare
  log loss on ordinary verified practice paths
  from excluded training sources, recoded with
  each fold's own library. For the solve screen
  fit outside training tune, deploy on tune at
  10k and 175k with the public combined solver,
  compiled loops and the new prices. Independently
  grade every submission. Pair by generating
  program. Credit a new classifier for solving
  only. Prediction is a diagnostic.
* Expect at least 0.5 points more solves on
  average over the limits with the separate
  classifiers, no loss at 175k or on average
  at 4+, at most 0.5 more points wrong and
  at most 2% more executions on average.
  Require a lead over shuffled classes to
  credit types. Test on live excluded sources
  if this or replacing group totals alone
  qualifies. No timing, dev or locked test.
  Prefix `d28vb`, 2026-12-30 Pacific.

## Before transferring the policy to Python

* Use the earlier [typed discovery workload](learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names)
  with unseen roots. Give the learner only
  the signatures and anonymous choices in
  the first workload for the anonymous arms.
  Compare transferring group probability
  uniformly to an entire interface vs the
  previous transfer from the flat anonymous
  model. Pool counts by exact input and
  output type. Also fit from the same programs
  with actual names supplied and compare
  flat and separate classifiers, the two
  partial replacements, the group prior
  with uniform within-group probability,
  and shuffled groups. Check noisy lessons
  and clean ones. The supplied names are
  for training here. They are separate from
  identifying implementations with tests.
* Hold the proof search, conflict pruning,
  type bound and 256-application limit fixed.
  Freeze submissions and independently replay.
  Pair by stream after averaging draws.
  Expect at least a point over equal prices
  and a positive 95% lower bound on both
  lesson sets from the group-only policy,
  with neither overall loss to the anonymous
  rule greater than 0.5 points. To favor
  grouping for known names require at least
  0.5 points over flat with a positive lower
  bound and no loss at 4+ on both sets.
  No dev, locked test or timing. Prefix
  `d28vc`, 2026-12-30 Pacific.
