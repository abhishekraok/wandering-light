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

## Predicting the totals qualifies on short stack search alone

![Separating the roles of signatures and operation identities](../reports/learning-value-20261221/how-much-types-explain.png)

**Check replacing the group totals on excluded
stack sources.** Predict the probability of an
interface, but divide its probability among
operations according to the ordinary model.
This gained 1.03 points [−0.70, 2.86] with
10k attempts and 0.00 [−1.39, 1.36] at 175k
on training tune. The point screen passes
narrowly. The primary method, fitting both
parts separately, lost at both limits.

| Rule | 10k | 4+ | 175k | 4+ | Change in prediction loss |
|---|---:|---:|---:|---:|---:|
| Ordinary flat | 73.20% | 61.06% | 77.32% | 69.03% | — |
| Separate fits | 72.51% | 61.06% | 75.95% | 67.26% | +0.35% |
| Replace group totals | 74.23% | 62.83% | 77.32% | 68.14% | +0.30% |
| Replace inside groups | 73.54% | 61.95% | 77.32% | 69.03% | +0.05% |
| Uniform inside groups | 67.35% | 52.21% | 72.85% | 62.83% | +34.78% |
| Prior inside groups | 71.13% | 56.64% | 74.23% | 63.72% | +13.83% |
| Separate by inputs | 72.85% | 61.95% | 77.66% | 69.91% | +0.66% |
| Shuffled groups | 71.48% | 57.52% | 76.63% | 69.03% | +3.30% |

* Replacing totals changed VM executions by
  −2.06% and +3.54% in budget order. Wrong
  answers changed from 17.18% to 16.49% and
  from 17.87% to 18.21%. The screening average
  gives equal weight to the two budgets.
* Prediction loss uses priced calls in verified
  practice on excluded training sources, recoded
  in the vocabulary learned without each
  source. Loss changed by +0.30% [−0.32%, 0.91%]
  with new totals. Intervals pair generating
  programs. Verified all fits, recalculated
  normalized probabilities and prices, regraded
  solutions and reproduced ordinary decisions.

## Type totals alone help Python but can lose to anonymous identities

With 256 applications for Python search, type
totals distributed uniformly within each class
gained 1.68 points [0.90, 2.49] over equal prices
on noisy lessons and 4.20 [3.19, 5.27] on clean
lessons. Retaining anonymous identities during
learning did better by 1.45 points [0.91, 2.03]
on noisy data. The accuracy threshold against
that learner failed.

| Learner | Noisy | Noisy 4+ | Clean | Clean 4+ |
|---|---:|---:|---:|---:|
| Equal prices | 33.56% | 1.58% | 33.56% | 1.58% |
| Type frequencies | 36.10% | 3.79% | 36.17% | 3.99% |
| Predict type totals | 35.25% | 4.54% | 37.77% | 7.06% |
| Anonymous flat | 36.70% | 5.70% | 37.71% | 6.89% |
| Named flat | 38.03% | 8.83% | 39.73% | 9.80% |
| Named separate fits | 36.99% | 7.20% | 40.21% | 10.63% |
| Replace group totals | 36.58% | 7.42% | 40.11% | 10.47% |
| Replace inside groups | 38.71% | 9.11% | 39.63% | 9.72% |
| Shuffled groups | 37.20% | 8.14% | 40.05% | 10.47% |

* With named calls, separate fits changed solves
  by −1.05 [−1.68, −0.42] on noisy lessons
  and +0.48 [−0.16, 1.11] on clean ones.
  Neither beat shuffled groups reliably.
  Fitting within each interface while keeping
  the original totals gained 0.67 points
  [0.25, 1.11] on noisy data and slipped on
  clean data. Keep the flat classifier.
* Obtained the anonymous prices without
  the identity key. Recovered the same type
  totals with named fitting. Reproduced the
  previous fixed and anonymous answers and
  charges, and verified every returned program
  with the independent executor. Intervals pair
  whole streams. Work is shared between
  identical searches and billed in full.

Both studies registered in `8a03b728`,
2026-12-30 Pacific. No timing, dev or locked
test. Under `checkpoints/learning-value-20261221/`
see `d28vb-learn.json`, `d28vb-frozen.json`,
`d28vb-results.json`, `d28vc-anon.json`,
`d28vc-prices.json`, `d28vc-frozen.json`
and `d28vc-results.json`. Under `launch/` see
`d28vbcore.py`, `d28vbgrid.py`, `d28vbentry.py`,
`d28vbcell.sh`, `d28vbscore.py`, `d28vclearn.py`,
`d28vcnamed.py`, `d28vcgrid.py` and `d28vcscore.py`.

## Before transferring just the group totals

* Use the same stack policies trained for
  the forecasts. Use the ordinary solver at
  10k and 175k on each excluded training
  partition with the original features,
  library, stopping rule, compiler and
  probes. Change only group totals. Apply
  the same replacement to shuffled group
  labels for a matched control. Include
  the ordinary policy and verify parity
  against the earlier excluded runs.
* Expect a gain mainly at 10k. To continue
  to whole-job time require at least 0.5
  points at either limit with a positive
  source-paired 95% lower bound over both
  controls, no loss on 4+, wrong up at
  most 0.5 points and at most 2% more
  executions there. Require no loss of
  more than 0.5 points at the other limit.
  Measure the share of calls saved on
  requests both solvers solved. No dev
  or locked test. Prefix `d28vd`,
  2026-12-30 Pacific.

## Separate type forecasts lose on excluded stack sources

![Comparisons with the ordinary policy and shuffled groups](../reports/learning-value-20261221/separate-type-forecasts.png)

**Keep the ordinary policy.** Preserving
the ranking within each interface and
replacing only its probability lost 0.49
points at 10k [−1.17, 0.19] and 0.83 at
175k [−1.51, −0.15]. The earlier short
search gain on tune did not transfer.
The interval for each change includes
variation across generating programs.

| Attempts | Prices | Solved | 4+ | Wrong | Change in executions |
|---|---|---:|---:|---:|---:|
| 10k | Ordinary | 73.16% | 56.32% | 16.42% | — |
| 10k | Group totals | 72.67% | 55.62% | 16.51% | −0.51% |
| 10k | Shuffled | 72.97% | 55.34% | 16.03% | +1.18% |
| 175k | Ordinary | 77.20% | 64.61% | 18.27% | — |
| 175k | Group totals | 76.38% | 63.06% | 19.19% | +2.43% |
| 175k | Shuffled | 76.96% | 63.20% | 18.31% | +1.68% |

* Even restricting to requests solved by
  both, replacing type totals changed
  executions by −1.44% and +4.63%. The
  evidence for a difference from shuffling
  is weak at either budget. At 175k the
  estimated advantage of *shuffling* was
  0.58 points [−0.20, 1.38].
* Rebuilt group fits and prices, checked
  the unchanged library and stop rule,
  matched earlier ordinary answers exactly
  and audited all submissions. No timing
  follow-up, dev or locked test.

Registered in `378ac44e`, 2026-12-30 Pacific.
Under `checkpoints/learning-value-20261221/`
see `d28vd-frozen.json`, `d28vd-results.json`,
`launch/d28vdgrid.py`, `launch/d28vdcell.sh`
and `launch/d28vdscore.py`.
