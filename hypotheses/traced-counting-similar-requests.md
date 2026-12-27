# Can a few counts replace a fitted price model?

## Before comparing counting on two machines, 2026-12-26 Pacific

A global [frequency table](search-learning-across-machines.md#what-counting-alone-explains)
already helps. A conditional predictor can use more
information, but it needs a feature vector for each
request and a matrix fit. Try a middle ground inspired
by [interpolated Witten–Bell smoothing](https://www.cs.cornell.edu/courses/cs5740/2016sp/resources/lm_chen_goodman.pdf).
Count operations at successively finer resolutions of
a request. A group that keeps surprising the learner
with different operations should rely more on its
parent. Use the same estimator on two different machines.

* Start with primitive frequencies plus one. First split
  on input and result types, using counts of lists and
  scalars for the stack inputs, and opaque type IDs on
  typed lists. Then successively split on how many of
  the target leaves also occur in the corresponding input,
  how many input leaves recur in the target, whether
  length goes up or down, and whether targets vary.
  Use sets per example for overlap. Each question has
  at most four answers such as none, some, all or empty.
  Neither arithmetic on the leaves nor word identities
  determine groups. For a group with N observations
  of T different actions, use (counts + T × parent
  probabilities) / (N + T). Skip unseen groups.
* Compare **all levels** with global frequencies, types
  alone and the existing conditional ridge learner.
  Also report an equal mixture with global probabilities
  at the original cap. Use [the frequency study](traced-learning-from-attempts.md#the-frequency-adjustment-depends-on-the-stream)
  for the online streams, training orders and nominal
  controls. On the stack start uniform, practise forward
  at 50k with the same doubling schedule, uncorrected
  submissions, cache, lift and function discovery. For
  the count estimators keep the usual global frequencies
  for invented functions. Split only the remaining
  probability mass. Use the original learner with
  conditional pricing for every action as the stronger
  reference. On typed lists start at 1024 calls on
  each discovery stream and use the original batches.
* Predict a point over global frequencies on the stack,
  positive effects vs types alone and at least 75% of
  the ridge gain over global frequencies. Expect a
  smaller advantage on typed lists. Score the first
  answers only and regrade. Measure CPU and elapsed
  for all steps. Increase cheaper controls from the
  nominal cap by 5%, 10%, 25%, 50% and doubling as
  needed for median coverage of all levels. Round up
  to full attempts. Report whether each order is covered.
  Pair by request, keeping orders together. Report 4+
  and 95% intervals. Measure stored numerical counters
  separately from compiled snapshots.
* Call this a simplification worth trying on excluded
  groups if the primary learner beats global counting
  at covered cost with a positive lower bound, beats
  types alone, stays within half a point of ridge with
  a lower bound above −1 point and saves half the
  numerical state. Require a positive lower bound vs
  counting and positive 4+ on both typed streams for
  transfer. This tests the same rule learning separately
  in each domain. No dev or locked test. Private
  evidence `cx`, `cxt` in `checkpoints/learning-value-20261221/`.

## Before asking why the groups hurt

The running comparison shows a large loss from conditioning.
A plausible explanation is that an operation often needs
to be tried on an unfamiliar kind of request. An operation
absent from the most specific table gets discounted at
**every** level where it is missing. The tables may be
useful on repeats and cause a bigger loss on new arrivals.
Check this mechanism before another solver comparison,
2026-12-26 Pacific.

* Predict the next batch of primitive actions on the
  **same** ridge histories. Use all submitted paths on
  stack mining and both typed discovery streams, all
  orders at their original caps. Expand learned calls
  back into the original instructions on the stack and
  leave out input copies. Score conditional on a
  primitive. Preserve repeated actions. Skip the first
  batch, when all policies have the same forecast.
  Neither longer solutions nor the currently observed
  path get to influence the current forecast.
* Compare the four count models to the original ridge
  readout. Measure log loss per action and the probability
  of ranking above a uniformly drawn competitor, splitting
  ties equally. Split the loss difference into contributions
  from actions absent at the deepest available group but
  previously seen globally, and everything else. Expect
  such events to explain more than the net loss.
* Try one way of deciding when to specialize. Related to
  [context tree mixtures](https://arxiv.org/abs/1111.3182),
  keep one log likelihood ratio at each node, initially
  zero. Compare the local interpolated forecast to its
  parent. Mix the two with odds given by that ratio and
  pass the result down the tree. At a batch boundary add
  the log probability difference of observed events to
  each ratio before incorporating the observations into
  the counts. Use no validation grades or extra model
  of a request. This is a local rule on batched action
  predictions. No guarantee about search cost follows.
* Expect adaptive mixing to improve on flat counts.
  Try a live comparison only if it lowers loss by at
  least 2% over flat on all streams, is within 2% of
  ridge on the stack and ranks above flat on all three.
  Otherwise stop. These predictions are conditional on
  the earlier learner's paths. No dev or locked test.

## Finer groups lose on both machines

![Grouped counts versus flat counts and ridge at covered costs](../reports/learning-value-20261221/conditional-counts.png)

**Keep the fitted predictor.** The groups save training
state but they slow both systems and reduce solves.
Adding global frequencies back with a 50% weight
recovers most of the loss on the stack. On typed lists
the mixture still trails plain counting. These are first
answers on training streams at **equal** allowances.

| Stream | Global | Types | All groups | Half global | Ridge | 4+ groups | 4+ ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stack, 50k | 61.42% | 61.41% | 50.87% | 61.76% | 64.49% | 33.19% | 44.43% |
| Lists, original goals | 44.06% | 41.08% | 34.95% | 42.57% | 44.95% | 8.59% | 14.33% |
| Lists, changed goals | 42.70% | 40.30% | 34.52% | 40.89% | 44.13% | 7.61% | 13.95% |

* On the stack, ridge with 25% extra search covers both
  clocks in every order. The all-group loss reaches 14.53
  points [13.21, 15.88]. Both simpler count models need
  50% extra. In the typed streams all three controls
  cover median costs at 50% and 10% extra respectively,
  missing coverage in some orders. Even with no extra
  search the paired lower bound for the loss against
  global counts exceeds 7 points in each stream.
* The grouped learner saves 96.77% of peak numerical
  state vs ridge on the stack. The final snapshots
  that drive search are **34.48% larger** because they
  store probabilities for every action in every observed
  group. On lists the last deployed updates save 84.16%
  and 83.63% of training state but their predictors
  grow by 208.63% and 217.53%. Excludes interpreter
  overhead. Stack uses order means, lists medians.

Every reference trajectory and grade checked. A synthetic
fixture initially expected an invention with no net
compression. Increased its support to test a real saving.
See `launch/{buckets.py,cxmodel.py,cxunit.py,cxtest.py,ctxtr.py,cxtlive.py,cxtcheck.py}`,
`cx-results.json`, `cxt-pooled.json`, `cxt1-recheck.json`,
`cxt2-recheck.json` and `launch/plot-conditional-counts.py`.
No dev or locked test.

## New combinations explain the excess surprise

![Where the forecasting error comes from](../reports/learning-value-20261221/surprise-in-context.png)

**Favor predictors that can use a familiar action in a
new context.** On the stack, 42.01% of primitive events
are absent from the most specific matching group despite
appearing earlier elsewhere. The nested counts add
29.09% of global counting's log loss on these events
alone. The saving on other events covers only 15.86%.
The ridge learner improves on both slices. These
contributions use total global log loss as denominator
and round independently.

* Nested counts improve the chance of outranking a random
  primitive from 88.04% to 90.45% on the stack, from 74.68%
  to 85.54% on lists and from 75.93% to 85.53% on changed
  lists. Yet their log loss goes up 13.22% on the stack.
  On lists, savings on other events just cancel the extra
  surprise. Net changes are −0.55% and −0.36%, with both
  paired intervals crossing zero. On 4+ the changes are
  +16.58%, +9.88% and +5.59%. Ranking measures how many
  alternatives an action beats. It can miss a large
  increase in what one necessary step costs.
* Adaptive mixing helps vs global counts, lowering loss
  6.37%, 16.80% and 16.96% and improving rank in all
  streams. It still costs 17.48% more log loss than ridge
  on the stack. Stop before the live test.

The predictor sees **the same submissions** across methods,
including mistakes. This locates a prediction failure.
The live searches collect different data, so attributing
their entire solve gap to this error would require an
intervention. The reference updates use richer features
as well as a different estimator. Checked stream digests,
expansion and batch boundaries. See `launch/cxforecast.py`,
`cx-forecast.json` and `launch/plot-surprise-in-context.py`.
2026-12-26 Pacific.

## Can we tell the estimator apart from its observations?

Before the representation check, 2026-12-26 Pacific.
The previous comparison changed both what the learner
observed and how it estimated prices. To tell them apart,
recover **the same linear fit** as the ordinary learner
using only the contingency table of the grouped learner.
This does not revive the failed interpolation rule.
It tests whether a compact table contains enough
information for a different rule.

* Use exactly the previous primitive forecasting task,
  eligibility and order. For every supported combination
  construct a row of bits. Set one bit per observed level
  of each of the original questions, including separate
  bits for input and output type. A previously unseen
  level contributes no bit. No order or numerical meaning
  attaches to a level. Fit a coefficient per action and
  level so the effect of, say, a length change can transfer
  across different types.
* Form the same action sums and Gram matrix directly from
  table cells and counts. Check the arithmetic against
  observing the events. Use the production frequency prior,
  centering, shrinkage, regularization and score scale.
  Compare to the same fit with only the types, a single
  bit per whole combination, or a bit for every prefix.
  Contrast with the ordinary full-feature model and the
  original nested counts. Recheck original forecasts.
  Report the size of the compiled predictors separately
  from the training counts.
* Predict separate bits will recover at least half of the
  full ridge reduction in log loss, and improve on nested
  counts when a familiar action appears in an unfamiliar
  context. Try live search if they retain at least 75% of
  that reduction and cut numerical predictor size in half
  on the stack, with savings over flat on both list streams
  and no penalty on new combinations in any stream. Otherwise
  keep this as a diagnostic. No dev or locked test.
  Prefix `cxa` in the same evidence directory.

## A better estimator fixes the penalty on new combinations

**Share the effect of each observation across contexts.**
A linear fit on the individual categorical answers fixed
the excess surprise on newly combined actions and contexts.
But the same observations still left most of the useful
stack signal behind. They go much further on the two
typed list streams.

| Reduction in log loss vs global counts | Stack | Lists, original goals | Lists, changed goals |
|---|---:|---:|---:|
| Fit a coefficient for each whole combination | 5.14% | 12.04% | 12.00% |
| Fit a coefficient for every prefix | 1.69% | 10.78% | 9.43% |
| Separate bits for input and output types only | 5.05% | 15.80% | 16.42% |
| Separate bits for all the questions | 7.71% | 17.36% | 17.78% |
| Full feature model | 20.30% | 20.40% | 20.69% |
| Share of full reduction recovered by all the bits | 37.97% | 85.11% | 85.94% |

Fitting whole combinations on the stack still **adds**
3.44% of global loss on newly combined events. Prefixes add
8.06% and nested counting adds 29.09%. Separate bits save
1.08% [0.84%, 1.34%], with the remaining savings on other
events. The same slice saves 2.36% and 2.55% on lists.
For 4+ the bits recover 41.30%, 80.71% and 81.52% of the
full model's advantage. Stop before live search.

The compiled predictors with separate bits use 87.39%
less numeric storage on the stack and 76.45% less on
lists, including the level keys, excluding allocator
overhead and the training counts. Every fit from the table
matched direct updates exactly. Checked earlier forecasts
again. The first reader passed a string for the stream
index, selected the wrong input for the changed goals and failed
a digest lookup. Corrected the index type and reran all
streams. See `launch/cxaxes.py`, `cxa-read.log`,
`cxa-check.log` and `cxa-results.json`.
