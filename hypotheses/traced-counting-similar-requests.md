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
