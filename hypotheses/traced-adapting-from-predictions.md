# Can the learner keep updating after discarding every old question?

## Before borrowing the new requests to remember the old ones

Search supplies programs and a reason to change
the policy. Once we have absorbed their lessons,
how much has to be kept around for the **next**
update? The [constant-memory learner](traced-stream-statistics.md)
keeps a covariance and action statistics. Here keep
just the fitted policy and counts. Use its predictions
on the incoming batch to restore the influence of
earlier experience. This tests the idea behind
[Knowledge-Adaptation Priors](https://arxiv.org/abs/2106.08769)
with a changing action prior and new requests
standing in for discarded ones.

### What has to be reconstructed

An old request x has action counts y and total
mass n. The price learner predicts a distribution
p across actions. Its data gradient at weights W is
the outer product of x and np − y. The old policy
with weights U and probabilities q was fitted with
a squared weight penalty of strength λ. At an
optimum the old data gradients sum to −λU.
Subtract them from the gradient for the combined
dataset. The entire new gradient is

    new data gradient + λ(W − U) + ∑old n x (p − q)ᵀ.

The last term compares predictions, including the
different log frequency offsets in p and q. Features
must use the same coordinates. Old **labels** drop
out. If the old model stopped short of convergence,
the residual gradient remains as an error.

Approximate the sum by averaging over new action
occurrences and multiplying by the old mass. This
only requires predictions for each incoming request.
Combine them with its observed counts as soft targets,
so the number of rows per update stays the same as
learning from new work alone. It may fail when the
new inputs do not cover the old distribution.

### First compare the policies

* Use the verified submissions from the public
  100k practice in `d28aw`. Train primitive prices
  alone. No learned functions or extra examples.
  For every excluded fold, learn first from one
  of the other source folds and update on the
  remaining fold. Test both orders. Also run the
  update on only the first 10% of that incoming
  fold's sources in a fixed random order, seed 0.
  Retain all old label mass and use only the actual
  new mass. Each update is a separate experiment.
* Fix the first fit's centering and scaling. Recompute
  frequency offsets with the combined counts. Use
  regularization 16 throughout. Use the [new
  optimizer](traced-fitting-search-prices.md) to a
  per-action loss gap bound of 10⁻⁷ or better. Check
  reconstruction using all old x and masses against
  a direct combined fit, with no access to old action
  labels in the reconstruction. Also check gradients
  away from the optimum. Check all rounded price
  calculations against the ordinary policy.
* Compare the approximation on new questions against
  using just the penalty around U, just prediction
  matching with the usual penalty around zero,
  a mass-weighted average of independently trained
  weights, the first model, training only on new
  labels and the existing fixed-memory ridge learner.
  For the independence controls use each batch's own
  frequencies when fitting. Give the weight average
  the pooled frequencies. Also try fitting just the
  new labels with the pooled frequencies. Old and
  new labels are available together only for the
  reference, controls that store statistics, and
  measurement. Account for the state that survives
  between updates.
* Score on displayed questions excluded from both
  phases, without using their grades or solutions.
  Average the KL divergence from the pooled policy
  over questions and orders. Also give integer price
  disagreement. Expect matching on new inputs to
  cut divergence at least 25% relative to the best
  of the one-term and weighted-average controls for
  full updates, with fewer mismatches. Expect a
  smaller gain for small updates. Advance to solving
  for either update size with that advantage and
  improvement on most ordered splits, if exact
  reconstruction matches at least 99.99% of prices.
  Check where approximation changes the most likely
  actions even if the criterion fails. Further claims
  need timed updates, fresh search and comparison to
  full replay and fixed memory at covered cost. No
  tune, dev or locked test. Prefix `d28ay` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## The incoming batch can stand in for earlier questions

![Distance from the retrained policy](../reports/learning-value-20261221/remember-by-predicting.png)

When old inputs were available, replacing old action
labels with the teacher's predictions and centering
the penalty at the old weights recovered **100.00%**
of integer prices in both tests. With **only incoming
inputs**, the same idea cut KL divergence from full
retraining by 79.53% for a full update and 52.72%
for a small one. Both improved over the best named
control, averaging the weights, on every ordered split.

| Update | Mass moved, full | Prices changed, full | Mass moved, small | Prices changed, small |
|---|---:|---:|---:|---:|
| Old only | 24.71% | 87.07% | 7.42% | 25.61% |
| New only | 24.57% | 86.47% | 54.40% | 94.40% |
| New with pooled frequencies | 23.36% | 58.55% | 45.22% | 85.63% |
| Penalty around old weights | 15.55% | 59.57% | 22.13% | 53.84% |
| Match predictions | 15.41% | 67.78% | 30.06% | 82.93% |
| Average weights | 14.35% | 61.72% | 7.37% | 31.69% |
| Match and anchor | 7.00% | 23.21% | 5.22% | 13.60% |
| Fixed-memory ridge | 33.70% | 87.02% | 33.30% | 86.40% |

Mass moved is total variation between predicted
action distributions, averaged on excluded requests.
Small updates used 10% of incoming sources. They
accounted for 7.92% of the combined action mass
on average. The most likely operation changed on
11.89% of requests with a full update. Breaking
these down after the fact, that fell to 1.53% where
the reference leader was ahead by at least 10 points
and reached 20.82% on closer calls.

The previous weights, standardization and action
counts need 69.88% less space than the same model
plus compact replay, 48.76% less than the ridge
statistics alone. This counts numerical state with
double-precision features, 16-bit action indices
and 32-bit row offsets. It excludes working memory
and any program library. The discarded examples
are available to the reference fits and audits.

The off-solution gradient identity held to below
2 × 10⁻¹³ absolute error. Every fit had a loss gap
bound below 4 × 10⁻¹⁶ per action. All price checks
passed. Both update sizes qualify for the search
test. No claim about solves yet. See `d28ay-results.json`,
`d28ay.log`, `launch/d28aygrid.py`, `launch/d28aycore.py`
and `launch/d28ayopt.py`. 2026-12-29 Pacific.

## Before searching with the updated policies

A policy can be close in KL but still miss a useful
command where it matters. Can we discard the history,
make a cheaper update and keep the solves?

* Same full and small incoming batches, old model,
  coordinates, precision and split as above. Implement
  the update with access only to the numerical state
  in the study and the new training batch. Compare
  to full replay, averaging weights, keeping the
  initial policy unchanged and updating the
  fixed-memory ridge statistics. Use a batch matrix
  product for ridge. Check the predicted distributions
  and integer prices against the previous study.
* Time updating the numerical state and producing a
  model from the already encoded incoming examples,
  with warm-up, rotated order and three repetitions.
  Use identical arrays and a single CPU thread. For
  replay include fitting all old and new labels, with
  the same priors, optimizer, initialization and
  stopping tolerance as above. Also try replay from
  the old weights to control for warm starting. Check
  all weights repeat. Report numerical memory and
  update time separately from search. This is a
  comparison between learners that already practised.
* Deploy each frozen policy at 100k, using the same
  solver options as the [public fit](traced-fitting-search-prices.md#the-public-fit-preserves-submissions-and-cuts-elapsed-time).
  One fresh process per timed cell. Run a separate
  deployment for warm replay only if prices differ.
  Audit every submission independently. Count changes
  in attempts and programs as well as solves and
  errors. Pair by source across both practice orders.
* Predict the approximation will save at least
  20% on both update clocks against full and warm
  replay while losing at most 0.50 points overall
  and 1.00 at 4+ against replay. For a repeat
  require those thresholds, no more than 0.50 extra
  points wrong, at most 3% more CPU and elapsed for
  updating plus deployment, and no larger solve loss
  against the simpler controls. Also advance for a
  gain above 0.50 points overall with no 4+ loss
  against all controls within the same cost limit.
  For any complete budget claim repeat across orders,
  include feature extraction and storage, compare to
  simpler learners with appropriate extra search,
  and separate practice cost from incremental service.
  Keep dev, tune and test closed. Prefix `d28az`.
  2026-12-29 Pacific.

## Before asking how the approximation ages

Recovering the old gradient assumes the last fit was
right about the past. With a sequence of updates the
model starts teaching its own approximations. And
when related questions arrive together, predicting
on the incoming batch can overlook directions that
matter only for earlier questions. How quickly does
that happen? This is a test of the memory mechanism
independent of how the solver collects its examples.

* Same primitive labels from the `d28aw` verified
  archive and the same exclusion by source. In each
  training complement shuffle the source groups
  with seeds 0, 1 and 2. Learn from an initial
  20%, then take eight incoming batches of equal
  numbers of groups up to rounding. Assign groups
  before looking at successes. Keep the initial
  standardization fixed. Compare two schedules,
  one in the shuffled order and one that sorts
  the remaining groups by similarity of requests.
  For the latter, order by the leading principal
  direction of the standardized **shown** features
  of the remaining requests, averaged by group.
  Orient the largest loading positively. This is
  a controlled distribution shift, with no future
  examples available to either learner.
* At every boundary, evaluate on requests outside
  that complement. Compare updating on new questions
  using the current model with the following control.
  Refresh the teacher by full replay immediately
  before each update, then make the very same
  approximation on just the incoming batch. This
  separates inherited error from replacing old
  questions **once**. Both use the old penalty
  center and pooled counts. Keep full replay,
  a running action-mass average of independent fits,
  the unchanged initial policy with pooled counts,
  and fixed-memory ridge as controls.
* Keep the previous tolerance and price audit. Record
  divergence and total variation from the optimal
  joint policy, integer price disagreement and
  changes to the leading action. Compare after the
  same fractions of the stream. Test the common final fit for order
  independence. Use no grade on evaluation requests.
  Report which history is retained. Measure speed
  separately.
* Expect the last divergence with an approximate
  teacher to more than double that with a refreshed
  teacher. Expect at least 25% higher final divergence
  under the shifted order than under random arrivals.
  For either effect require the pooled threshold and
  the same direction on most paired histories. If
  either passes, test a small buffer of representative
  questions against equally small ordinary replay
  with labels. If both miss, retain the simpler
  memory and check its timing only if the solve
  comparison warrants it. No tune, dev or test.
  Prefix `d28ba`. 2026-12-29 Pacific.
