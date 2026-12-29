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

## Small updates matched solves with less fitting

![Fitting and search](../reports/learning-value-20261221/continual-price-update.png)

On **small** updates the approximation and replay
each solved **72.82%** overall and **56.32%** at
4+. Fitting used 62.65% less CPU and 62.68% less
elapsed than starting replay from the old weights.
Search used 0.85% more attempts. Adding the fit and
deployment, CPU rose 0.47% and elapsed fell 4.37%.
That clears the screen for measuring the service.
The gain over doing nothing was just 0.15 points
with a 95% paired interval of [−0.17, +0.47].

| After updating | Full | 4+ | Wrong | Small | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Keep old policy | 72.67% | 56.25% | 19.43% | 72.67% | 56.25% | 19.43% |
| Average weights | 73.70% | 57.44% | 19.00% | 72.77% | 56.32% | 19.39% |
| Ridge statistics | 74.38% | 58.29% | 18.75% | 73.19% | 56.32% | 19.26% |
| Replay | 74.01% | 58.08% | 18.87% | 72.82% | 56.32% | 19.26% |
| Predict on new requests | 73.84% | 57.72% | 18.90% | 72.82% | 56.32% | 19.24% |

For the **full** incoming batch a real benefit over
keeping the initial policy survives pairing by source,
+1.17 points [+0.57, +1.78]. But ridge beat the
approximation by 0.54 points [−0.20, +1.27], enough
to miss the 0.50 point margin. The sampling uncertainty
leaves their order open. Fitting saved 47.19% CPU
and 47.08% elapsed over warm replay. With deployment
the savings were 1.22% and 9.23%. Ridge used just
0.72% of the approximation's fit CPU. Its extra
search made it costlier in CPU overall.

Identical prices allowed the warm and cold replay
fits to share deployments. The approximation made
the same submission or abstention as replay 95.54%
of the time with a full update, 95.69% with a small
one. On small updates the solve difference against
replay has interval [−0.27, +0.27] overall and
[−0.62, +0.63] at 4+. Both practice orders stay
together in each source resample. Grades checked
independently. Single search timings at 100k,
median of rotated update timings. This screen starts
from encoded requests and excludes practice and
saving the next state. See `d28az-results.json`,
`d28az-fits.json`, `d28az.log`, `launch/d28azfit.py`,
`launch/d28azopt.py` and `launch/d28azgrid.py`.
2026-12-29 Pacific.

## An approximate teacher passes its mistakes forward

![Drift across updates](../reports/learning-value-20261221/continual-error.png)

By the last update, divergence from replay was
**657.75% higher** with a continually updated
teacher than with a refreshed one. It was higher
on every paired history. Ordering similar requests
together added **91.27%** to final divergence
over shuffled sources, also consistent across
pairs. Both predictions held.

| Final policy | Total variation, shuffled | Grouped | Price disagreement, shuffled | Grouped |
|---|---:|---:|---:|---:|
| Refresh before updating | 5.48% | 6.77% | 15.65% | 23.49% |
| Keep updating | 16.29% | 22.76% | 48.26% | 68.34% |
| Average weights | 33.46% | 37.22% | 88.44% | 92.28% |
| Initial weights with new prior | 36.75% | 36.75% | 72.57% | 72.57% |
| Ridge | 33.79% | 33.79% | 87.04% | 87.04% |

On shuffled sources the refresher got **closer**
to replay over time, even as the continual learner
diverged. Both started at 8.77% total variation.
Retaining just the latest policy, scaling and
counts changes the leading action relative to
replay on 28.59% of requests after shuffled
arrivals and 35.10% after grouped ones. The
control stores **all** earlier examples and refits
the teacher before each update. It isolates the
error inherited from earlier updates.

Every replay pair agreed on 100% of final rounded
prices. The iterative fits' loss gap bounds stayed
below 2 × 10⁻¹⁶ per action. The grouped schedule
uses the leading direction of group means scaled
with a standard deviation floor of 0.25. Only
the scheduler sees future requests. This measures
imitation of replay. Ridge's solve result above
illustrates why divergence alone cannot rank
solvers. See `d28ba-results.json`, `d28ba.log`,
`launch/d28bacore.py` and `launch/d28bagrid.py`.
2026-12-29 Pacific.

## Before adding a small memory of questions

Try a reservoir of **requests**. The model already
contains information about the labels. Can we
reduce accumulated error by giving it questions
that represent the history it has to remember?

* Repeat the two streams, seeds, exclusions, priors,
  coordinates and audits in the error test above.
  Each solved request draws an independent uniform
  priority on arrival. Keep the smallest priorities
  up to a fixed capacity. Give the hard and soft
  learners the **same** reservoir. Set the capacity
  to fit its features, priorities and masses in
  25% of the initial policy's numerical size. Count
  any label storage separately. Use the same
  priorities per request across the two schedules.
  Repeat with 75% as a scale check. Both sizes
  are independent of stream length.
* Estimate the old prediction term on the reservoir,
  rescaling masses to match all past actions.
  Also split that term equally between the reservoir
  and incoming requests. The old weight center stays.
  Compare to the original approximation without
  storage, and to ordinary replay on the same
  reservoir using **all** of its action labels and
  a zero penalty center. Give it the pooled prior
  and scale its old mass in the same way. Include
  unscaled ordinary replay as a control for
  overweighting a small sample.
* Test the split estimate at 25% first. Expect at
  least 25% lower final divergence than remembering
  no questions on grouped arrivals, no degradation
  on shuffled arrivals and a lead over both
  ordinary replay controls on both. Require lower
  price error in the same comparisons and a
  majority of paired histories with lower divergence.
  Check whether relying on old questions alone
  misses important directions at small capacity.
  If the primary test passes, check solves and
  update cost on excluded sources. Otherwise look
  for a mechanism that improves the underlying
  decisions. No grading or dev in this study.
  Prefix `d28bb`. 2026-12-29 Pacific.

## Before charging the full cost of a small update

Check how much of the fitting advantage survives
when we actually receive requests and need to keep
learning. Repeat the **small** search comparison.
Start each learner with its saved state from the
initial training batch. Use the same old model and
cheap alternatives as before. Keep warm replay as
the full-data competitor. Run a fresh 100k practice
on just the chosen incoming groups using selective
verification. Check its lessons against the archive.
Hold that cost separate. Assume for the primary
comparison that practice is work we already had to
do. Also report how far an unchanged policy could
search for the price of practising on purpose.

* Charge reading the new requests and labels,
  extracting features, reading old state, updating,
  saving both the new state and the model to serve,
  then deploying it. Fresh processes. Replay stores
  double-precision features, 16-bit action indices
  and 32-bit row offsets. Measure the saved state
  itself. Preserve the optimizer tolerance and
  check prices and submissions against the earlier
  study. The no-update arm can directly use its
  saved model.
* At 100k repeat the update and deployment over
  three rotations. Pool the orders and folds as
  before and take the median job on each clock.
  Check every submission independently. Compute
  paired intervals over generating groups. Predict
  at least 20% savings on both update clocks over
  warm replay, and within 3% on **both** clocks
  for the whole service. Expect less than 0.50
  points accuracy difference at the same cap.
* Use prediction matching at 100k as the reference
  bill. For each alternative pick the largest
  covered cap before reading solves. At 100k, try
  110k next if covered, then 125k, 150k, 200k
  and double to first miss. If over budget at 100k,
  try 90k, 75k, 50k, then halve until covered.
  Repeat the cap timings as above. Also compare
  to the unchanged model including the incoming
  search in the learner's bill. Inspect matched
  limits to guard against credit for coarse steps.
* Pursue for memory savings only with both cost
  predictions met, 50% less saved state than replay
  and at most 0.50 points lost overall or added
  wrong and 1.00 lost at 4+ to each covered
  alternative. For a solve claim require a lead
  over every covered control with a positive
  paired lower bound, no 4+ loss and no excess
  wrong above 0.50 points. Otherwise keep as
  evidence about what to retain between updates.
  No dev, tune or test. Prefix `d28bc`.
  2026-12-29 Pacific.

## A few old questions reduce drift

![Remembering requests](../reports/learning-value-20261221/remember-earlier-questions.png)

With **24.88%** additional numerical memory,
estimate half the influence of past work from
old questions and half from incoming ones.
Relative to relying entirely on incoming requests
this cut final divergence by **37.96%** on shuffled
arrivals and **52.38%** when similar requests
arrived together. Price disagreement fell by
8.00 and 12.30 points. Divergence was lower on
every paired history. This passes the comparison.

| Using the small reservoir | Total variation, shuffled | Grouped | Price disagreement, shuffled | Grouped |
|---|---:|---:|---:|---:|
| Ordinary replay | 39.78% | 42.69% | 79.79% | 80.86% |
| Replay scaled to old mass | 49.19% | 52.00% | 79.04% | 80.95% |
| Match on old requests | 16.66% | 15.89% | 51.76% | 50.73% |
| Match on incoming requests | 16.29% | 22.76% | 48.26% | 68.34% |
| Match on both | 12.80% | 15.69% | 40.26% | 56.04% |

**Where this breaks.** On grouped arrivals, using
old requests alone produced better rounded prices
than mixing, despite slightly worse probability
estimates. With 74.65% extra memory, using old
requests alone won clearly on both orders. It
reached 9.88% and 9.02% total variation and
31.02% and 29.94% price disagreement.

The label storage saving by itself is tiny. Full
replay adds 464.02% of model size by the end of
the stream. The action IDs and offsets for the
small reservoir would add just 0.14%. The large
difference from ordinary replay here comes with a
different use of the trained policy. Ordinary replay
can keep all its sampled labels but discards what
the previous weights learned from **other** labels.
Try giving it an explicit weight anchor too.

Both schedule orders ended with the same retained
requests per seed. The largest optimization gap
bound was below 1.1 × 10⁻¹⁰ per action. The state
sizes exclude transient arrays and the reference
fits used to measure error. No solves measured.
See `d28bb-results.json`, `d28bb.log`,
`launch/d28bbcore.py` and `launch/d28bbgrid.py`.
2026-12-29 Pacific.

## Before solving after many updates

Does reducing drift buy solves after a stream
of small updates? Compare the small split memory
to making the same updates without storing any
questions. Expect a larger gain when similar
requests arrive together.

* Use the streams above. Keep the initial fit fixed
  across the joint softmax methods. After each batch
  update the policy. Use only its allowed state and
  the new examples for that update. For the small
  memory compare both ordinary unscaled replay and
  a stronger control with the penalty centered on
  the old weights and the same old labels, without
  soft targets. Also check matching on old requests
  alone with the larger memory. Keep ridge statistics
  and warm full replay as references. Use the same
  penalty, priors, optimizer and gap tolerance as
  above. Check the previous policies where available.
* Time the numerical updates on prepared features
  on a single thread. Include reservoir maintenance.
  Report separately from deployment, with no
  budget claim from this screen. After the last
  batch search at 100k. Give identical rounded
  policies a shared deployment. Audit every
  submission and pair by source, keeping all
  training orders and seeds together. Only excluded
  training sources. No tune, dev or locked test.
* Predict the small split will beat matching on
  incoming requests by at least 0.50 points overall
  under grouped arrivals with a positive lower
  bound, at most 0.50 more wrong and no 4+ loss.
  Require no overall loss on shuffled arrivals
  exceeding 0.25. Check both schedules against
  the hard-label and replay controls. For a
  practical follow-up also require at least 25%
  less CPU for updates than warm full replay
  and no more than 0.50 points overall and 1.00
  at 4+ lost against it and ridge. Treat the
  larger memory as exploratory. Separate the
  cost of frequent refits from that of serving
  the final policy. Prefix `d28bd`.
  2026-12-29 Pacific.

## Before changing the language of the lessons

Suppose the policy already learned from programs
written with the original operations. The learner
invents a new function. Old programs become shorter,
so **the same experience now calls for a different
policy**. Can we absorb just the edits? This takes the
[gradient reconstruction idea](https://arxiv.org/abs/2106.08769)
above to a change in both action set and length.

Append zero columns to the old weights U, old action
counts y and old probabilities q. In particular,
put no prior probability on a newly invented action
in q. Let d be the change in action counts when
an old path is rewritten. With n the original mass,
define the target

    t = n q + d.

Fit with the new frequency offsets and penalty
center U. **Keep negative entries.** If a function
replaces an unexpected operation, its debit to
that operation can exceed the probability the
teacher assigned it. A row contributes

    sum(t) logsumexp(z) − tᵀ z

at the new logits z. The curvature only depends
on the new length, sum(t), which is nonnegative.
The penalized fit remains strongly convex. At
every candidate weight the difference from the
ordinary refit gradient is the old gradient
residual, up to sign. Only the change to a row's
action counts is needed. We still have to know
which programs changed.

* Use the same verified 100k training archive
  (`d28aw`) in each complement. Use ordinary
  [compression](../experiments/traced_fragments/library.py)
  at library size 96 and check 24 for smaller
  changes. Keep the old coordinates, penalty 16
  and gap tolerance from the previous study.
  Check the gradient off the optimum and the
  prices against a joint hard-label fit. Report
  the frequency of edits and signed targets.
* For a limited memory, supply the features,
  original mass and sparse edits of **affected**
  rows. For the rest give a random reservoir of
  features and masses up to 25% of the old
  numerical model, seeds 0, 1 and 2. Rescale the
  unchanged mass to its known total. Compare to
  full reconstruction and mixing in the edited
  features as proxies for all unchanged requests
  with no reservoir. Charge all retained
  information, including the edits. Use no old
  action sequences in the update. Discovery
  itself uses the archived paths.
* Give the controls the new pooled frequencies.
  Try clipping negative targets to zero and
  renormalizing each row, and actually revealing
  the complete hard labels of the changed rows
  and reservoir to an ordinary replay learner.
  Also keep the old weights with new columns
  either zero or initialized to the mean of
  constituent weights. See [the earlier inheritance
  test](traced-pricing-compositions.md#adding-calls-to-frozen-prices-does-less-than-refitting).
* Expect at least 99.99% agreement on rounded
  prices for full reconstruction and at least
  20% lower divergence with signs retained than
  with clipping at size 96. For a search follow-up,
  require at least 20% lower divergence than the
  best ordinary replay or frozen control as well,
  lower price disagreement and a majority of
  paired wins. Require fewer retained numerical
  bytes than the old policy with full compact
  replay. Check whether low-precision storage
  changes the decision. Record probability
  distances on excluded requests only. This
  compares information needed by the update.
  A speed claim needs timed discovery and search.
  No grades on excluded requests, tune, dev or
  test. Prefix `d28be`. 2026-12-29 Pacific.

## Signed changes reproduce refitting when all requests remain

![What changes when a new function replaces primitive actions](../reports/learning-value-20261221/signed-edits.png)

**The gradient identity held. The limited-memory
update missed the criterion.** Given the previous
policy, the old inputs with masses and the edits,
the new policy reproduced **100%** of rounded prices
at both library sizes. The largest discrepancy in
the gradient identity was below 1.1 × 10⁻¹³. The
optimization gap bounds stayed below 1.1 × 10⁻¹²
per action. Generating the edits still uses the
old programs. This is a statement about the
information needed **after** rewriting them.

| Input to the update | Total variation, 24 functions | 96 functions |
|---|---:|---:|
| Original weights, new columns zero | 16.36% | 27.43% |
| Inherit from constituents | 14.20% | 23.83% |
| Sampled hard replay | 40.62% | 35.65% |
| Sampled hard replay rescaled | 44.58% | 37.46% |
| Clip and renormalize | 11.63% | 18.67% |
| Keep signed changes | 15.36% | 15.28% |
| Use the edited inputs alone as proxies | 9.80% | 12.42% |
| Full replay with half-precision features | 0.009% | 0.009% |

With 96 new functions the fraction of rewritten
solutions ranged from 41.48% to 42.89% by fold.
At least 98.99% of rewritten rows had a negative
entry. Keeping signs lowered divergence by 12.28%
versus clipping, below the 20% target. It lowered
divergence by 48.37% versus inheritance. At 24
functions clipping won and even inheritance was
better than keeping the signs. Estimating the
missing mass with the edited inputs themselves
worked better at both sizes. This suggests sampling
too few other inputs can do more harm than using
a biased sample with support where the update
is largest.

**Check simple storage choices first.** At 96
functions sampling saved 42.85% of numerical
memory if all features are doubles and 27.73% if
all are stored as half precision. But full replay
with half precision took 32.39% less than the
sampled update with doubles and disagreed on
only 0.026% of prices. Both include a
double-precision serving model. Edits use 16-bit
indices and signed changes, 32-bit offsets and
16-bit original masses. Half precision here means
storage only, with the original feature scaling
and double-precision arithmetic during the refit.
The sampled update retains the same requests
at both precisions. No timing or solve claim.
See `d28be-results.json`, `d28be.log`,
`launch/d28becore.py` and `launch/d28begrid.py`.
2026-12-29 Pacific.

## A small update saves storage but has no clear solve advantage

![Timing an update and using the resulting learner](../reports/learning-value-20261221/small-update-service.png)

**At 100k, learning from the new requests alone
with a weight anchor and prediction matching tied
warm replay at 72.82%.** The checkpoint was
70.57% smaller. Including read, encode and save,
the update used 36.63% less CPU and 35.87% less
elapsed. With deployment the savings fell to
0.52% and 4.89%. Both learners solved 56.32%
at 4+. The new update produced 19.24% wrong,
warm replay 19.26%.

| Within both clocks | Limit | Solve | 4+ | Wrong | Prediction matching's lead in points [95%] |
|---|---:|---:|---:|---:|---:|
| Predict on incoming requests | 100k | 72.82% | 56.32% | 19.24% | — |
| Warm replay | 75k | 72.36% | 55.62% | 19.07% | +0.46 [0.17, 0.78] |
| Average weights | 100k | 72.77% | 56.32% | 19.39% | +0.05 [−0.30, 0.39] |
| Ridge | 75k | 72.89% | 55.90% | 18.75% | −0.07 [−0.72, 0.56] |
| Do nothing | 100k | 72.67% | 56.25% | 19.43% | +0.15 [−0.17, 0.47] |
| Skip dedicated practice too | 110k | 72.80% | 56.39% | 19.41% | +0.02 [−0.29, 0.34] |

The learner passes the **storage** screen. Do not
credit it with extra solves over replay. At 90k
replay exceeded the elapsed limit by just 0.92%.
At the same 100k limit ridge solved 73.19% with
higher deployment costs. The extra mistakes
against affordable ridge are near the allowance,
+0.49 points [−0.15, +1.13]. Even simple averaging
has the same checkpoint size, gets very close on
solves and fits faster.

These are incremental costs after initial training.
Practice results are available in the first
comparison. Collecting them separately added
7.33% CPU and 14.70% elapsed to the update and
deployment bill. The last comparison allows the
unchanged learner to spend that too. Costs are
medians across rotated orders on each clock.
Programs repeated exactly, including the earlier
100k decisions. All deployment grades replayed.
The paired intervals condition on the frozen
limits. The storage comparison uses uncompressed
double-precision features. [Fewer bytes per
feature](#signed-changes-reproduce-refitting-when-all-requests-remain)
could make ordinary replay more competitive.
See `d28bc-frozen.json`, `d28bc-results.json`,
`d28bc.log`, `launch/d28bcupdate.py`,
`launch/d28bcservice.py` and `launch/d28bcgrid.py`.
2026-12-29 Pacific.

## A small memory improves on replaying the same requests

**Matching the old predictions beat keeping the old
answers on the same requests.** But keeping those
requests added little over matching the old policy
on the incoming questions alone. The original ridge
learner is a strong alternative. These are new
searches at 100k on excluded training sources after
the final update.

| Update | Shuffled | Grouped | Grouped 4+ | Grouped wrong |
|---|---:|---:|---:|---:|
| Full replay from old weights | 74.14% | 74.14% | 58.29% | 18.83% |
| Ridge statistics | 74.38% | 74.38% | 58.29% | 18.75% |
| Replay the small memory | 71.55% | 70.53% | 53.84% | 19.56% |
| Same with penalty near old weights | 72.71% | 72.17% | 55.43% | 19.69% |
| Match predictions on new requests | 73.73% | 73.62% | 57.07% | 18.82% |
| Match on new and remembered requests | 73.84% | 73.81% | 57.49% | 18.88% |
| Match on a larger memory alone | 73.99% | 74.12% | 58.33% | 18.75% |

* With similar requests together, splitting the
  old loss equally between new and remembered
  questions gained 1.64 points [0.99, 2.29] over
  the stronger hard-label control. It gained only
  0.19 [−0.18, 0.57] over matching on new questions
  alone. On shuffled requests the differences
  were 1.14 [0.56, 1.73] and 0.11 [−0.13, 0.37].
  The intervals pair by source across orders.
* The split lost 0.80 points [−1.56, −0.09]
  against full replay on grouped 4+ and 0.98
  [−1.77, −0.24] on shuffled 4+. The larger
  memory came closer, using 74.65% of the model
  size in extra storage versus 24.88%. These
  percentages cover features and sampling
  information for the soft updates. The hard
  controls also need the labels.
* With grouped arrivals the split used 64.39%
  less update CPU and 2.10% more search CPU
  than full replay. With shuffled arrivals the
  changes were 63.28% less and 2.40% more.
  Updating the ridge statistics took under 0.50%
  of replay CPU but deployment used 7.47% more.
  These are single timings for numerical updates
  after preparing the data, and separate fresh
  deployments. No end-to-end saving established.
  Keep the incoming-only method as a control when
  history is unavailable. With room for statistics,
  compare against ridge before investing in replay.

[Figure](../reports/learning-value-20261221/search-after-updates.png).
The [same streams](#before-solving-after-many-updates)
used the first 20% for the initial fit. The later
updates each saw another 10%. Identical rounded
prices on the excluded requests shared a deployment.
The grade audit passed. Evidence in
`checkpoints/learning-value-20261221/` with
`launch/d28bdcore.py`, `launch/d28bdgrid.py`,
`d28bd-fits.json`, `d28bd-results.json` and
`d28bd.log`. 2026-12-29 Pacific.
