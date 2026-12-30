# Can a search learn which parts of a request to remember?

## Before extracting directions that matter on different sources

A large set of request features can be useful for
discovering how to predict actions. Once those
relations are known, could later learners use a
much smaller set? A change of basis would shrink
the weights, stored examples and the cost of
learning a **new** action from a stream. It could
also forget distinctions the first actions never
needed. Test this on old and newly introduced
operations. See [linear representation learning
across tasks](https://proceedings.mlr.press/v139/tripuraneni21a.html)
for the broader question. The statistic below is
a proposal for these search logs.

### Separate a shared direction from a single source's vote

Let x be the standardized features of a request,
y the action counts in a verified solution and p
their smoothed marginal distribution over practice.
Write n for the length in priced actions. For each
source g, sum the outer products

    G_g = ∑ x ((y − n p) / √p)ᵀ.

This measures how the action mix changes with
the request. A direction supported by one source
only can have a large squared norm. Score it by
agreement **across** sources instead. In particular,
take the leading eigenvectors of

    M = G Gᵀ − ∑ G_g G_gᵀ       where G = ∑ G_g.

This compares predictions for the same action in
different source groups. M can have negative
eigenvalues. The shared centering and marginal p
still depend on all training sources. Do not
interpret it as an unbiased population estimate.

### First question, how well does it predict actions?

* Use the [same fixed folds and program
  encodings](traced-pairing-evidence.md#before-comparing-real-and-broken-pairs)
  as the pairing study. Verified plain 100k
  practice only. Reuse the original dictionary
  of 96 learned functions within each training
  complement. Measure predictions on compressed
  solutions from **excluded** sources. No fit
  sees these identifiers or decisions. Make the
  same source contribute to just one group even
  when its input values change.
* Learn the basis from frequencies of **primitive**
  steps in the original programs. Use that fixed
  basis to price the compressed solutions,
  including the learned functions. Also check a
  basis learned directly from the compressed
  actions. Compare retaining the self terms
  (ordinary squared gradients), input principal
  components, random orthonormal directions
  with seed 0 and the full feature set. Use 32
  directions first. Inspect 16 and 64 as scale
  controls. Keep the first r directions even if
  the last ones have nonpositive scores. Check
  against explicit sums and orthogonal projections.
  The [standard fit](traced-fitting-search-prices.md)
  uses PCG for 40 steps with penalty 16. Do not
  renormalize the projected features. Validate
  logits and prices with the ordinary solver.
* Report the percentage change in action log loss
  against the full model, paired by source.
  Separate longer problems and the new actions.
  Also report top action coverage and numerical
  memory including the projection. Count the
  cost of finding the basis separately in any
  timed comparison.
* Expect the primitive basis at rank 32 to reduce
  loss by at least 1% against input PCA and the
  random control, and preserve full log loss
  within 1% overall and 2% at 4+. Expect dropping
  self terms to improve over keeping them. Credit
  this only with a positive paired lower bound.
  If the transfer fails but the new basis qualifies,
  try learning the basis after discovery. For a
  simpler control within the same full-model
  limits, keep it in the solve comparison even
  when the supervised methods miss. To qualify
  for that comparison also require at least 50%
  less weight storage after charging the basis.
  Action prediction is a screen. Any recommendation
  needs solves, full costs and a check of what is
  retained across a change in tasks.
* No tune, dev or locked test. Prefix `d28bf` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Agreement across sources predicts actions in a new vocabulary

![Prediction error and representation size](../reports/learning-value-20261221/learning-a-basis.png)

**The signal transfers. The small model still
misses the accuracy target.** At rank 32, using
different sources' agreement on the original
actions improved log loss by 1.86% [1.46%, 2.25%]
over PCA, 8.19% [7.34%, 9.09%] over random and
0.46% [0.20%, 0.72%] over the same gradients
including self terms. The first and last effects
also held when learning the basis after adding
the new functions. Source-paired 95% intervals.

| Rank 32 basis | Extra log loss | Extra at 4+ | Extra on new functions | Top action used |
|---|---:|---:|---:|---:|
| Random | 10.50% | 7.55% | 16.46% | 30.77% |
| Input PCA | 3.36% | 1.87% | 2.45% | 35.87% |
| Original actions, with self terms | 1.91% | 0.88% | 1.59% | 37.82% |
| Original actions, across sources | 1.44% | 0.77% | 1.18% | 39.29% |
| New vocabulary, with self terms | 2.35% | 1.38% | 1.62% | 37.26% |
| New vocabulary, across sources | 1.59% | 1.05% | 1.04% | 38.73% |
| All features | — | — | — | 41.38% |

Here “top action used” asks whether the highest
probability operation occurs anywhere in the
solution, excluding paths without priced actions.
The projection and linear readout together use
73.25% fewer entries. The 1.44% extra loss
[0.96%, 1.93%] misses the 1% goal. At rank 64 the
loss gap fell to 0.26% and storage savings fell
to 46.51%, below the 50% requirement. No solve
comparison qualified. The storage figures cover
the weights including the projection. Every arm
also uses the same standardization, action prior
and definitions. These estimates assume serving
in factored form.

The full fit reproduced the saved PCG weights.
Direct group sums, projection equivalence and
price checks passed. Each basis uses only the
corresponding training complement. See
`d28bf-results.json`, `d28bf.log`,
`launch/d28bfcore.py`, `launch/d28bfgrid.py`
and `launch/d28basis.py`. 2026-12-29 Pacific.

## Before charging a direction for correlation

The gradient score can reward repeatedly describing
the same thing. Normalize by the curvature along
a direction v in feature space. At a uniform
action distribution the initial softmax curvature
is proportional to

    vᵀ H v      with H = ∑ n x xᵀ + λ K I

for any zero-sum unit change across K actions.
This suggests ranking by vᵀ M v divided by
vᵀ H v. The initial policy is nonuniform in
practice, so this is an approximation.

* Use the same data, unchanged splits, solver,
  log loss, pricing checks and regularization.
  Keep the primitive actions as the **only**
  supervision for the shared feature directions.
  Use the leading generalized eigenvectors of
  (M, H). Orthonormalize the resulting subspace
  in Euclidean coordinates before refitting.
  Do not change the norm penalty. Check the
  eigen-equations and the ordinary unnormalized
  directions against the previous study.
* Compare retaining self terms, using just the
  diagonal of H, and passing the original score
  through H⁻¹ on **both** sides. Also use the
  leading left singular vectors from a full price
  fit on the original labels as a competitor
  with extra training cost. Check the plain
  input and random baselines from above.
* Same rank 32 and same accuracy and storage
  targets as above. Expect at least 0.50% lower
  log loss than unnormalized agreement, with a
  positive paired lower bound. For a solve test
  require the original screen and a positive
  paired improvement over unnormalized agreement.
  Also check 16 and 64 for scale. If an alternative
  passes instead, allow a separate confirmation
  on fresh practice. Distinguish readout capacity
  from having to fit a basis in the first place.
  Prefix `d28bg`. 2026-12-29 Pacific.

## Accounting for correlated features narrows the loss gap

![Correlation adjustment](../reports/learning-value-20261221/curvature-basis.png)

**The rank 32 basis trained on the original
operations is within 0.44% of full log loss
after the language changes.** Correcting for
correlations reduced loss by 0.99% [0.72%, 1.26%]
versus unnormalized agreement. Excluding the
self terms still mattered, by 0.63% [0.35%, 0.90%].
The advantage over principal components of the
raw features rose to 2.83% [2.31%, 3.35%].
The storage saving stays at **73.25%** including
the projection. This qualifies for a solve test.

| Rank 32 direction choice | Extra log loss | Extra at 4+ | Extra on new functions | Top action used |
|---|---:|---:|---:|---:|
| Agreement alone | 1.44% | 0.77% | 1.18% | 39.29% |
| Correct just the diagonal | 1.59% | 0.84% | 1.26% | 39.29% |
| Correct twice | 4.33% | 2.99% | 11.56% | 38.80% |
| Correct once, keep self terms | 1.07% | 0.31% | 1.52% | 38.80% |
| Correct once across sources | 0.44% | −0.29% | 1.46% | 40.27% |
| Singular vectors of a fitted policy | 0.95% | 0.43% | 2.51% | 38.73% |

The extra loss relative to full has interval
[−0.15%, 1.01%]. Predictions for the new
functions alone still lose 1.46%. Rank 64 is
interesting for a different reason. Its overall
loss was **0.58% lower** than the loss of the full
fit. The original and corrected bases were
computed from the same programs. The generalized
eigen-equations, previous results and rounded
prices checked out. The singular-vector alternative
also qualifies but requires an earlier full fit.
All measurements here condition on successful
practice paths. See `d28bg-results.json`,
`d28bg.log`, `launch/d28bgcore.py` and
`launch/d28bggrid.py`. 2026-12-29 Pacific.

## Before searching with a small learned representation

Do the directions that transfer between action
sets still work when mistakes can change the
search? The agreement term used the training
sources to group related examples. Check how much
those groups helped by also treating **each
request as a separate source**. This simpler
calculation needs no information beyond the
observations and search decisions.

* Train on the same verified 100k practice folds
  using the equivalent `d28aw` archive. Check
  the full weights, learned calls, action prices
  and decisions against that archive. Compare
  the curvature-corrected basis across sources
  at rank 32 with the individual-request version,
  keeping all self terms, unnormalized agreement,
  input PCA, singular vectors of a full primitive
  fit and the public full-width fit. Check rank
  64 across sources as exploratory. Freeze the
  choice of basis before adding the library.
  No group information at deployment. Store and
  multiply the factors separately, and check against
  the dense product.
* Time the complete fit in a fresh process,
  including constructing the basis, new vocabulary,
  labels and model file. Then time an ordinary
  deployment at 100k on excluded sources, separate
  processes with the same warm builds. Independent
  grade audit and paired 95% intervals by source.
  Report the change in saved weights and the file
  on disk, plus costs with and without the shared
  practice. Use single timings only to decide
  whether to repeat. Check agreement with the
  original solve claims at the same limit.
* Expect the primary basis to lose at most 0.50
  points overall and 1.00 at 4+, add at most
  0.50 wrong, save at least 50% of saved model
  bytes and use at most 3% more for fitting plus
  search on either clock. Expect a positive solve
  difference over PCA. For a repeat require
  these storage, cost and solve margins against
  full, plus the same solve margins against the
  simpler projections. Apply the same criteria
  to the variant without source identities. To
  attribute a solve advantage to the agreement
  calculation require positive paired lower bounds
  over PCA and keeping all self terms. Prefer the
  version without source IDs if both qualify.
  Do not claim a gain at fixed compute without
  rotated orders and giving cheaper alternatives
  extra search. Prefix `d28bh`. No tune, dev or
  locked test. 2026-12-29 Pacific.

## Before transferring a basis to a different programming language

Changing the set of output words leaves a lot
of the original problem intact. Try a larger
change. Can the features that help a stack search
also describe the actions used in chains of typed
Python calls, or vice versa? No alignment of
operations or action weights between machines.
Both can use [anonymous relations](../experiments/relational_features.py)
among examples. The request features already
have a lot of structure. Require a gain over
using the inputs without any search decisions
to explain a result by learning.

* Use the [same ungraded practice streams and
  primitive forecast](traced-counting-similar-requests.md#before-asking-why-the-groups-hurt)
  as the earlier counting comparison, including
  both typed discovery streams. Do not use tune,
  dev, transfer evaluation problems or locked
  test. Use anonymous relations on each machine
  instead of numeric predicates, with the ordinary
  input and output type indicators on typed lists.
  Learn a basis on **one machine** from the
  first order's entire discovery history. For the
  reverse direction use the first typed stream.
  Use each request as its own source. Preserve
  the logged update boundaries on the recipient.
  Do not use target action data until it arrives.
* Project only anonymous relations. Standardize
  them within the source when learning the
  directions. On the target standardize by the
  observed prefix only. Fit price weights on that
  prefix with the same PCG solver and penalty 16
  as before. Score primitive actions on subsequent
  submissions before updating. Keep the type block
  unprojected for every estimator that has one.
  Use the same submissions across methods.
* Compare agreement corrected for curvature at rank
  16 with input PCA of the same source, the same
  calculation after permuting the actions between
  source requests, and a random basis (seed 0).
  Include the full representation, dropping the
  shared features entirely, learning the basis
  directly from each recipient prefix and PCA
  of that prefix. Repeat at rank 32 for scale.
  Report log loss and top-action coverage on
  both typed histories and on the stack, with
  95% intervals by source or typed root, keeping
  presentation orders together.
* Predict the transferred rank 16 directions
  improve log loss over PCA and the shuffled
  control by at least 0.50% on the typed histories.
  For live transfer require the gain on **both**
  histories with positive lower bounds and within
  1% of full loss. For reverse transfer apply the
  same test independently to the stack. If the
  recipient alone works better, check whether
  search traces buy anything over PCA there.
  This tests what the features predict. Full
  accounting, live solves and a fresh stream
  are needed before recommending a change.
  Prefix `d28bi`. 2026-12-29 Pacific.

## Before comparing to storing fewer bits

A factorized model can save memory while learning
and serving. If the goal is just a smaller saved
solver, how much of that saving is available by
rounding the dense parameters? The [half-precision
replay check](traced-adapting-from-predictions.md#signed-changes-reproduce-refitting-when-all-requests-remain)
suggests a strong control.

* Starting with the same 100k one-pass PCG fits,
  compare the dense weights and the rank 32
  variants with and without source groups. Keep
  only the projection and smaller fitted matrix
  for each factored predictor. Store each matrix
  as doubles, half precision, or signed 8-bit
  integers with a separate 32-bit scale per column
  from the largest absolute entry. Use nearest
  rounding. Decode to double for computation.
  Do not change the centering, scale, prior,
  definitions or provenance across precisions
  except to record how each is stored. Check
  predictions after reloading. Compare file bytes
  and numerical bytes, excluding unrelated logs.
* First measure price disagreement and distribution
  distance on the same excluded requests. Compare
  to the same model at full precision **and** to
  the dense original. No solve inference just from
  this check. Expect half precision to preserve
  at least 99.90% of its own prices, and the dense
  8-bit fit to come within 5% of the double-precision
  factored file size. If so, include precision
  controls in any solve claim based on checkpoint
  size. Separate fitting speed, saved bytes and
  inference memory, since reducing precision only
  at rest leaves the other two largely unchanged.
  Prefix `d28bj`. 2026-12-29 Pacific.

## Before shrinking the memory of a growing learner

Can the learner discover a useful basis **during
use**, then stop recording features outside that
basis? The [ungraded stream](traced-stream-statistics.md)
keeps a Gram matrix, feature sums for each action
and a sum for every candidate function still in
contention. These dominate the numerical memory.
For a projection P the corresponding statistics
become Pᵀ Gram P, Pᵀ sums and Pᵀ candidate sums.
A change to fewer features need not replay old
programs. A projection learned too early could
still leave the learner blind to real distinctions.

* Use the ordinary ungraded, growing stack
  [forecast streams](traced-counting-similar-requests.md#before-asking-why-the-groups-hurt)
  at 50k only. Keep the actual sequence of requests,
  prior submissions, boundaries and operations.
  Start with the ordinary statistics. At the second
  update, choose a projection from the submitted
  primitive paths in the prefix. Change the
  statistics and use projected features from
  then on. No source identifiers or correctness
  signals for this choice. Record the numerical
  space to keep that prefix **too**, separately
  from the final storage reduction.
* Primary rank 32. Fit the curvature-corrected
  agreement basis treating each request as its
  own source. Standardize features for learning
  it, then absorb the scaling in P. The moment
  learner already subtracts the mean. Compare
  PCA on the same input features, keeping self
  terms, shuffling action paths, a fixed random
  orthonormal basis (seed 0) and no projection.
  Check rank 64 for scale. Include a comparison
  with storing the same full statistics at half
  precision between updates. Check that projecting
  already collected moments and then adding new
  data matches accumulating the projected examples
  ab initio. Compare primitive forecasts on future
  submissions with the original statistics,
  before any update from those submissions.
* Count stored numerical bytes for the covariance,
  action sums, candidate table and projection,
  excluding candidate keys common to all methods.
  Report the peak **retained between updates** and
  final size for the ordinary stream. Distinguish
  this from peak process memory. Check projected
  statistics for the changing library against a
  separate projected accumulation and the ordinary
  learner against its saved state.
* Expect at least 60% less final and 40% less
  peak retained state, with at most 1% extra
  primitive log loss overall and 2% at 4+ after
  switching. Credit learning from search only with
  a positive lower bound over both PCA and shuffling
  in a source-paired comparison. If simpler bases
  preserve accuracy instead, test them alongside
  the best learned one. Require a separate live
  check of learning and transfer before adopting
  any change. No tune, dev or locked test.
  Prefix `d28bk`. 2026-12-29 Pacific.

## A stack basis predicts typed actions better than input PCA

**Partial transfer.** Only the feature directions
crossed machines. The recipient fit its own action
weights from its earlier submissions. The benefit
of the donor's search decisions cleared the bar
on both typed discovery histories, narrowly on
the first. Transfer in reverse failed. Fitting
the directions from the recipient's own search
history worked better in every case.

| Reduction in primitive log loss at rank 16 | Stack to lists | Stack to changed goals | Lists to stack |
|---|---:|---:|---:|
| Transfer vs donor PCA | +0.503% | +0.671% | −0.276% |
| Transfer vs shuffled donor paths | +2.24% | +2.38% | +5.49% |
| Transfer vs full features | −0.61% | −0.31% | −3.13% |
| Local learning vs local PCA | +0.82% | +0.79% | +1.34% |
| Top action occurs in submission, transfer | 51.51% | 54.67% | 36.99% |
| Top action occurs in submission, full | 52.57% | 55.30% | 39.87% |

The 95% intervals for the first row were
[0.25%, 0.77%], [0.44%, 0.90%] and
[−0.57%, 0.01%] by source or root. At rank 32,
transferring cost 0.09% on the original typed
goals, gained 0.07% on the changed goals and
cost 1.59% on stack relative to full. Top-action
coverage sometimes preferred the shuffled fit.
These results concern the probability assigned
to the submitted actions. No solve or compute
claim follows. The shared
[features](../experiments/relational_features.py)
already express relations between inputs and
outputs. Only the directions estimated within
this feature space can be credited to search.

[Figure](../reports/learning-value-20261221/basis-transfer.png).
In `checkpoints/learning-value-20261221/` see
`launch/cxforecast.py`, `launch/d28bhentry.py`,
`launch/d28bircore.py`, `launch/d28birgrid.py`,
`d28bir-results.json` and `d28bir.log`. The first
run stopped writing `d28bi-stack.json` because
the comparison returned a NumPy boolean. After
converting the flag to a Python boolean the entire
comparison ran afresh. Discard the partial file.
2026-12-29 Pacific.

## Before using the directions in a live typed search

Can a new machine solve more requests if the
learner starts with directions from another
machine? A more accurate model of the actions
may reward an inefficient path or have little
effect where search actually runs out of time.

* Start the same typed discovery streams with
  uniform prices. Preserve the type bound, request
  orders, batch boundaries, eight workers and
  1024 executor calls per request. After each
  batch learn from that policy's **own** previous
  solutions. Use only visible information. Replay
  every submitted answer independently and verify
  the updates. Compare overall, after the initial
  batch and on 4+ by root, keeping orders together.
* Transfer the fixed rank 16 basis learned on
  the first stack discovery order. Compare to
  PCA of the same donor inputs and shuffling
  the donor paths, to directions and PCA learned
  from each local prefix, to the full features
  and to the ordinary ridge learner. For all but
  ridge use the same price fit as above. Measure
  CPU and elapsed in fresh processes in rotated
  orders. Separately time producing the transferred
  representation from the existing stack archive.
  Report both costs and the source search that
  would be needed if starting without this archive.
* Predict a gain of at least 0.50 points over donor
  PCA and shuffling with positive paired lower
  bounds on both streams at the same call limit.
  Require at most 0.50 lost against full and local
  training and at most 1.00 lost on 4+. For a
  practical follow-up also require total median
  costs within 3% of ridge on both clocks or at
  least a point of additional solves. Check local
  learning against local PCA separately. Repeat
  cheaper baselines with extra calls before any
  fixed-compute claim. Reused discovery only.
  No tune, dev, typed transfer evaluation or
  locked test. Prefix `d28bl`. 2026-12-29 Pacific.

## A small fitted basis nearly ties the full search policy

**Keep testing the version that needs no source
identities.** It solved 75.79% versus 75.74% on
the full representation. Without normalizing
by curvature, matching directions across sources
gave only 75.30%. These are paired excluded
training sources at 100k practice and deployment,
with a frozen basis preceding the new calls.

| How the directions were chosen | Solve | 4+ | Wrong | Fit CPU saved | Fit and search CPU saved |
|---|---:|---:|---:|---:|---:|
| Full policy | 75.74% | 61.52% | 17.29% | 0.00% | 0.00% |
| Across sources | 75.89% | 61.38% | 17.34% | 11.94% | 3.25% |
| Across requests | 75.79% | 60.96% | 17.44% | 13.46% | 2.68% |
| Keep self terms | 75.55% | 61.52% | 17.49% | 14.77% | 3.36% |
| Across sources without curvature | 75.30% | 60.67% | 17.63% | 15.13% | 1.81% |
| Singular vectors of primitive fit | 75.50% | 61.24% | 17.78% | −13.03% | 0.72% |
| PCA of inputs | 75.30% | 60.53% | 17.58% | 16.01% | 1.34% |
| Across sources at rank 64 | 75.79% | 61.24% | 17.68% | 9.10% | 2.77% |

* Both rank 32 fits met the repeat criteria.
  Across requests the change over full was
  +0.05 points [−0.63, 0.72] overall and −0.56
  [−1.81, 0.59] on 4+. Across sources it was
  +0.15 [−0.58, 0.86] and −0.14 [−1.54, 1.23].
  The change over input PCA was +0.49 [−0.15,
  1.12] and +0.58 [−0.10, 1.24] respectively.
  Both intervals against keeping self terms
  also include zero. Only the source comparison
  with and without curvature has a clear sign
  for that single change, +0.58 [0.05, 1.12].
  The intervals are unadjusted.
* Across requests the file shrank 52.21%,
  the fit took 14.25% less elapsed and the fit
  plus deployment took 4.87% less elapsed.
  Including the common practice reduces the
  savings to 1.06% CPU and 2.21% elapsed. Single
  timings with warm builds. The [public
  fit](traced-fitting-search-prices.md) gave
  identical predictions, learned calls and
  answers to its archive. A separate construction
  agreed with the learned subspaces. The stored
  factors and their dense product gave identical
  rounded prices. All policies passed regrading.

[Figure](../reports/learning-value-20261221/compact-search.png).
See `launch/d28bhentry.py`, `launch/d28bhentry.sh`,
`launch/d28bhgrid.py`, `d28bh-results.json` and
`d28bh.log` in `checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Rounding the full model also saves half the file

**Use the same precision in storage comparisons.**
A dense matrix saved in half precision was already
slightly smaller on disk than the double-precision
factored model. A learned basis still reduces the
number of weights required after decoding. It also
changes which actions the policy prefers.

| Saved model | File saved | Matrix bytes saved | Prices matching own double | Prices matching dense double |
|---|---:|---:|---:|---:|
| Dense, half | 53.31% | 75.00% | 99.980% | 99.980% |
| Dense, int8 | 61.98% | 87.25% | 99.227% | 99.227% |
| Across requests, double | 52.02% | 73.25% | 100.000% | 44.959% |
| Across requests, half | 66.28% | 93.31% | 99.968% | 44.961% |
| Across requests, int8 | 68.38% | 96.38% | 99.042% | 44.986% |
| Across sources, half | 66.24% | 93.31% | 99.940% | 43.103% |

The reference is the dense double-precision
file with the same storage metadata. Model
definitions, prior and input normalization
were unchanged. Relative to **dense half**,
the per-request half model saved 27.79% of the
file. Even unrounded, the per-request model
shifted probability by 16.36% in total variation.
An equivalent solve rate can hide a substantial
change of strategy. Int8 beat the predicted size
target, using 79.19% of the double file with
source directions. Measure solves after decoding
before adopting either representation.

See `launch/d28bjgrid.py`, `d28bj-results.json`
and `d28bj.log` beside the previous results.
All predictions were checked after reloading
and against the ordinary per-request scoring
path. 2026-12-29 Pacific.

## Choosing the basis early loses predictive information

**Keep the full features while the policy is
still learning.** Converting the statistics to
a new basis agreed with replaying the projected
prefix from scratch. Choosing that basis after
the second batch lost too much information about
the later requests. Here the loss is on subsequent
primitive actions at the original 50k allowance
in the ungraded stream.

| Representation | Peak saved | Final saved | Extra log loss | Extra at 4+ |
|---|---:|---:|---:|---:|
| Full at half precision | 74.38% | 74.38% | −0.01% | −0.01% |
| Across requests, rank 32 | 66.50% | 82.94% | 6.82% | 5.75% |
| Keep self terms | 66.50% | 82.94% | 7.13% | 5.69% |
| Shuffle paths | 66.50% | 82.94% | 10.05% | 7.93% |
| Random | 66.50% | 82.94% | 9.34% | 7.24% |
| Input PCA | 66.50% | 82.94% | 7.55% | 5.97% |
| Across requests, rank 64 | 65.88% | 66.12% | 4.03% | 3.32% |
| Input PCA, rank 64 | 65.88% | 66.12% | 2.69% | 2.13% |

Learning from search helped at rank 32. It
reduced loss by 0.68% [0.43%, 0.94%] over
PCA, 2.93% [2.62%, 3.26%] over shuffling
and 0.29% [0.08%, 0.50%] over retaining self
terms. But even rank 64 missed the margin and
trailed PCA. Rounding the original statistics
between updates came within 0.02% of the
original loss. This is a useful control for
a learner that must pause, save and resume.

The peak counts numerical state between updates.
We charged the observations to estimate the
basis through the second boundary. At that
point those cost an extra 19.23% over the
statistics alone. The half-precision control
rounded and restored the Gram matrix, action
and candidate sums, accounting for their
packed size. There is no saving claimed in
resident process memory. The full model
matched its archived state and every projected
library tracked the original candidates. All
methods saw the same later submissions. No live
search claim.

[Figure](../reports/learning-value-20261221/early-projection.png).
See `launch/d28bkcore.py`, `launch/d28bkgrid.py`,
`d28bk-results.json` and `d28bk.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before repeating the compact learner at equal precision

Does a small basis fit faster often enough to
matter at the scale of an entire practice and
deployment? Prefer the version without source
IDs. The earlier grouped comparison was close
and required extra knowledge of the generator.

* Same excluded folds, 100k verified one-pass
  practice and 100k deployment, fresh processes,
  warm builds. Charge the original selective
  practice once to each learner, using the
  matching rotated repetitions from the
  [public optimizer comparison](traced-fitting-search-prices.md).
  Repeat all fits and deployments in rotated
  orders. Include file writes and decoding
  to double precision. Compare median sums of
  fold costs on CPU and elapsed. Also check
  whether the conclusion holds in each order
  and with practice excluded.
* Compare the full policy with per-request
  agreement at rank 32. Store both in half
  precision. Include the ordinary double fit,
  input PCA and retaining self terms, the last
  two at rank 32 and half precision. Check
  every model against the original weights
  after rounding, compare the prices and
  independently regrade submissions.
* Starting from each median job at 100k, give
  cheaper methods extra deployment at 105k,
  110k, 125k, 150k, then double until the cost
  covers the more expensive method on both
  clocks. Use the largest uninterrupted affordable
  increase. Freeze this choice by cost before
  comparing solves. Pair by source with orders
  together. Report if timings cross or move by
  less than the variation between repetitions.
* Expect at least 10% less fit CPU, 25% less
  file space and 70% less weight storage after
  decoding versus dense half. For a dev check
  require the storage margins, at least 5%
  less fit CPU in the median, no more than 1%
  extra median cost on either clock for the
  complete job at 100k, and at most 0.50 points
  lost overall, 1.00 at 4+ and 0.50 added wrong
  versus dense at either precision and the
  same-size controls at affordable limits.
  Require positive lower bounds over the simpler
  bases before crediting agreement with more
  solves. No dev in this comparison. Prefix
  `d28bm`. 2026-12-29 Pacific.

## Better forecasts did not transfer to live search

**Use ordinary ridge on the typed streams.** The
stack basis did a little better than donor PCA
and a little worse than shuffling donor paths.
The [forecast result](#a-stack-basis-predicts-typed-actions-better-than-input-pca)
did not predict the live ordering. Each learner
fit its own earlier answers at the original
1024-call limit per request.

| Learner | Original goals | 4+ | Changed goals | 4+ |
|---|---:|---:|---:|---:|
| Original ridge | 44.95% | 14.33% | 44.13% | 13.95% |
| Stack directions | 43.85% | 13.85% | 43.16% | 13.59% |
| Stack PCA | 43.63% | 13.94% | 43.05% | 13.57% |
| Shuffled stack paths | 44.08% | 13.94% | 43.23% | 13.23% |
| Local directions | 43.51% | 13.71% | 43.00% | 13.68% |
| Local PCA | 43.44% | 13.69% | 42.94% | 13.54% |
| Full softmax fit | 43.74% | 14.05% | 42.98% | 13.57% |

* The transferred fit lost 1.10 points
  [−1.65, −0.57] and 0.98 [−1.54, −0.41] to
  ridge by generating root. After the identical
  first batch the losses were 1.26 and 1.11.
  Even the full softmax lost 1.21 and 1.15.
  Local learning over local PCA gained only
  0.07 [−0.25, 0.39] and 0.05 [−0.23, 0.34].
  A gap between fits alone cannot be attributed
  to projection.
* Relative to ridge the transferred fit took
  3.81% and 4.76% more CPU, 5.67% and 4.15%
  more elapsed, and 1.73% and 1.15% more
  executor calls. The fresh process building its
  basis from an existing stack history added
  3.62% and 3.55% of the respective ridge CPU
  costs, 26.38% and 25.74% elapsed. Creating
  that history from scratch at the archived
  timing adds another 169.38% and 165.98% CPU,
  319.97% and 312.17% elapsed. The latter
  costs can be shared with other uses.
* The transferred directions matched the offline
  fit. We recovered all prefix and model digests,
  checked the initial search and the entire
  ordinary learner against the archive, and
  executed submitted paths with a separate
  executor. Timings varied by order. These
  discovery streams do not measure generalization
  to new typed questions. No further transfer
  evaluation or longer searches warranted.

[Figure](../reports/learning-value-20261221/live-basis-transfer.png).
See `launch/d28blcore.py`, `launch/d28bllive.py`,
`launch/d28blcheck.py`, `launch/d28blgrid.py`,
`d28bl-results.json` and `d28bl.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before learning a soft preference for useful directions

The smaller bases keep only directions that
predict the old vocabulary. What if the learner
kept all features but spent less capacity on
directions that tell it little about its own
actions? A softer preference might retain
distinctions needed for newly invented functions.
[Recursive feature machines](https://arxiv.org/abs/2212.13881)
alternate between fitting and learning a feature
metric from gradients. For [linear predictors](https://arxiv.org/abs/2401.04553)
the average outer product of the input gradients
of the logits is proportional to WWᵀ for a
feature-by-action weight matrix W. Here the first
fit and the second fit use different dictionaries.

* Take the same 100k excluded training sources
  and primitive actions as in the [earlier
  screen](#before-extracting-directions-that-matter-on-different-sources).
  Use the inexpensive price estimate obtained
  by solving for the initial quadratic step of
  the multinomial model on those actions. For
  initial probabilities p and counts y, use
  residual y − np, weighted covariance Σnxxᵀ,
  and the per-action Hessian approximation
  p Σnxxᵀ + 16 I. Compare with W from the full
  primitive fit. Learn the metric before adding
  the library and never update it during the
  second fit.
* Use the positive square root of WWᵀ as the
  feature kernel, rescaled to mean eigenvalue
  one. Mix equally with the identity. Multiply
  standardized inputs by the square root of
  this mixture, refit the expanded vocabulary
  at the usual regularization 16 and fold the
  map into the final weights. The output is an
  ordinary full-width linear policy, at unchanged
  serving cost. Verify equivalence before and
  after this last multiplication. Include the
  unmixed kernel for scale.
* Controls with the same spectrum learned from
  the initial estimate but different directions
  use input PCA, random orthogonal directions and
  directions learned after shuffling primitive
  programs between training requests (seed 0).
  Check scalar changes in penalty to 8 and 32,
  the best hard cutoff from the earlier study
  at rank 64, and the unmodified fit. Report
  the paired held-out log loss on solved paths,
  including the new functions and 4+. No tune,
  dev or locked test.
* Expect the cheap estimate to reduce overall
  log loss by at least 0.50% versus the original
  fit and by 0.25% versus each matched-spectrum
  control, with positive lower bounds by source.
  Require no overall loss versus either scalar
  adjustment or the hard cutoff and no increase
  on 4+ to proceed to live search. Apply the
  same test to the more expensive estimate,
  charging its extra fit if it alone works.
  This tests the learned metric. Any solve or
  efficiency claim requires new searches and
  full accounting. Prefix `d28bo`.
  2026-12-29 Pacific.

## Less fitting work at equal precision survives the timing repeats

**Check the compact policy on dev.** Across
requests it solved 75.79% at 100k on excluded
sources, 0.05 points [−0.63, 0.72] above the
dense half fit. We have evidence for fitting
and storage savings. The solve change remains
uncertain.

| Model at 100k | Solve | 4+ | Wrong | Prices retained after rounding |
|---|---:|---:|---:|---:|
| Dense double | 75.74% | 61.52% | 17.29% | 100.000% |
| Dense half | 75.74% | 61.52% | 17.29% | 99.980% |
| Across requests, half | 75.79% | 60.96% | 17.44% | 99.968% |
| Keep self terms, half | 75.55% | 61.52% | 17.49% | 99.964% |
| Input PCA, half | 75.35% | 60.53% | 17.54% | 99.932% |

* The compact learner used 27.97% fewer file
  bytes and 73.25% fewer decoded weight bytes
  than dense half. With practice excluded, fit
  and deployment saved 2.43% CPU and 5.01%
  elapsed. The fit alone saved 15.29% and
  14.88%. Across orders the complete job
  including common practice saved 0.73% to
  1.15% CPU and 2.01% to 2.44% elapsed. The
  median CPU saving of 0.73% is smaller than
  the 1.57% range in the dense bills.
* Against dense half, 105k needed 0.22% extra
  median CPU and 1.16% less elapsed. Keep
  100k. Against dense double, 105k fit in
  every order. Solves stayed at 75.79% and
  wrong rose to 17.49%. At 125k the compact
  cost exceeded all references on both clocks.
  This is a small cost effect. Extra compute
  made no difference to the solve comparison.
* The per-request model led PCA by 0.44 points
  [−0.19, 1.06] and keeping self terms by 0.24
  [−0.24, 0.73]. It lost 0.56 [−1.81, 0.59]
  at 4+ against either dense model. The point
  estimates pass the screen, but a material
  loss at 4+ is possible. Every model reproduced
  the original parameters after casting. All
  deployments matched across repetitions and
  passed independent grading.

[Figure](../reports/learning-value-20261221/small-fit-whole-job.png).
See `launch/d28bmentry.py`, `launch/d28bmentry.sh`,
`launch/d28bmgrid.py`, `d28bm-frozen.json`,
`d28bm-results.json` and `d28bm.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before checking the compact policy on traced dev

**One fixed comparison on reused dev.** Rank 32
across requests met the cost, storage and solve
margins after rounding. We still lack positive
evidence that its preference for agreement is
useful for solves. Check whether the savings
and limited changes survive the larger training
history and a different request distribution.

* Use the existing [verified 100k practice](traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
  with selective verification. Charge its matching
  repetitions to every job. Fit the same five
  policies as on excluded sources. Price the full
  saved file, weight bytes after decoding, fit,
  deployment and complete job. Reproduce the
  original public double-precision weights and
  submissions. Same repeated timing protocol,
  rate pairing by dev source, independent grading,
  fresh processes and warm builds. Check both
  100k and 400k. Use the per-request version,
  with no source identities used for learning.
* Start at each limit and give the cheaper option
  extra attempts in steps of 5%, 10%, 25% and
  50%, then double until both clocks are covered.
  Freeze affordable limits by median complete CPU
  and elapsed before comparing solves. Report
  whether every order supports the same decision.
  Report the fixed-limit comparison separately.
* Expect at least 10% lower fit CPU, 25% smaller
  file than dense half, and 70% smaller decoded
  weights, with no more than 0.50 points lower
  solves, 1.00 lost on 4+ and 0.50 added wrong
  at affordable limits. For a compact option
  require these margins versus **both** dense
  references at each limit and no increase in
  either median complete bill relative to dense
  half at the original caps. Require a positive
  paired lower bound for a solve improvement
  at covered cost. Check PCA and keeping self
  terms to isolate whether learning the basis
  matters. A narrow difference on reused dev
  is weak evidence and cannot establish transfer
  to the locked test. No further tuning here.
  Prefix `d28bp`. 2026-12-29 Pacific.

## A soft preference helps new actions alone

**Keep the ordinary metric for the full path.**
Learning a metric from the primitive actions
predicted the new calls better. Overall log
loss was unchanged with the cheap estimate
and worse with the full fit.

| Change in excluded log loss, less is better | All | 4+ | New actions |
|---|---:|---:|---:|
| From the initial quadratic step | +0.06% | +0.88% | −1.40% |
| From a full primitive fit | +0.67% | +1.48% | −1.38% |
| Initial step without the identity mixture | +1.51% | +2.82% | −0.79% |
| Initial spectrum, random directions | +0.63% | +0.76% | +0.88% |
| Initial spectrum, shuffled paths | +1.46% | +1.67% | +0.27% |
| Initial spectrum, input PCA directions | +2.67% | +3.24% | +0.34% |
| Use penalty 8 throughout the final fit | +1.11% | +1.93% | −0.46% |
| Use penalty 32 throughout the final fit | +1.32% | +0.42% | +3.66% |
| Keep 64 agreement directions | −0.58% | −0.96% | +0.23% |

On the new actions alone, the reduction for
the initial step was 1.40% [0.66%, 2.17%].
On the whole path the change in loss was
+0.06% [−0.35%, 0.46%]. With the same spectrum
the metric improved over random directions by
0.57% [0.08%, 1.06%] and over shuffling by
1.39% [1.08%, 1.70%]. This isolates a contribution
from learning. It does not justify an additional
fit or search.

The score after folding the metric into the
weights matched the score using separate
multiplications. Both the full and rank 64
reference losses matched the earlier records.
[Figure](../reports/learning-value-20261221/favoring-directions.png).
See `launch/d28bocore.py`, `launch/d28bogrid.py`,
`d28bo-results.json` and `d28bo.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## A smaller policy on traced dev takes less time to fit and more CPU overall

**Keep the full policy.** The learned rank 32
basis improved on compressing the inputs alone
at 400k. The difference from the full policy was
uncertain at both limits, and the compact version
needed slightly more CPU. No improvement at
fixed compute established here.

| Traced dev | Solve | 4+ | Wrong | Whole CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| 100k dense half | 65.83% | 41.00% | 19.33% | 0.00% | 0.00% |
| Across requests | 65.67% | 40.67% | 19.67% | +0.30% | −1.11% |
| Keep self terms | 65.17% | 40.00% | 19.67% | +0.11% | −1.13% |
| Input PCA | 64.83% | 39.67% | 20.33% | +1.53% | −0.21% |
| 400k dense half | 67.50% | 43.67% | 22.33% | 0.00% | 0.00% |
| Across requests | 68.00% | 44.33% | 21.33% | +0.52% | −0.44% |
| Keep self terms | 67.33% | 43.00% | 21.83% | +0.92% | −0.88% |
| Input PCA | 66.67% | 42.33% | 22.83% | +3.10% | +1.37% |

* At 100k the solve difference against dense
  was −0.17 points [−1.56, 1.16]. At 400k it
  was +0.50 [−0.84, 1.82]. Wrong changed by
  −1.00 [−2.50, 0.51] at 400k. The compact
  version gave the same program or abstention
  as the original on 83.83% and 84.67% at the
  respective limits. Saving dense weights in
  half precision preserved every submission
  and grade. Attempts matched on 98.67% and
  98.50% of requests.
* At 400k the gain over PCA was 1.33 points
  [0.16, 2.65], with higher 4+ and both costs
  lower in every order. At 100k the difference
  was +0.83 [−0.34, 1.99]. Both comparisons
  against keeping self terms include zero.
  These are unadjusted intervals by source on
  reused dev. This is limited evidence for the
  utility of the action traces under compression.
* Against dense half, the per-request model saved
  30.04% of file bytes, 73.25% of decoded weight
  bytes, 12.99% of fit CPU and 13.31% of fit
  elapsed. Deployment alone cost 1.55% more CPU
  at 100k and 1.00% more at 400k. Even against
  the original dense double, the complete job
  used 0.06% and 0.85% more median CPU at the
  two respective limits. CPU differences were
  small and varied by order. Neither dense
  comparison paid for extra search on both
  clocks. Keep the simpler full public fit.
* The double control matched the original
  weights and both deployments. The runs
  matched across orders and passed independent
  grading. Common practice was charged from
  the corresponding public repetitions. No
  locked test used.

[Figure](../reports/learning-value-20261221/compact-dev.png).
See `launch/d28bpgrid.py`, `launch/d28bmentry.py`,
`launch/d28bmentry.sh`, `d28bp-frozen.json`,
`d28bp-results.json` and `d28bp.log` in
`checkpoints/learning-value-20261221/`.
2026-12-29 Pacific.

## Before learning a penalty from repeatable updates

Which directions in feature space deserve
more weight? The [earlier soft
metric](#a-soft-preference-helps-new-actions-alone)
let every solution vote for itself. Try a
different use of [groupwise empirical
Bayes](https://doi.org/10.1002/sim.6732).
Estimate how much **different** requests
agree on the first update in each direction.
Learn the penalty from those moments before a
single fit. Keep all features. This is a
heuristic, since the library, priors and axes
also depend on the same data.

* In the feature eigenbasis already used by
  [the optimizer](../experiments/price_fit.py),
  let Q be the transformed inputs, m the priced
  path lengths, p the smoothed action frequencies,
  R the residual counts Y − mpᵀ and s the
  eigenvalues of Qᵀ diag(m) Q. The squared
  gradient with self terms removed is

      A = (QᵀR)² − (Q²)ᵀR²

  with elementwise squares. No source labels
  are needed. For feature i and action a divide
  A by (16 + sᵢ pₐ)², as for an approximate
  first Newton step. Under a local linear model
  the gradient response to independent unit
  variance weights has squared norm
  sᵢ² ‖pₐ(eₐ − p)‖². Divide that by the same
  denominator to get an exposure. This ignores
  the effect of dropping self terms on the
  response, so directions dominated by one
  request may receive too little weight.
* Sum both quantities across actions. Use
  their ratio as a variance estimate, adding
  one unit of exposure at the pooled rate.
  Bound relative variances to [0, 4], normalize
  to mean one and mix equally with the identity.
  Divide penalty 16 by these variances. Compare
  stronger mixing (90% learned), keeping self
  terms, shuffling the variances (seed 0),
  sorting them by input eigenvalue, and scalar
  penalties 8, 16 and 32. Also pool across
  features to learn a penalty per action, then
  use the geometric mean of both penalties.
  Check the pair formula directly, transformed
  optimization and unmodified baseline.
* Same excluded training sources and combined
  solver as [the two prices
  study](traced-learning-when-to-finish.md).
  Use 20k practice for 10k and 50k and 100k
  practice for 200k. Freeze submissions before
  grading. Measure log loss on excluded practice
  paths in each training vocabulary, live solves,
  4+, wrong answers, attempts and executions.
  Check that the mapping folds into ordinary
  linear weights. No extra inference.
* Expect the feature estimate to beat the
  ordinary fit most at 10k and reduce log loss.
  Go to timing for at least 0.50 points gained
  with positive paired 95% lower bound by
  source and 4+ improvement, or at least 10%
  fewer executions with no solve loss. Allow
  at most 0.25 points lost elsewhere. Require
  beating the scalar, self, sorted and shuffled
  controls to credit the repeatability estimate.
  Other pooling choices are exploratory. No
  tune, dev or locked test. Prefix `d28rx`
  in `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Better forecasts from agreement and more short solves from a constant penalty

![Adaptive versus constant regularization](../reports/learning-value-20261221/penalties-from-repeatable-updates.png)

**Time penalty 32.** It qualified as a
control in the short comparison, despite
predicting actions worse. Its solve advantage
over ordinary training was 0.63 points
[0.05, 1.25] at 10k, −0.15 [−0.72, 0.43]
at 50k and 0.34 [−0.15, 0.83] at 200k.
The data do not establish an advantage over
the adaptive penalty at 10k. The difference
was 0.29 points [−0.20, 0.81]. These are
paired 95% intervals by excluded source,
without a correction for selection.

| At 10k after 20k practice | Solves | 4+ | Wrong | Attempts vs ordinary | Executions vs ordinary |
|---|---:|---:|---:|---:|---:|
| Ordinary | 72.04% | 53.51% | 16.07% | 100.00% | 100.00% |
| Agreement | 72.38% | 53.79% | 15.88% | 99.52% | 99.55% |
| Include self | 72.38% | 53.93% | 15.73% | 99.84% | 99.72% |
| Penalty 32 | 72.67% | 54.21% | 15.44% | 102.55% | 100.98% |

* The agreement penalty lowered excluded log
  loss by 0.47% [0.30%, 0.64%] with shorter
  practice and 0.42% [0.27%, 0.57%] with
  full practice. Keeping self terms recovered
  most of the benefit at 0.43% and 0.37%.
  Shuffling or sorting the learned variances
  by input variance made both forecasts worse.
  Penalty 32 raised loss by 1.59% and 1.41%.
  This points toward studying the specific
  search decisions that changed.
* At 200k agreement beat sorted directions by
  0.83 points [0.28, 1.41] and shuffled by
  0.58 [0.15, 1.04], but tied penalty 32
  and lost 0.14 points at 4+ vs ordinary.
  No adaptive penalty qualified. Baseline
  choices and work reproduced. Checked the
  pair identity and fitted prices by changing
  coordinates. All proposals were frozen and
  independently graded. No tune, dev or test.
* Registration `11556206`. See
  `d28rx-frozen.json`, `d28rx-results.json`,
  `launch/d28rxcore.py`, `launch/d28rxgrid.py`,
  `launch/d28rxscore.py` and
  `launch/plot-penalties-from-repeatable-updates.py`.
  2026-12-30 Pacific.

## Before charging for the scalar control

* Repeat 20k practice and time the public
  `--reg 32` fit followed by 10k deployment.
  Compare the usual 16 at 10k, charging both
  for identical practice, fitting, solving
  and grading on the same excluded sources.
  Use warm builds, fresh processes and
  rotated order. Check the model, answers
  and work against the penalty screen.
* Use [the earlier timing
  procedure](learning-for-a-search-budget.md#before-charging-for-the-new-loss).
  Compare median sums across folds on both
  clocks. From 10k try 10.25k, 10.5k, 11k,
  12.5k, 15k, 20k, 25k, 30k, 40k, 50k then
  double as needed. Decrease by 1k to 5k
  then halve as needed. Freeze the first
  limit covering penalty 32 on both clocks
  and the largest affordable limit before
  scoring. Check sensitivity across rotations.
* Expect little timing difference. Require
  at least 0.50 points over the covering
  control with positive source-paired 95%
  lower bound and positive 4+ change to
  advance to training tune. No dev or test.
  Prefix `d28rz`. 2026-12-30 Pacific.

## Penalty 32 passes the short comparison on excluded sources

![Whole job including the fit](../reports/learning-value-20261221/paying-for-the-constant-penalty.png)

**Check on training tune.** The public
`--reg 32` command matched the screen. At
the same 10k limit it solved 72.67% against
72.04% for penalty 16, with 15.44% wrong
against 16.07%. CPU fell 0.90% and elapsed
fell 0.74% including practice, fitting,
deployment and grading. This is a narrow
margin but both clocks favored the change
in every rotation. The practice and stopping
model were identical. Proposals can change
the actual stopping decisions.

* At 10k the gain was 0.63 points [0.05, 1.25]
  and 0.70 [−0.44, 1.94] at 4+. Wrong fell
  0.63 [0.10, 1.21]. The cheaper ordinary
  9k fit both clocks in every rotation and
  solved 71.94%, a difference of 0.73 points
  [0.15, 1.34]. Source-paired 95% intervals
  on the same requests as the screen.
* Relative to ordinary 10k, 0.68% went from
  no submission to correct and 0.29% in
  reverse. Another 0.63% went from wrong
  to correct and 0.39% in reverse. Total
  submission rates tied. Giving penalty 32
  more credit for generalization needs
  evidence on another split.
* Confirmed exclusion, recovered both sets of
  prices, matched proposals and charges to the
  screen, selected limits by time and regraded
  practice and deployment. No tune, dev or
  locked test. Registration `7dc16c68`. See
  `d28rz-frozen.json`, `d28rz-results.json`,
  `d28rz-every.json`, `launch/d28rzgrid.py`,
  `launch/d28rzscore.py`, `launch/d28rzsens.py`
  and `launch/plot-paying-for-the-constant-penalty.py`.
  2026-12-30 Pacific.

## Before checking the constant penalty on training tune

* Use the public learner at 20k practice
  on all mining sources, keeping every
  other choice fixed. Compare `--reg 32` at
  10k to ordinary 9k, 10k, 10.5k, 11k and
  12.5k on their disjoint training tune.
  Extend below by 1k to 5k then halve or
  above to 15k then double as needed. Use
  the same practice within each rotation,
  paying for it and the complete fit and
  search with verification. Fresh processes,
  warm builds, reversed and rotated order.
  Check every fitted price and repeated
  answer. Choose an affordable limit and the
  first ordinary limit covering both median
  clocks before regrading.
* Predict that the gain shrinks with more
  sources to learn from. Require 0.50 points
  over the covering control with positive
  4+ change, and no loss at the same limit,
  to test on reused dev. Report 95% intervals
  by source and the 10.5k sensitivity. No
  locked test. Prefix `d28sa` in the same
  directory. 2026-12-30 Pacific.

## The short gain reverses on training tune

![The same penalty on disjoint training sources](../reports/learning-value-20261221/the-penalty-on-new-training-sources.png)

**Keep penalty 16.** After fitting on the whole
mining set, penalty 32 at 10k solved 69.42%
on training tune. Ordinary 10k solved 71.13%.
The difference was −1.72 points [−3.85, 0.00].
At 4+ it was −3.54 [−8.47, 0.92]. Wrong
answers rose from 17.18% to 18.56%. These
95% intervals pair by generating source.
Both the learning and evaluation sets changed
relative to the earlier folds.

* At 10k the stronger penalty cost 0.41%
  less median CPU and 0.35% more median
  elapsed. Each clock changed direction
  across rotations. The cheaper ordinary
  8k solved 69.76%, a difference for the
  stronger penalty of −0.34 points
  [−1.83, 1.08]. The first covering control
  at 12.5k solved 71.48%, a difference
  of −2.06 [−4.29, 0.00]. The 10.5k
  sensitivity had the same solve rate and
  interval. The decision holds either way.
* Verified disjoint sources, reconstructed
  the prices, checked identical decisions on
  repeat and regraded all cells. The terminal
  wait ended early during the shorter control.
  The capped job finished with a successful
  time record and complete frozen output.
  No dev or locked test. Registration
  `04c3deb3`. See `d28sa-frozen.json`,
  `d28sa-results.json`, `launch/d28sagrid.py`,
  `launch/d28sascore.py` and
  `launch/plot-the-penalty-on-new-training-sources.py`.
  2026-12-30 Pacific.
