# Can sampling deep searches recover what full practice teaches?

## Before fitting with randomly continued searches

**Give easy discoveries weight one and rare
discoveries the inverse chance of getting that
far.** [Shortening all practice searches](traced-when-to-stop-practice.md#deeper-practice-also-teaches-when-to-use-a-function)
preserved much of the useful library but lost
lessons about where to use it. [Predicting the
value of more practice](traced-predicting-practice-value.md)
proved difficult. Try an unbiased estimate of
the expensive teacher's action totals, using no
predictor. Compare its variance to the bias
from treating all observations the same.

This uses the [Horvitz–Thompson estimator](https://online.stat.psu.edu/stat506/Lesson03).
A connection with [active statistical inference](https://arxiv.org/abs/2403.03208)
is that we can afford some information on
every example, say the outcome of a cheap
search, and an exact label only on a subset.

* Use the earlier verified early-check teacher
  `d28z` on training sources. It makes an early
  proposal by searching backwards after 20% of
  its forward budget and checks the answer.
  Stop on accepted answers. On the rest take
  a fair coin flip per problem to decide
  whether to continue. Also try 25% and 75%
  continuation. Decide independently of all
  grades and program features. Reconstruct the
  outcome from saved attempts. Check overlap
  between training folds.
* For any **fixed** coding of the decisions,
  the expected sum of weighted action labels
  equals the full sum. This includes the
  cross-entropy gradient at fixed prices.
  It says nothing about the variance, the
  fitted model, or the effect of selecting a
  different library. Isolate this question
  using the same library discovered only on
  early successes within each fold. Compare
  unweighted, inverse probability, halfway
  between the two and a within-sample random
  permutation of the inverse weights. Include
  early alone and full. Normalize features
  and fit the ordinary frequency prior with
  the corresponding weights.
* Reuse the PCG fit and its regularization.
  Check the full fit. On the other sources
  compare the learned policy to full practice
  by KL divergence on priced actions and
  agreement of the rounded prices. Test
  prediction of real verified labels from the
  same teacher on excluded sources, especially
  4+ steps. Keep late and early labels separate.
  Repeat on independent continuation draws,
  pairing the competing fits. No tune, dev
  or locked test.
* Expect less bias on late lessons, but too
  much variance for the smallest sample. At
  50% predict that inverse or halfway weighting
  reduces mean divergence by 5% or more against
  no weighting and beats shuffled weights.
  Try actual solving if it also recovers at
  least half the lost log loss on long
  problems when a loss is present. Check
  coverage against the early-only baseline
  before proposing any reinvestment. This is
  a replay about learning. Charge actual
  compute before any efficiency claims.
  Prefix `d28iw` in `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## Inverse weighting helps on late problems and hurts the full policy

![Comparing what a sample of longer searches teaches](../reports/learning-value-20261221/sampling-deep-practice.png)

**Give observed lessons equal weight for
now.** At 50% continuation, doubling late
weights reduced excess loss on other late
solutions from 4.11% to 3.24%. It increased
KL divergence from the full policy by 16.41%
against equal weighting. Every draw went
in that direction. At 25% and 75% continuation
the corresponding increases were 22.86%
and 6.87%. The halfway adjustment recovered
more rounded prices yet also missed both
targets at 50%.

| Weights at 50% | KL recovered | Price agreement | All loss | Early loss | Late loss | 4+ loss |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 62.71% | 74.79% | +0.89% | +0.33% | +4.11% | +1.00% |
| Halfway | 61.63% | 77.58% | +0.98% | +0.54% | +3.49% | +1.02% |
| Inverse | 56.60% | 74.57% | +1.17% | +0.80% | +3.24% | +1.16% |
| Shuffled | 56.65% | 75.71% | +1.08% | +0.50% | +4.39% | +1.24% |

* KL recovered is the reduction in divergence
  from the full fit relative to using early
  answers alone. Prices and KL average equally
  across folds. Loss is excess held-source
  action log loss versus full practice,
  pooling action occurrences before averaging
  draws. The early library is fixed within
  each fold. Rebuilt every full rounded price
  with the ordinary learner. Checked the
  overlaps and early decisions.
* The teacher solved 63.57% early and 70.04%
  in all. Stopping early used 35.09% of
  attempts. Continuing half the time saves
  32.45% in expectation and retained 95.43%
  of verified lessons on average. Real time
  and solve rate after fitting remain unmeasured.
* Registration `255bf7de`. See `d28iw-results.json`,
  `launch/d28iwarchive.py`, `launch/d28iwcontrol.py`,
  `launch/d28iwfit.py`, `d28iwcontrol.log` and
  `d28iw.log`. 2026-12-29 Pacific.

## Before separating shared statistics from conditional lessons

The same random sample supplied an action
frequency, a distribution of solved questions
and lessons about which action to use in a
specific context. The last has many more
parameters. Could the learner correct only
its shared statistics?

* At 50% continuation, reuse the fixed libraries
  and draws above. Withhold the same sources.
  Cross ordinary or inverse weights for the
  frequency prior, feature center and scale,
  and conditional loss. Fit the same PCG model.
  Also adjust just the prior after fitting or
  project the correction onto the total weight
  alone, to isolate the change in effective
  regularization. Check both original endpoints.
* Predict that a corrected prior with unweighted
  conditional training will reduce KL to the full
  learner. Check it with either normalization.
  Use paired comparisons on the same draws.
  Require at least 5% less KL and a reduction
  of at least 25% in excess loss at 4+ relative
  to ordinary sampling, without increasing
  overall loss, before paying for new searches.
  In particular, check for gains that survive
  on early and late solutions separately.
  No changes to the teacher, tune, dev or test.
  Evidence prefix `d28ix`. 2026-12-29 Pacific.

## The conditional update accounts for most of the divergence

![Correcting shared statistics separately](../reports/learning-value-20261221/separating-sampling-corrections.png)

**Keep equal weights.** Correcting only the prior
reduced KL divergence from the expensive fit by
0.18%, or 0.31% with corrected feature scaling.
Both increased loss on 4+ problems. Emphasizing
individual late lessons in the conditional fit
accounted for most of the 16.41% increase in
divergence.

| Statistic corrected | Change in KL | Excess loss, early | Late | 4+ |
|---|---:|---:|---:|---:|
| None | Same | +0.33% | +4.11% | +1.00% |
| Prior | −0.18% | +0.40% | +3.87% | +1.03% |
| Scaling | +0.42% | +0.31% | +4.14% | +1.00% |
| Conditional fit | +15.24% | +0.74% | +3.41% | +1.13% |
| All | +16.41% | +0.80% | +3.24% | +1.16% |

Only correcting the aggregate action mass
increased KL by 2.54%. Adjusting the prior
after fitting narrowed the gap at 4+ by 5.13%
but raised KL by 3.27%. KL changes compare
to equal weights. Loss compares to full
practice. Checked the equal and inverse
endpoints on every draw. No search runs.
Registration `e557e9fa`. See `d28ix-results.json`,
`launch/d28ixfit.py` and `d28ix.log`.
2026-12-29 Pacific.

## Before choosing problems by the value of an observation

Can we choose which questions get a deeper
search **before practice starts**? This would
avoid predicting the cost of resuming an
unfinished search or keeping its state alive.
Use the same verified early-check teacher and
unweighted fit as above. Only visible questions
from the practice split may determine the order.
The fixed early library keeps the test about
learning which operations to try.

* Plan a long search for half the requests.
  All the rest stop at the early checkpoint.
  The plan can spend a slot on a problem that
  gets solved cheaply. Use the ordinary price
  features, centered and scaled on all practice
  questions. Keep the usual floor on scale.
* Approximate fitting each action by ridge
  regression on these features. Start with
  covariance `M = I / 16`. At each step pick
  the observation with greatest reduction in
  total predictive variance on the practice
  requests. With feature matrix X the score of
  x is `||X M x||² / (1 + xᵀ M x)`. Update M
  as for adding x to the fit. This is a greedy
  [transductive experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf).
  Compare choosing the most uncertain
  observation itself, `xᵀ M x`, and the largest
  initial scores without updating.
* As a distribution-preserving alternative,
  [pair similar requests](https://home.uchicago.edu/~amshaikh/webfiles/pairscovariatesmain.pdf)
  greedily using feature distance and send
  one in each pair to longer search at random.
  Repeat the random decisions using the
  continuation seeds above. Include choosing
  a uniformly random half. Check the predicted
  variance reductions and the full fit. Report
  the actual fraction of additional lessons
  covered and of the original attempts spent.
* The policies may spend quite different
  amounts. Compare divergence from the full
  learner and excess held-source action log
  loss with ordinary sampling interpolated at
  matched **expected attempts** using the
  previous continuation curve. This is a
  screening approximation. For a positive
  follow-up match the effort more directly.
  Expect at least 5% less divergence from
  targeting the whole set, with lower excess
  loss overall and on 4+ problems. Require
  that and improvement over fixed scores to
  pursue greedy design. Use the same threshold
  against sampling for the alternatives. No
  deployment or time claim. No tune, dev or
  locked test. Prefix `d28iy`, 2026-12-29 Pacific.

## Selecting for the whole set passes an approximate comparison

![Allocating the second stage of search](../reports/learning-value-20261221/planning-deep-practice.png)

**Test this on real solves.** Targeting uncertainty
across all practice requests kept 56.77% of late
lessons at 69.15% of full attempts. The policy came
12.29% closer to full practice by KL divergence,
closing 13.05% of the excess log loss overall and
12.09% at 4+. Early labels got slightly worse. The
overall improvement in log loss itself was only 0.11%.

| Plan | Attempts | Late kept | KL saved | Gap closed overall | At 4+ |
|---|---:|---:|---:|---:|---:|
| Random half | 67.39% | 51.74% | 5.93% | −2.54% | −20.27% |
| Half within pairs | 67.69% | 49.81% | 5.00% | 7.18% | −9.21% |
| Fixed initial scores | 64.47% | 48.50% | −5.16% | −20.73% | −49.39% |
| Greedy for own uncertainty | 71.31% | 57.52% | 2.31% | 16.45% | 30.82% |
| Greedy for the whole set | 69.15% | 56.77% | 12.29% | 13.05% | 12.09% |

* The rightmost columns compare with earlier
  random continuation interpolated at matched
  expected attempts. A fresh random half also
  gained on KL and lost on long solutions,
  so the reference matters. Selecting by each
  question's own uncertainty did best on 4+
  after paying more.
* Updated the covariance and variance reduction
  in place and verified against direct inversions
  along the way. Every plan and score used only
  the visible practice questions. The objective
  is a linear approximation to action prediction.
  An early answer still uses a selection slot.
* Registration `c76045d3`. See `d28iy-results.json`,
  `launch/d28iydesign.py`, `launch/d28iyfit.py`
  and `d28iy.log`. 2026-12-29 Pacific.

## Before matching the continued work and testing solves

* Freeze the plan targeting the whole practice
  set, the uniform early checkpoint, full practice,
  and the early library from the preceding experiment.
  Draw new random orders for continuing searches.
  Within each practice fold let a random order spend
  the **same additional attempts** as the frozen
  design. Charge each continuation at its actual
  recorded cost, independent of success. Include
  the first continuation crossing the limit in
  the primary control. Check the policy readout
  without it too. This uses full histories only
  to match effort, an evaluation control. No
  external information for the plan.
* Recheck changes in KL and held-source log loss
  at 4+ and overall. Compare with own uncertainty
  as a secondary reference at its original cost.
  Run new 100k deployments on excluded training
  sources using these weights, ordinary scheduling,
  10% joins and independent regrading. Check the
  price arrays used for deployment. Report the
  seed range and paired differences by generating
  program, averaging over random controls before
  bootstrapping. Also check the difference in
  attempts from an extra continuation.
* Predict at least 5% lower KL against covering
  random practice with a smaller log loss gap
  on 4+ problems, and a gain of 0.25 solve points
  with no loss on long problems. Require the
  solve gain and improvement in prediction to
  try the plan live. Check that full practice
  helps over early alone. Replaying practice
  saves time here, so this cannot establish
  whole-job efficiency. All grading stays on
  training data away from tune, dev and test.
  Prefix `d28iz`, 2026-12-29 Pacific.

## The policy improves slightly and longer solves slip

![Deep practice at matched effort](../reports/learning-value-20261221/planned-practice-and-solving.png)

**Keep ordinary practice.** The plan for the whole
set gained 0.18 points [−0.24, +0.61] compared with
random continuations covering its cost in attempts.
It lost 0.35 points [−1.27, +0.54] at 4+. Neither
met the target. The full teacher gained 1.83 points
[0.29, 3.37] on 4+ over stopping early. The
extra lessons really did help there.

| Practice | Attempts | Late kept | Solved | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|
| Early check only | 35.09% | 0.00% | 74.77% | 58.99% | 17.68% |
| Covering random | 69.27% | 54.09% | 75.08% | 59.90% | 17.68% |
| Plan for whole set | 69.15% | 56.77% | 75.26% | 59.55% | 17.39% |
| Plan for own uncertainty | 71.31% | 57.52% | 75.35% | 59.97% | 17.34% |
| Full with early library | 100.00% | 100.00% | 75.40% | 60.81% | 17.68% |

* With direct matching the estimated 12.29%
  improvement in KL fell to 5.44%. Excess loss
  at 4+ was 0.84% against 0.95% random. The
  last random continuation raised the attempt
  bill from 69.06% to 69.27% and left excess
  loss at 4+ at 0.95%. Targeting own uncertainty
  used more attempts and reduced KL by just
  2.31% compared with that same control.
* Random ranged from 74.82% to 75.40% overall
  and 59.27% to 60.81% at 4+. Intervals pair
  by generating program after averaging over
  the random continuations. Recomputed the
  plan and checked saved prices against the
  public learner on every deployment request.
  Independently regraded all deployments.
  Replayed practice, so **no wall time claim**.
  The early-only library differs from learning
  functions on all successful searches.
* Registration `ee40f571`. See `d28iz-frozen.json`,
  `d28iz-fits.json`, `d28iz-deploy.json`,
  `d28iz-results.json`, `launch/d28izplan.py`,
  `launch/d28izgrid.py`, `launch/d28izscore.py`,
  `d28iz.log` and `d28izscore.log`.
  2026-12-29 Pacific.

## Before using the early learner to predict an expensive lesson

Can the learner itself supply a cheap version
of a late discovery? Instead of scaling up the
observed labels, scale up only **what the
learner failed to predict**. This follows the
idea of adjusting for predictor quality in
[PPI++](https://arxiv.org/abs/2311.01453).
The sampling and objective here differ.
This first check asks whether the expensive
part of a policy update is predictable at all.

* Return to the [same training-only teacher](#before-fitting-with-randomly-continued-searches)
  and earlier definition of an unfinished
  search. After the early check learn 96
  functions and fit PCG on the early successes
  alone. Freeze that student. For every
  unfinished practice request let it search
  from scratch for 2k or 10k attempts. Compare
  a fixed-price search with the same library
  at 10k. Use the same shown examples as the
  original search. Grade all new proposals
  and check by independent replay. Compare
  verified and all submitted paths as predictions.
  No late observations teach the student.
* For each unfinished request write Y for
  the full teacher's verified action counts
  in the early library, zero on failure.
  Write U for the student's counts from its
  own program. At fixed prices p and standardized
  request x from the early learner, use the
  outer product of x with (Y − sum(Y)p) as the log likelihood gradient.
  Apply the same linear operation to U. Also
  measure raw action counts. Exclude reads
  as in the ordinary policy.
* Call these two contributions g and h. With
  independent 50% continuation indicators S,
  estimate each by λh + 2S(g − λh). For fixed
  λ this has mean g. The expected squared
  error on their sum is the sum of squared
  residual norms. Compare λ = 0, λ = 1,
  the best pooled coefficient in [0,1] as
  a diagnostic and a coefficient learned
  on continued examples from the other half
  of the practice sources. Evaluate that
  last estimator on repeated complementary
  draws, keeping each source together for
  estimating the coefficient. Check exact
  cancellation on complements at fixed λ
  and compare to permuting predictions among
  requests. No claim of minimum variance
  or independence between overlapping folds.
* Report pending solve rates, agreement in
  actions, variance reduction, actual attempts
  and total estimated error on gradients.
  Expect the verified 10k student to save at
  least 15% of gradient variance over inverse
  weighting, improve over shuffling and save
  more variance than the additional share
  of continuation attempts it spends. To try
  fitting, also require at least 10% lower
  realized squared error with estimated λ
  over inverse weighting. Then compare the
  student alone, ordinary partially observed
  learning and spending the attempts on more
  teacher continuations. First check gradients,
  no deployment cost or solve claim. No tune,
  dev or locked test. Prefix `d28ox`.
  2026-12-30 Pacific.

## The early learner solves more unfinished requests but predicts little of the update

![Comparing continued searches with forecasts from a first learner](../reports/learning-value-20261221/predicting-late-search-updates.png)

**Try letting the learner finish practice.**
At 10k attempts the learner solved 26.80%
of the unfinished requests. Continuing the
original search solved 24.49%. The student
used 12.29% of the remaining attempts, yet
recovered only 59.77% of late successes.
Even among shared successes, its action
counts matched just 55.35% of the time.
It solved an additional 12.15% of all
unfinished requests.

| Predictor on the same pending requests | Solved | Attempts vs continuation | Gradient variance saved at best fixed weight | Squared error saved with fitted weight |
|---|---:|---:|---:|---:|
| Fixed prices, early library, 10k | 1.20% | 15.69% | 2.04% | 0.28% |
| Early learner, 2k | 16.48% | 2.78% | 9.18% | 8.16% |
| Early learner, 10k | 26.80% | 12.29% | 11.38% | 10.00% |

* **Stop the gradient estimator here.**
  At 10k the fitted weight averaged 34.40%.
  The realized saving just reached the 10%
  criterion but the best fixed reduction
  missed both 15% and the share of attempts
  spent. With random reassignment of verified
  predictions the best fixed saving was 0.04%.
  Including all submissions gave 6.08%.
  Applying verified predictions with no
  shrinkage increased variance by 31.24%.
  For raw action counts, verification gave
  14.66% best fixed savings and 13.90% fitted.
* Expected attempts at 50% continuation rose
  from 67.55% to 75.52% of full practice
  with the 10k predictor. This leaves out the
  extra fit and verification. No time or
  deployment claim. All values pool the
  practice complements, which overlap.
  The gradient uses the early feature scale
  and probabilities throughout. Summed
  squared error over complementary random
  draws, without averaging each pair first.
* Checked programs with independent regrading,
  early fit reconstruction, the gradient
  calculation with explicit matrices and
  cancellation at fixed weights. No tune,
  dev or locked test. Registration `4099d1d3`.
  Under `checkpoints/learning-value-20261221/`
  see `d28ox.log`, `d28ox-proxy.json`,
  `d28oxscore.log`, `d28ox-results.json`,
  `launch/d28oxgrid.py`, `launch/d28oxstats.py`,
  `launch/d28oxscore.py`, `launch/d28iwfit.py`
  and `launch/d28iwarchive.py`. 2026-12-30
  Pacific.

## Before handing unfinished searches to the first learner

**Use the first discoveries to change the
next computation.** Spend the forward prefix
and the early check as above. Keep every
verified early answer. On a request with
no final decision at that point, stop the
original search and let the student trained
on early answers start a short new search.
Use only verified answers to teach the
final policy. Unlike [switching between
groups of requests](traced-learning-before-finishing-practice.md),
this changes who works on the difficult
part of each question.

* Use the archived prefixes and student
  proposals from the preceding comparison.
  Reproduce the combined 100k practice
  baseline and the learned early-exit rule.
  Verify identical prefix outcomes and
  stopping labels between the archives.
  If needed, regenerate proposals for
  differing pending sets. Exclude every
  scoring source from all practice stages.
* Primarily keep the library learned from
  the prefix, teach with verified 10k student
  paths as found and refit PCG for 40 steps
  at regularization 16. Compare rebuilding
  the library from expanded answers. Also
  compare a 2k student, fixed prices with
  the early library at 10k, freezing at
  the prefix, and using the original late
  successes in the early vocabulary. Check
  reconstructions of learned calls and
  fitted prices. Keep one lesson per request.
* Measure the total practice attempts, practice
  solves and transfer at 100k and 200k with
  [the combined solver](../docs/GUIDE.md#learn-when-to-accept-an-early-answer).
  Audit deployments independently. Average
  both limits by source, reporting paired
  95% intervals. Predict at least 40% fewer
  practice attempts and a small transfer
  loss. Advance either 10k student or the
  2k student for live billing if it saves
  at least 35% of practice attempts, loses
  at most 0.50 points overall and 1.00 at
  4+, adds at most 0.50 points wrong, and
  exceeds the frozen prefix in solves.
  Prefer the highest overall, then 4+,
  then fewer attempts. No cost conclusion
  until both fits, searches and grades
  are billed. No tune, dev or locked test.
  Prefix `d28oy`. 2026-12-30 Pacific.

## Before separating the first stage from the full search

Can an ordinary short practice job reproduce
the early lessons without running the
longer search? A [provisional join](traced-when-to-stop-practice.md)
has the same nominal budget as the final
join of a short search. But a group of
postponed actions spanning the checkpoint
can receive a different treatment. Check
this before timing any replacement.

* From scratch run 20k with the ordinary
  10% join reserve, type probes, delays,
  caching, refinement and selective
  verification on each practice complement.
  Compare with the prefix of the combined
  100k profile. Separate a forward return
  from a join return using the recorded
  flag. Treat an unsuccessful join and
  a search that reaches the reserve without
  a program as unfinished. Preserve every
  earlier final decision including a wrong
  forward answer. Check unused budget and
  attempt differences as well as solutions.
* Verify the provisional labels using
  the independent grader. Refit the policy
  and early decision predictor on the short
  run. Compare the pending sets, every
  verified path, functions, prices and
  stopping parameters. Expect equal labels
  but differences in some work counters.
  If decisions differ, identify which check
  changes the result and use a separately
  validated implementation before billing.
  This preflight has no solve or timing
  claim. Keep dev and test closed.
  Prefix `d28oz`. 2026-12-30 Pacific.

## Ordinary short practice reproduced the prefix

**No solver change needed on these folds.**
An ordinary 20k practice run with 10% joins
reproduced the 100k teacher's first stage.
Agreement was 100% for provisional answers
and grades, final decisions at that stage,
verified paths, pending requests and attempts
per request. The earlier worry about grouped
work did not change these counters. Rebuilt
the same library and obtained identical arrays
for the action model and the stopping rule.

* Treat a joined answer as the provisional
  trial, with its own grade. Return a verified
  join, or a forward answer regardless of
  grade. A rejected join or reaching the
  forward limit without a proposal leaves
  the request open. These rules matched here.
  This is empirical agreement over these
  practice jobs. Other searches can differ. No wall time conclusion.
* Independently graded all submissions and
  checked the trial labels separately. Kept
  dev and test closed. Reference for the
  first fit is the frozen `d28oy` archive
  against the combined `d28ni` teacher.
  Registration `ded56e2a`. Under
  `checkpoints/learning-value-20261221/`
  see `d28oz.log`, `d28oz-cells.log`,
  `d28oz-results.json`, `launch/d28ozgrid.py`,
  `launch/d28ozcell.sh`, `launch/d28oyfix.py`
  and `launch/d28iwarchive.py`.
  2026-12-30 Pacific.

## Rebuilding after a short student search preserves more of the solve rate

![Letting the learner complete and then recode its own practice](../reports/learning-value-20261221/letting-the-learner-finish-practice.png)

**Time the rebuild.** Starting the student
on just the unfinished requests, then
rebuilding from all verified programs,
used 43.07% of ordinary practice attempts.
On excluded sources this gave 77.16%
against 76.94% for full practice, +0.22
points [−0.57, +1.01]. At 4+ the difference
was −0.28 [−1.83, +1.28]. The intervals
allow losses. No CPU or elapsed claim.

| Practice | Verified | Attempts vs full | Transfer | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|
| Full search | 70.04% | 100.00% | 76.94% | 63.97% | 18.14% |
| Stop at first fit | 63.57% | 35.09% | 76.06% | 61.24% | 18.78% |
| Fixed prices, early library, 10k | 63.88% | 45.28% | 76.01% | 61.03% | 18.75% |
| Student, 2k | 67.92% | 36.90% | 76.08% | 61.59% | 18.75% |
| Student, 10k | 70.65% | 43.07% | 76.50% | 62.50% | 18.49% |
| Student, 10k and rebuild | 70.65% | 43.07% | 77.16% | 63.69% | 17.85% |
| Full search, early library | 70.04% | 100.00% | 76.62% | 62.99% | 18.58% |

* The primary method kept the first library.
  It lost 1.47 points at 4+ [−2.92, −0.07].
  **Rebuilding from the same solutions**
  gained 0.66 [0.12, 1.22] overall and 1.19
  [0.14, 2.28] at 4+ versus keeping it. This
  changes both available functions and the
  encoding of earlier lessons. Against just
  stopping practice the gain was 1.10 points
  [0.41, 1.79]. These are training comparisons
  with multiple alternatives.
* Transfer averages 100k and 200k attempts.
  At 100k rebuilding led 77.11% to 76.57%.
  At 200k it trailed 77.20% to 77.30%.
  The 95% intervals pair by generating program.
  Verification rates pool overlapping practice
  complements. The student improved 4+
  practice from 52.11% to 53.02%.
* The first check compared literal action order
  and stopped before deployment. The library
  sorts operands of commutative operations.
  Compared normalized expression trees after
  expanding learned calls and checked student
  programs against their actions. Verified
  unchanged early outcomes, training exclusions,
  both fits, stopping decisions and independent
  grades. Kept dev and locked test closed.
  Registration `fdb02b64`. Under
  `checkpoints/learning-value-20261221/`
  see `d28oy.log`, `d28oyfix.log`,
  `d28oy-fits.json`, `d28oy-results.json`,
  `launch/d28oygrid.py`, `launch/d28oyfix.py`,
  `launch/d28oxgrid.py`, `launch/d28nogrid.py`
  and `launch/d28nigrid.py`. 2026-12-30 Pacific.

## Before paying for a change of teacher

Does replacing work on the rest of practice
buy more solves? Charge for the intermediate
fit even though it is used only once.

* Start every job from scratch. Compare the
  original combined 100k practice and 200k
  deployment to (a) [ordinary 20k practice](#ordinary-short-practice-reproduced-the-prefix)
  and (b) the same 20k first stage followed
  by the 10k student and library rebuild.
  Keep the 96 functions, PCG, selective
  verification and early stopping labels as
  in the preceding screen. Run the student
  within the practice job and save its
  proposals. Charge every method a separate
  final fitting process. Compare the fitted
  arrays, practice decisions, student programs,
  expanded definitions and 200k deployments to
  the archived results. Regrade independently.
* Warm builds first. Rotate execution order
  over practice complements and independent
  repeats. Count training searches, all
  verification, fitting, deployment and
  grading together. Use median sums across
  folds per order for CPU and elapsed.
  Measure every method at 200k first. For
  each shorter training procedure step up
  by 25k through 300k then by 50k until one
  clock exceeds the reference. If initially
  over, step down by 25k to 100k, then halve.
  Freeze the largest measured limit fitting
  both clocks before looking at scores. Show
  individual order exceptions. Independent
  audits are outside the job.
* Expect rebuilding to beat stopping after
  the prefix despite the latter buying more
  search. Require agreement with the screen
  and either a positive paired lower 95%
  solve bound against full practice without
  a 4+ loss at covered cost, or at least
  5% savings on both clocks at 200k with
  at most 0.25 points lost overall, 1.25
  at 4+ and 0.50 added wrong. Compare with
  the affordable early stop too before any
  dev proposal. Differences pair by source.
  Report the 4+ uncertainty even for a cost
  win. Repeat close timings before relying
  on a threshold. No tune, dev or locked
  test. Prefix `d28pa`. 2026-12-30 Pacific.

## Before using the same intermediate learner on both machines

Which part of the learner do we need while
it is still teaching itself? A verified answer
can be generated by a quick estimate, then
become a lesson for a richer learner. Try
the [typed list update](search-learning-across-machines.md#before-changing-the-teacher-on-typed-lists)
instead of fitting the full solver twice.
Unlike [disabling invented calls](traced-inventing-small-functions.md#before-disabling-inventions-while-the-student-teaches),
this removes the cost of learning them in
the first place. Training the final solver
still includes invention.

* Use the same 20k prefix, verified solutions
  and pending requests as the previous stack
  experiment. Fit the common action moments
  estimator on the original vocabulary and
  the stack learner's normal features. Use
  its standard regularization and rounding.
  Compare learning only frequencies and the
  original PCG optimizer on the same primitive
  actions. Give each 10k attempts on pending
  requests. No intermediate inventions. All
  final learners rebuild from verified
  practice including the new solutions.
* Compare the full 100k teacher, stopping
  after 20k, and the 10k student with a
  learned library. Reuse their audited rows.
  Measure practice recovery and execution
  costs and evaluate the same combined
  solver on excluded sources. Average 100k
  and 200k search, with paired intervals
  by source. Recheck grades, programs,
  exclusion, prices and early decisions.
* Expect the simpler learner to finish
  fewer practice requests than the original
  student, but retain most of the transfer.
  Advance the common estimator if within
  0.25 points overall and 0.50 at 4+ of the
  original student, ahead of the short
  prefix, with no more than 10% additional
  student executions. Require a positive
  lower 95% bound over counts to attribute
  a separate lift to conditioning. Check
  CPU and elapsed live before any cost
  conclusion. No tune, dev or locked test.
  Prefix `d28pd`. 2026-12-30 Pacific.

## Changing teachers saves time with a loss on longer problems

![Practice and whole job costs on excluded sources](../reports/learning-value-20261221/paying-for-the-student-during-practice.png)

**The savings cleared the screen. The accuracy
gain did not.** A 20k search followed by 10k
from its own learner on unfinished requests
saved **16.98% CPU and 7.09% elapsed** on
the whole job at 200k. It solved 77.20%
against 77.30% for full practice. At 4+
it trailed by 1.12 points [−2.90, +0.58].
The point estimate passed the 1.25 point
limit. The interval allows a larger loss.

| Practice | Deployment | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Full 100k | 200k | 77.30% | 64.89% | 18.31% | budget | budget |
| Stop at 20k | 200k | 76.42% | 61.94% | 19.00% | −25.45% | −21.93% |
| Student, rebuild | 200k | 77.20% | 63.76% | 18.27% | −16.98% | −7.09% |
| Stop at 20k | 350k | 76.91% | 62.92% | 18.95% | −4.95% | −4.16% |
| Student, rebuild | 250k | **77.45%** | 64.04% | 18.12% | −10.47% | −1.37% |

* At the largest covered medians, rebuilding
  gained 0.15 points [−0.69, +0.97] against
  full practice and 0.54 [−0.15, +1.22]
  against stopping early. At 4+ the changes
  were −0.84 [−2.59, +0.85] and +1.12
  [−0.28, +2.59]. Simply buying more search
  after the early stop lost 1.97 points
  [−3.53, −0.43] at 4+ against full practice.
  Intervals pair by generating source and
  condition on these training fits.
* Rebuilding took 55.24% of full practice
  executions. Charging both fits, practice
  saved 37.71% CPU and 13.81% elapsed. The
  gains come from practice. Deployment at
  200k cost 1.48% more CPU and 1.10% more
  elapsed. A longer deployment can change
  the comparison.
* At 250k the smallest elapsed saving was
  0.45%. At 275k the median overrun was
  0.23%. The 350k early stop exceeded elapsed
  by 0.52% in one order, while 300k fit every
  order and also solved 76.91%. Other jobs ran
  on separate logical CPUs. Repeat the close
  timings before relying on the boundary.
* Reproduced the archived lessons, parameters,
  decisions, and 200k answers. After freezing
  the limits the first audit expected an
  acceptance field from the full teacher on
  the short runs. Verified their actual first
  proposal and grade instead. Rebuilt fits
  and independently graded all runs without
  redoing the timed work. Dev and test closed.
  Registration `fcf6682a`. Under
  `checkpoints/learning-value-20261221/` see
  `d28patest-preflight.json`, `d28pa-training.json`,
  `d28pa-frozen.json`, `d28pa-results.json`,
  `d28pa.log`, `d28pafix.log`, `launch/d28paentry.py`,
  `launch/d28pacell.sh`, `launch/d28papilot.py`,
  `launch/d28pagrid.py`, `launch/d28pacheck.py`,
  `launch/d28pafix.py` and `launch/d28mfcheck.py`.
  2026-12-30 Pacific.

## Before repeating the handoff with public code

Implement the same 20k practice and 10k
student as a training option. Run a fresh
comparison with ordinary combined 100k
practice. Leave the policy fit and
deployment commands unchanged.

* Require 100% agreement on practice lessons,
  including the first decisions, work counts,
  student programs and expanded actions,
  learned dictionaries, prices and stopping
  models. Verify every final answer and
  independently replay the grades. Exclude
  the same sources. Compare public answers
  with the earlier ones at all common limits.
* Pay for all searches, fits, verification
  and grading. Warm the builds, rotate job
  order, recompute practice each time. Compare
  the student at 200k, 225k, 250k and 275k
  with the 200k full reference. Include the
  short prefix at 200k and 350k. Report median
  sums by order and limits covered in every
  repeat of both comparisons. Show the old
  budgets too. Keep scores frozen. Test the
  cost screen at 200k again, requiring at
  least 5% CPU and elapsed savings on the
  median with a saving in every repeat.
* If there is agreement and this saving
  persists, test the short procedure on dev
  at a limit set by clocks alone. Do not rely
  on a gain in accuracy here. No tune, dev
  or test in this repetition. Prefix `d28pe`.
  2026-12-30 Pacific.

## A simpler intermediate learner loses useful lessons

![Changing what the temporary learner can fit](../reports/learning-value-20261221/an-intermediate-teacher-without-inventions.png)

**Keep invention during practice.** Applying
[the common ridge update](search-learning-across-machines.md#a-short-student-restart-loses-on-typed-lists)
to the original operations recovered 23.66%
of unfinished practice. It lost 0.71 points
[−1.33, −0.10] on later requests against
the student with a library, and 1.40
[−2.89, 0.00] at 4+. It also ran 4.59%
more operations in the student. It missed
the screen for timing.

| Learner during the restart | Recovered | Solved later | 4+ | Wrong |
|---|---:|---:|---:|---:|
| No restart | 0.00% | 76.06% | 61.24% | 18.78% |
| Action frequency | 3.87% | 76.16% | 61.94% | 18.68% |
| Ridge on question features | 23.66% | 76.45% | 62.29% | 18.53% |
| PCG on original operations | 24.86% | 76.50% | 62.22% | 18.46% |
| PCG and learned functions | 26.80% | 77.16% | 63.69% | 17.85% |
| Original full practice | 24.49% | 76.94% | 63.97% | 18.14% |

* PCG fits the conditional price model by
  preconditioned conjugate gradients. On
  the same original vocabulary PCG and
  ridge were close, +0.05 points for PCG
  [−0.48, +0.58]. Ridge improved on counts
  by 0.29 [−0.43, +1.01]. Only a small
  fraction of the difference in practice
  recovery showed up in later solves.
* Adding functions during the PCG fit gained
  **0.66 points [+0.05, +1.29]** overall,
  1.47 [+0.07, +2.97] on 4+, and reduced
  wrong answers by 0.61 [−1.22, −0.02].
  This includes learning different prices
  for original actions. [Fixing those prices](traced-inventing-small-functions.md#earlier-inventions-change-which-lessons-survive)
  gave a less certain overall result on the
  same training sources. These are related
  comparisons, with no independent replication.
* Every final solver rebuilt the library and
  used the same fit and search procedure.
  Averages use 100k and 200k, with 95%
  intervals by source. Replayed programs
  and grades, checked prices, stopping,
  excluded sources and archived controls.
  Full practice recovery comes from [the
  earlier comparison](#the-early-learner-solves-more-unfinished-requests-but-predicts-little-of-the-update).
  No time, tune, dev or test claim.
  Registration `c21dfa6f`. See
  `checkpoints/learning-value-20261221/` for
  `d28pd.log`, `d28pd-fits.json`,
  `d28pd-results.json`, `d28oy-results.json`,
  `launch/d28pdgrid.py`, `launch/d28oyfix.py`,
  `launch/d28oxgrid.py` and `launch/d28nigrid.py`.
  2026-12-30 Pacific.

## Public student practice reproduced the lessons and saved time

![Timing the public practice command](../reports/learning-value-20261221/repeating-student-practice-with-public-commands.png)

**At equal deployment the [public commands](../docs/GUIDE.md#let-a-student-finish-practice)
saved 16.66% CPU and 5.25% elapsed.** This
passed the 5% test on the same excluded
training sources. Savings held in every
order. Reproduced 100% of practice decisions,
expanded actions, learned definitions,
fitted parameters and answers. Independently
checked the grades and source separation.

| Public practice | Search | Solved | 4+ | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Full | 200k | 77.30% | 64.89% | budget | budget |
| Early stop | 200k | 76.42% | 61.94% | −26.42% | −21.77% |
| Early stop | 350k | 76.91% | 62.92% | −10.32% | −7.72% |
| Student | 200k | 77.20% | 63.76% | −16.66% | −5.25% |
| Student | 225k | 77.30% | 63.90% | −15.28% | −4.31% |
| Student | 250k | 77.45% | 64.04% | −18.29% | −6.79% |
| Student | 275k | 77.40% | 64.04% | −14.29% | −3.25% |

* At 200k the savings against the old
  reference were 15.98% CPU and 5.76%
  elapsed. Practice with both fits saved
  35.61% CPU and 10.64% elapsed against
  contemporary full practice.
* **250k** fit in every order of both
  experiments. 275k fit in this repetition,
  with +0.10 points [−0.73, +0.93] overall
  and −0.84 [−2.63, +0.87] on 4+. It missed
  the elapsed budget in the prototype. The
  early stop at 350k also fit only in this
  repetition when requiring every order.
* Timings vary. The 250k job even ran faster
  than 225k in the repeat. Other workloads
  on separate logical CPUs ended during the
  run. The same-limit reference and student
  were interleaved. The larger limits came
  later. Do not rely on the boundary or on a
  gain in solves. Dev and test stayed closed.
* Registration `23ba26ae`. Implementation
  `2a6df6e9`. Under
  `checkpoints/learning-value-20261221/` see
  `d28pe-training.json`, `d28pe-frozen.json`,
  `d28pe-results.json`, `d28pe-parity.json`,
  `d28pe.log`, `launch/d28pegrid.py`,
  `launch/d28pagrid.py`, `launch/d28pafix.py`,
  `launch/d28papilot.py` and `launch/d28lpfit.py`.
  2026-12-30 Pacific.

## Before paying for the public handoff on reused dev

Do the practice savings survive a different
ratio of training to deployment? Compare the
[combined solver](../docs/GUIDE.md#learn-when-to-accept-an-early-answer)
with full practice and 175k deployment to
[the public handoff](../docs/GUIDE.md#let-a-student-finish-practice)
and to stopping after 20k practice. Also
repeat the ordinary 100k practice and 100k
deployment reference. This is one frozen
comparison on reused dev.

* Keep the public 20k first search, 10k
  student, PCG, verified early decisions,
  library size 96 and fixed solver settings.
  Fit only on non-tune training with disjoint
  sources. Never update on dev responses.
  Use fresh processes and fits, cached native
  builds, rotating orders. Charge all work
  through verification. Recheck the earlier
  controls, fit, programs and grades.
* First repeat all methods at the reference
  limits, including 175k for both shorter
  methods. Then step up in 25k increments
  until each misses the current combined
  budget on at least one median clock. Above
  400k step by 50k, above 600k double. If
  needed step down from 175k to find a limit
  covered in all repeats on the tighter
  clocks. Halve below 50k. Freeze limits
  before reading scores.
* The primary budget is the simultaneous
  combined job. Also compare to the smaller
  per-clock budget among this job, current
  ordinary, the earlier public combined job
  in `d28mj` and its historical ordinary
  budget. Choose the largest measured limit
  covered by both median clocks in each
  comparison. Report the limits covered in
  every repeat as well. No accuracy selection.
* Expect savings at the same deployment
  limit with a possible loss on 4+. To
  recommend replacing full practice for
  accuracy require a positive lower 95%
  bound against combined, no loss at 4+ and
  at most 0.50 points more wrong. To call
  it a cheaper alternative require at least
  5% savings on both clocks at 175k and a
  saving in every repeat, with losses at
  most 0.25 points overall, 1.25 at 4+ and
  at most 0.50 extra wrong. Report all
  paired intervals by source and separate
  risks to longer problems. Require the
  accuracy test to hold at the every-repeat
  limit for a robust gain. Keep the locked
  test closed. Prefix `d28pi`. 2026-12-30
  Pacific.

## Full practice still leads on reused dev

![Time and solve rate on dev with less practice](../reports/learning-value-20261221/shorter-practice-on-traced-dev.png)

**Keep [full practice](../docs/GUIDE.md#learn-when-to-accept-an-early-answer).**
The [student](../docs/GUIDE.md#let-a-student-finish-practice)
saved 16.36% CPU and 6.79% elapsed at the
same deployment limit. The 0.50 point loss
exceeded the 0.25 point tolerance. Spending
the savings on search did not recover it.
The uncertainty still allows a gain.

| Practice | Search | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Full 100k | 175k | **67.83%** | **43.67%** | 20.67% | budget | budget |
| Stop at 20k | 175k | 66.50% | 41.33% | 21.67% | −24.50% | −21.54% |
| Student after 20k | 175k | 67.33% | 43.33% | 20.67% | −16.36% | −6.79% |
| Stop at 20k | 300k | 67.17% | 43.00% | 22.50% | −2.32% | −2.96% |
| Student after 20k | 200k | 67.33% | 43.33% | 21.00% | −11.37% | −1.86% |

* At the same limit the student changed solves
  by −0.50 points [−2.10, +1.04], 4+ by −0.33
  [−2.76, +2.05] and wrong answers by 0.00
  [−1.66, +1.66]. Practice including both
  fits saved 38.73% CPU and 16.47% elapsed.
* Both largest affordable limits fit every
  contemporary repeat. At 200k the student
  changed solves by −0.50 [−2.04, +1.00],
  4+ by −0.33 [−2.54, +1.83] and wrong by
  +0.33 [−1.27, +1.96]. At 300k stopping
  early gave −0.67 [−1.92, +0.51], −0.67
  [−2.65, +1.10] and +1.83 [+0.33, +3.43].
  Student vs stopping early was +0.17
  [−1.34, +1.65] overall and −1.50
  [−3.18, +0.17] wrong. Intervals are paired
  95% by source and do not cover choosing
  research directions on a reused dev set.
* **Timing varied across studies.** Full
  practice and 175k saved 3.53% CPU and
  2.39% elapsed vs ordinary 100k in this
  run (65.83% solved, 19.33% wrong). One
  repeat exceeded ordinary elapsed by 0.44%.
  Against the tighter [historical budget](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
  the full job ran 10.21% and 10.85% over.
  Other experiments used separate cores
  for part of this study. Treat comparisons
  to history with caution.
* Under those tighter clocks student 150k
  saved 15.30% CPU and 2.81% elapsed and fit
  every order, with 67.33% solved, 43.33%
  on 4+ and 20.00% wrong. Its +1.50 points
  vs ordinary [−0.48, +3.53] remains unclear.
  Stopping early fit 225k on medians (66.83%,
  42.33%, 22.50%) and 200k in every order
  (66.67%, 42.00%, 22.17%).
* Reproduced both references, rebuilt fits
  and checked practice, decisions, source
  separation, repeated programs, cost and
  independent grades. Timings include
  verification and use cached builds.
  Limits frozen before scoring. No locked
  test. Registration `aa2d6568`. In
  `checkpoints/learning-value-20261221/`
  see `d28pi-training.json`, `d28pi-frozen.json`,
  `d28pi-results.json`, `d28pi.log`,
  `d28picheck.log`, `d28mj-results.json`,
  `launch/d28pigrid.py`, `launch/d28picheck.py`,
  `launch/d28pegrid.py` and `launch/d28pafix.py`.
  2026-12-30 Pacific.
