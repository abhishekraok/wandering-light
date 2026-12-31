# Can one small update per answer teach a general search policy?

## Before learning a correction per request

A small memory of recent solutions can be
[self-confirming](learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling).
[Translating advice](learning-to-use-a-foreign-policy.md#consistent-random-rankings-compete-with-learned-rankings)
makes credit assignment depend on decisions that
the learner itself made. Simplify to learning
directly from the surprise of each submitted
call. Use a real-valued key for the request,
avoiding a dictionary of probabilities entirely.

[Schlag, Irie and Schmidhuber](https://proceedings.mlr.press/v139/schlag21a.html)
used a delta rule to correct a stored mapping
in a fast weight memory. Here use a log loss
on action choices, with a fixed rate, no outer
network and no computation retained between
requests beyond moments, counts and a matrix.

* Use exactly the [same online streams](learning-from-search-with-random-features.md#before-removing-the-donor-entirely)
  on stack and Python. Each request has the
  same centered and standardized unit vector
  x of anonymous relations, with no projection.
  Zero history gives a zero vector. Start with
  W zero. Initialize action counts at one
  vocabulary's worth of evidence allocated by
  the starting price probabilities.
* Forecast by adding xW to the log counts
  and normalizing. Transfer the log change
  relative to the initial probabilities as
  before. After submitting, if a path contains
  priced calls, let y be their normalized
  histogram and p the distribution predicted
  before search. Add twice the outer product
  of x and y − p to W. Increment counts by
  the actual calls. Update the moments for
  every request. Do this within independent
  blocks and limits using only prior submissions.
* Compare to fixed, counts, omitting W from
  p in the update, only adding y, keeping
  the initial prior in the read and write
  instead of learning counts, and changing
  the rate to one or four. Also scramble
  feature coordinates independently at each
  request with seed 4491. Repeat prediction
  on the frozen solver's choices. Reconstruct
  every price from scratch, replay answers,
  and check fixed and count controls.
* At 10k and in Python expect at least half
  a point over counts, positive block-paired
  95% lower bounds over both counts and fixed,
  no loss in longer programs, at most 0.5 more
  points wrong and no growth in executions
  relative to fixed. Check 100k, early and
  late. Credit feedback only with a gain
  over using the current counts for p and
  over omitting the subtraction. Require
  positive lift in probability on independent
  calls over counts as a cross-check. Test
  the simpler rules on the same terms.
  This screen omits learning time. No tune,
  dev or locked test. Prefix `d28vt`,
  2026-12-30 Pacific.

## Before changing how the solver finds practice programs

The small step helped short stack search but
also increased wrong answers. During practice
the [ordinary learner](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
already checks its submissions. Can updating
from checked paths improve what it discovers
and later teaches a frozen policy?

* Use the full mining part of training for a
  screen on training tune. Use the original
  100k procedure with type probes, early
  proposals, verification, selective checks
  and compilation of loops. No second attempt.
  Within practice use the same shuffled blocks
  as the previous experiment. Each worker
  learns from its own block, starting afresh,
  and submits each request before receiving
  feedback. Restore the original task order
  before fitting any deployment model. No
  identifiers or source labels in a predictor.
* Set the delta learning rate to one. Use
  the normalized anonymous relations, keeping
  moments for every request. Primary rule adds
  a count and weight update only on a correct
  final submission. Include accepting every
  submitted path as an update, using only
  counts of correct paths, and keeping fixed
  prices. Also try a negative update when
  wrong. Subtract the same outer product on
  an incorrect submission without updating
  counts. Separately include doing this for
  a rejected early proposal as well. Updates
  use the original forecast before the search.
  Keep the earlier independent solver without
  the block schedule as a cost control.
* Fit the usual 96 functions, PCG policy and
  early stopping predictor from verified
  paths and early labels in every arm. Only
  the practice policy changes. Deploy frozen
  at 175k on tune, with the compiler, early
  exits, indexed and affine proposals. Check
  the baseline against the public procedure.
  Replay verification, updates, learned weights,
  deployment proposals and grades. Measure
  process CPU and elapsed over the whole job,
  including the update, practice, final fit
  and deployment. Keep the original solver
  build warm. No decision on time from a
  single comparison.
* Expect checked updates to outperform
  ignoring verification by at least half a
  point on practice, improve frozen tune
  solves by half a point over ordinary
  practice with no loss at 4+, and add at
  most 0.5 points wrong. Require the latter
  three conditions with at most 5% extra
  CPU and 10% extra elapsed to advance any
  method to paired excluded-source trials.
  Also advance a method preserving solves
  and 4+ while saving 10% on both clocks.
  If block execution alone exceeds the time
  margin, distinguish that cost from the
  update before a scheduling decision.
  Only compare to the ordinary procedure for
  adoption. No dev or test. Prefix
  `d28vu`, 2026-12-30 Pacific.

## Small corrections help short stack search but increase wrong answers

![A direct memory update versus simple controls](../reports/learning-value-20261221/a-correction-after-each-program.png)

**The half step gets close.** It gained 1.22
points [0.05, 2.44] over fixed at 10k, 0.93
[0.05, 1.80] over counts and 3.09 [0.40, 5.63]
over fixed on longer problems. Executions fell
8.88%. But wrong answers rose 0.68 points
[−0.36, 1.64]. At 100k it gained just 0.15
[−0.81, 1.31], with a small loss on longer
problems. It trailed counting in Python.

| Update | 10k | Wrong 10k | 100k | 4+ at 100k | Executions vs fixed at 100k | Python |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 60.20% | 14.52% | 69.80% | 51.83% | 100.00% | 33.56% |
| Count | 60.50% | 14.81% | 69.26% | 51.26% | 95.59% | 35.85% |
| Correct the forecast | 61.32% | 15.83% | 69.95% | 51.69% | 98.30% | 35.64% |
| Subtract counts prediction | 61.23% | 15.88% | 69.07% | 51.26% | 103.82% | 35.96% |
| Add uses only | 60.79% | 15.78% | 69.07% | 51.26% | 103.01% | 35.90% |
| Correct a fixed prior | 60.89% | 15.54% | 69.85% | 52.11% | 101.65% | 35.43% |
| Half step | 61.42% | 15.20% | 69.95% | 51.69% | 95.69% | 35.59% |
| Double step | 61.18% | 15.93% | 69.70% | 51.69% | 99.31% | 35.74% |
| Scramble each request | 60.30% | 14.81% | 69.70% | 51.40% | 96.23% | 35.96% |

* The full step gained 1.12 points [−0.09, 2.29]
  over fixed at 10k. It learned gradually.
  The first half gained 0.78 points and the
  second 1.46. At 100k, correcting the full
  prediction beat subtracting counts alone
  by 0.88 [0.34, 1.48] and simple addition
  by 0.88 [0.21, 1.61]. In Python, it changed
  solves by −0.21 [−0.65, 0.26] over counts.
* On independent decisions from fixed search,
  the full step increased geometric mean
  probability by 42.95% at 10k, 46.24%
  at 100k and 17.76% in Python. Counts gave
  17.98%, 17.76% and 8.37% respectively.
  Replay checked the matrix update through
  a sum of past errors weighted by inner
  products. Fixed and count submissions and
  costs matched. Regraded after freezing.
* Intervals pair whole shuffled streams.
  Python allowed 256 applications. No charge
  for fitting, timing claim, tune, dev or test.
  Registration `4757344a`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28vt-frozen.json` and `d28vt-results.json`.
Under `launch/` see `d28vtgrid.py` and
`d28vtscore.py`.

## More verified practice successes fail to improve the student

![Practice and transfer on the same training split](../reports/learning-value-20261221/improving-the-teacher-versus-the-student.png)

**Keep ordinary practice.** The verified
updates gained 0.68 points [0.00, 1.32] in
practice over updating on all submissions
and 0.58 [−0.19, 1.41] over ordinary.
The student's tune score changed by
−1.72 points [−3.81, 0.00]. No variant
cleared the comparison.

| Teacher | Practice | Practice 4+ | Tune | Tune 4+ | Wrong on tune | CPU vs ordinary | Elapsed vs ordinary |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 70.04% | 52.11% | 77.32% | 69.03% | 17.87% | 100.00% | 100.00% |
| Same teachers in blocks | 70.04% | 52.11% | 77.32% | 69.03% | 17.87% | 96.98% | 104.51% |
| Count verified calls | 70.38% | 52.25% | 76.98% | 69.03% | 18.56% | 96.47% | 103.97% |
| Update on verified answers | 70.63% | 52.39% | 75.60% | 66.37% | 19.59% | 98.19% | 104.64% |
| Update on every answer | 69.95% | 51.54% | 75.60% | 67.26% | 20.27% | 97.96% | 106.16% |
| Reverse on wrong answers | 70.24% | 51.69% | 75.26% | 66.37% | 19.93% | 99.03% | 106.08% |
| Also reverse on early rejections | 70.38% | 51.69% | 75.95% | 68.14% | 18.90% | 99.80% | 106.29% |

* At 175k, the student trained with verified
  updates kept the same final program or
  joint abstention on 80.76% of requests.
  Check [what changed in the lessons and
  final fit](learning-what-makes-a-good-teacher.md).
  Training still used only correct solutions
  for the final fit in every case.
* Recovered all updates, verified early
  proposals, vocabularies, prices, stopping
  coefficients, decisions and grades. Both
  ordinary schedules matched the earlier
  public teacher and each other on the tune
  programs. Time includes the full 100k
  practice, fitting and tune job with a
  warm build. One order. Intervals pair
  blocks in practice and disjoint sources
  on tune. No dev or test. Registration
  `b8d200e0`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28vu-plan.json`, `d28vu-frozen.json`,
`d28vu-results.json`, `audit-d28vu-train.json`
and `audit-d28vu-tune.json`. Under `launch/`
see `d28vuteach.py`, `d28vucell.sh`,
`d28vugrid.py` and `d28vuscore.py`.
