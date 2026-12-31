# Can a solver repair its own action forecasts while serving requests?

## Before adjusting forecasts with live calls

[Counting earlier answers](learning-names-from-its-own-solutions.md#native-frequencies-improve-python-search-without-buying-more-tests)
helps an anonymous policy. Return to the ordinary
named stack solver. Its offline fit should already
anticipate many common operations. An unexpected
use is stronger evidence for change than a use the
forecaster saw coming. Unlike [conditioning on
the current search surviving](traced-pricing-remaining-work.md),
correct the distribution for future requests. No
new tests, graded examples or intermediate fits.

* Start with the ordinary verified 100k practice
  policy including the learned library, early exits,
  compiler, extra questions and affine proposal.
  Use each excluded training source once, with
  the same source-grouped blocks as the
  [online translation experiment](learning-names-from-its-own-solutions.md#before-learning-from-ungraded-stack-solutions).
  Keep limits of 10k and 175k independent. No
  grading or new requests visible during updates.
* After each submitted answer count the priced
  calls in its path, including repetitions. Omit
  input reads and actions without a model entry.
  For a path with n counted calls add n times the
  original forecast for its request to the expected
  counts. For earlier observed counts C and expected
  counts E, multiply the ordinary forecast for
  each operation by (1 + C) / (1 + E), then
  renormalize before rounding. Apply the same
  adjustment to any subquery. Reset all counts at
  the block boundary. Keep no old programs.
* Compare to ordinary prices and to using n
  times the request-independent training prior
  for E. Include mixing half the log correction
  into the original forecast. Also start with
  equal odds on the original and corrected
  policies, updating the odds after each answer
  by the ratio of probabilities assigned to
  its calls before the answer, treating them as
  independent for this update. Use these odds to
  average probabilities on the next request.
  This measures which policy predicts the path
  the learner itself found. It does not measure
  how likely the answer is to be correct.
* Expect the full correction to gain 0.5 points
  at 175k with a positive stream-paired 95%
  lower bound, no loss at 4+, at most 0.5 points
  more wrong and at most 2% more executions.
  Check 10k and the first and second halves.
  Require the same of alternatives to advance
  to whole-job timing. Credit the conditioning
  or weighting only if the paired lower bound
  is positive against its removal. Check every
  update, price, submission and baseline against
  frozen evidence. No dev or locked test.
  Prefix `d28vm`, 2026-12-30 Pacific.

## Better prediction of submitted calls with no clear gain in solves

![Corrections change future answers on excluded sources](../reports/learning-value-20261221/calibrating-from-submissions.png)

**Keep the existing named solver.** At 175k
the gain from the full correction was 0.29
points [−0.36, 1.01]. Half the correction
gained 0.34 [−0.24, 1.00] with 1.21% fewer
executions. Using the training prior instead
gained 0.44 [−0.23, 1.16] but spent 2.57%
more executions. No rule met the bar for
a timed comparison.

| Update after each answer | Solve 10k | Solve 175k | 4+ at 175k | Wrong at 175k | Executions vs frozen at 175k |
|---|---:|---:|---:|---:|---:|
| Frozen | 73.16% | 77.20% | 64.61% | 18.27% | 100.00% |
| Observed vs forecast | 73.26% | 77.50% | 64.61% | 17.78% | 101.29% |
| Observed vs prior | 73.16% | 77.64% | 64.75% | 17.78% | 102.57% |
| Half the log correction | 73.45% | 77.55% | 64.75% | 17.83% | 98.79% |
| Mixture by predictive odds | 73.11% | 77.35% | 64.19% | 18.07% | 100.09% |

* For each priced call in the full learner's
  submissions compare the unrounded probability
  under its corrected and original distributions
  before seeing the answer. The geometric mean
  rose 5.28% at 175k, but the learner helped
  choose those calls. It returned the same
  programs as frozen on 86.60% including joint
  abstentions. Wrong answers fell 0.49 points
  [−1.45, 0.30].
* At 175k the first half of each stream gained
  1.17 points [0.51, 1.83] and the second
  changed by −0.58 [−1.56, 0.43].
  The order was packed by source size. Early
  and late requests can differ in how often
  a generating program reappears. A first
  step is to separate this from the effect
  of ever longer histories.
* All price updates, including subqueries,
  were checked from the frozen submissions.
  Replayed grades and matched the earlier
  baseline at both limits. Intervals pair
  whole streams. No whole-job charge, dev
  or locked test. Registration `a4edb611`,
  2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vm-frozen.json` and `d28vm-results.json`.
Under `launch/` see `d28vmgrid.py` and
`d28vmscore.py`.

## Before shortening memory and separating repeats

An update that learns useful context should
work when nearby requests share computations.
A general improvement to the learner should
also transfer to the first request from
another source. Prediction of calls is easy
to mistake for either if the learner picked
the calls it measures itself on.

* Use the same blocked excluded training
  streams at 175k. Compare the original
  order and a uniform shuffle of each block
  with seed 436318. This preserves the
  population, charge and pairing, disrupting
  local runs of a source. Treat the original
  order as exploratory. Expose no source
  identities during learning.
* Compare the original full correction,
  retaining half of all earlier counts per
  request before adding the next evidence,
  and remembering only the immediately
  preceding request. Leave the unit of
  smoothing intact. Include the half-strength
  log correction with the same decay as
  well as frozen prices. Each solver uses
  its own submissions. Check full and frozen
  against the earlier study. Repeat grading
  and price verification after freezing.
* Report solves, wrong answers and executions,
  separating each source's first request
  from later occurrences. For an independent
  prediction check use only the frozen
  solver's path as both the source of updates
  and target of prediction. Compare the
  geometric mean probability of its calls
  before each submission. No grades enter
  updates or predictive scores.
* Predict that halving older counts every
  step will gain at least 0.5 points over
  keeping all evidence on the original
  order and that its advantage will shrink
  on shuffled requests. Require positive
  block-paired 95% lower bounds over both
  full memory and frozen prices on the
  shuffle, no loss at 4+ or on first requests,
  at most 0.5 points more wrong and no more
  than 2% extra executions vs frozen to
  advance a method as general. If gains
  concentrate on repeat encounters, keep
  that distinction in future work. No
  timing, dev or locked test. Prefix
  `d28vn`, 2026-12-30 Pacific.

## Short memory helps on repeats and loses the effect after shuffling

![Compare local history with independently predicted calls](../reports/learning-value-20261221/recent-calls-and-repeated-sources.png)

**The benefit is local to related work.**
At 175k, halving old counts after every
request gained 1.72 points [0.79, 2.60] on
another question from the same source,
−0.07 [−0.38, 0.22] on a source's first
request and 0.44 [0.00, 0.93] overall.
The gain over full history was only 0.15
[−0.53, 0.74]. Shuffling erased the gain
over frozen, 0.00 [−0.47, 0.44].

| Update | First | Later | All | Shuffled | 4+ shuffled | Wrong shuffled | Executions shuffled vs frozen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 77.99% | 75.22% | 77.20% | 77.20% | 64.61% | 18.27% | 100.00% |
| Keep all | 77.85% | 76.59% | 77.50% | 77.20% | 63.48% | 18.17% | 99.85% |
| Halve old counts | 77.92% | 76.94% | 77.64% | 77.20% | 64.19% | 18.36% | 99.45% |
| Keep the last request | 77.99% | 76.08% | 77.45% | 77.01% | 64.04% | 18.46% | 99.84% |
| Halve counts and effect | 77.85% | 75.90% | 77.30% | 77.01% | 64.04% | 18.51% | 100.28% |

* First and later split the original order
  by whether any earlier request came from
  that generating program. Source labels
  enter only the experiment design and
  analysis. Related requests can share
  [the input table itself](traced-reusing-answers.md#previous-solutions-occur-inside-later-answers).
  The original order is exploratory.
* On calls chosen by the frozen solver,
  full history **lost 1.55%** in geometric
  mean predictive probability in each order,
  despite gaining 5.28% when predicting its
  own choices. Halving counts gained 4.38%
  in the original order, including 17.54%
  on later visits. Shuffled, it lost 0.37%.
  For future updates, measure on an
  independent stream of decisions too.
* Verified all charges, predictions, outcomes
  and the previous baseline and full-history
  paths. Both orders use the same whole
  blocks for paired intervals. Shuffling
  changes which request counts as first.
  No timing, dev or locked test. Registration
  `a209f2d0`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vn-frozen.json` and `d28vn-results.json`.
Under `launch/` see `d28vngrid.py` and
`d28vnscore.py`.
