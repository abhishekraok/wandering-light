# What can a wrong answer teach?

## Before attributing discoveries to mistakes, 2026-12-26 Pacific

An apparently successful program may fail on new
examples. Its reusable parts may nevertheless be
valuable. [Correcting the answers](traced-learning-from-corrections.md)
changes future search, so it cannot tell us what the
failed programs themselves contributed. Use the
[fixed practice trajectories](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
on which training never calls any new functions.
Use grades **after practice** to separate the evidence.
This experiment asks where the benefit comes from.
It needs a grader for attribution.

* Start with all three practice orders on the training
  source folds. Use only the same 25k ungraded
  submissions for each complement. Freshly replay
  grades against the training pairs. Use every
  submission, correct or mistaken, to set primitive
  prices. Keep the same training order, update rule,
  capacity, selection criterion and maximum library
  size. Change only which paths can vote for new
  functions and contribute to their price estimates.
  Recompute and verify the original full and no-library
  models.
* Contrast candidates drawn from errors, correct
  submissions, all submissions and none. Compare
  errors to an equal-size random subset of correct
  paths, sampled without replacement by practice
  seed and restored to arrival order. Keep raw vote
  totals, no upweighting. A smaller subset may afford
  fewer functions and make those functions more
  expensive. Measure the share of slots filled and
  use on correct deployment paths.
* Use the same 100k deployment, own discovered rules
  and costs, grading each program independently.
  Pair by generating source with practice orders
  together. Check solve rate, 4+, wrong answers and
  deployment clocks. No new training-efficiency
  claim. Count use of a function learned from errors
  separately from net solve benefit.
* Predict errors alone contribute **at least a quarter**
  of the previously measured gain from inventions.
  Require a positive paired 95% lower bound and higher
  4+ vs no library to say they teach useful code.
  Adding errors to all correct paths is a separate
  test of marginal value. Compare against the matched
  correct subset before crediting errors specifically.
  Only if a split improves on the full library with
  a positive paired lower bound and no 4+ loss, try
  approximating that distinction using visible
  examples alone. No dev or locked test. Prefix `mf`
  under `checkpoints/learning-value-20261221/`.

## Correct solutions supply most of the useful code

![Teaching functions from different subsets of practice programs](../reports/learning-value-20261221/what-mistakes-teach.png)

**Keep using all submissions when grades are unavailable.**
On the excluded training sources, functions from correct
solutions alone raise solve rate by 1.23 points [0.61, 1.87].
Adding the mistakes changes this by −0.02 [−0.27, +0.24].
The learner does not need to identify its mistakes to
get the benefit. This conclusion concerns **which programs
teach functions**. Every learner still uses mistakes when
learning primitive prices.

| Evidence for new functions | Solve | 4+ | Wrong | Library filled | Correct paths with calls | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 73.79% | 58.29% | 19.14% | 0.00% | 0.00% | 102.34 | 14.22 |
| All submissions | 75.01% | 59.97% | 17.96% | 100.00% | 38.46% | 100.22 | 14.00 |
| Correct | 75.03% | 60.07% | 17.76% | 100.00% | 36.83% | 100.00 | 13.95 |
| Mistakes | 73.81% | 58.29% | 19.16% | 12.15% | 3.87% | 101.35 | 14.06 |
| Equal volume of correct | 73.96% | 58.61% | 18.96% | 17.01% | 6.06% | 101.58 | 14.06 |

* Mistakes made up 21.47% of submissions, averaging
  the practice folds and orders. They yielded **1.33%**
  of the full gain, +0.02 points [−0.24, +0.27] vs
  none and zero change on 4+. They recovered 9.72%
  of the functions from the full library. Correct
  submissions recovered 84.14%.
* Evidence volume matters. At equal volume the change
  for mistakes vs correct is −0.15 [−0.41, +0.12].
  Both produce few recurring functions worth their
  definition cost. We cannot infer that an individual
  mistake is less useful.
* The 25k practice stream had no access to new
  functions while searching. Grading the saved
  submissions afterwards provided labels for this
  diagnostic. All still fit their shown examples.
  At 100k deployment the full and no-library controls
  reproduce the earlier programs and attempts.
  Times cover deployment and grading only, with no
  efficiency claim for splitting the evidence.

Every deployment regraded independently. Intervals pair
generating sources with orders together. No dev or locked
test. See `launch/mistakefit.py`, `launch/mfgrid.py`,
`parts-of-mistakes.log`, `mf-results.json`, `mf??.json`
and `audit-mf*.json` under `checkpoints/learning-value-20261221/`.
2026-12-26 Pacific.

## Can a rejected answer still teach a useful search strategy?

Before changing the evidence for **primitive prices**,
2026-12-26 Pacific. A program can compute the wrong
answer and still have identified relevant operations.
Recognizing the kind of computation required is easier
than learning a reusable function. If the ability to
price operations can benefit even from mistakes, the
value of filtering self-generated data may depend on
what it is used to learn.

1. Use exactly the practice histories above. Regrade
   all submitted programs, including failures, on the
   training complements after the original searches.
   Keep the shown request and primitive path for
   learning. The new fits see their assigned subset
   but no hidden examples or solutions. All models
   start empty. Keep the order in every subset.
2. First turn off the library. Compare a predictor
   trained **only on incorrect submissions** to
   starting all prices equal, training on the same
   volume of correct submissions as in the previous
   experiment, training on all correct submissions,
   and using everything. Keep the same independent
   backward rules in every deployment. Measure whether
   a **global frequency prior** on errors suffices
   without predicting prices from the request. Include
   that control on matched correct submissions too.
3. For the marginal question, filter out the mistakes
   only for prices, only for inventions, for both or
   for neither. Use the same learner on the actual
   observations for each component, including the
   usual normalization and smoothing. For primitive
   prices this changes the normalization used by
   learned functions as well. Compare filtering both
   with a uniform random subset of the same size,
   shuffled independently of grades.
4. Deploy at 100k on the same excluded generators with
   the same three orders, independently regrade, pair
   by source and verify the unchanged decisions and
   work against the previous trials. Report wrong
   answers, 4+, paired 95% intervals and both clocks
   for deployment. Using grades to split the answers
   is a diagnostic. No efficiency claim follows from
   these fits alone.

Predict the mistakes alone teach at least one point
of solve over uniform and benefit 4+, even though
they contributed little to the library. Require a
positive paired lower bound. Check for a specific
contribution from conditioning on the request only
if it beats the frequency control by half a point
with the same interval and 4+ checks. For a filtering
benefit require a gain of at least half a point over
all and random, a positive lower bound over all, and
positive 4+. In that case ask whether the learner can
identify bad training data on its own. Otherwise
keep the simpler unfiltered update. No tune, dev or
locked test. Evidence prefix `mp` in the same directory.
