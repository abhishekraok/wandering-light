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

## Rejected programs still teach useful operations

![What a price model learns from wrong answers](../reports/learning-value-20261221/useful-errors.png)

**Correct answers make better teachers, but even a
model refitted on errors alone gains 5.76 points
[4.50, 7.10] over equal prices.** On 4+ the gain
is 8.75 [6.47, 11.08]. Gains by order were 5.99,
5.55 and 5.75 overall. This measures information
in the rejected programs. Earlier successes could
help find them, and an external grader was needed
to separate them.

All rows solve fresh requests at 100k. CPU and elapsed
are seconds for deployment, with a separate process
per cell. No learned functions in the first table.

| Evidence for primitive prices | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Equal prices | 64.73% | 45.08% | 21.72% | 137.54 | 18.59 |
| Frequencies in mistakes | 69.39% | 52.06% | 20.59% | 114.71 | 15.70 |
| Mistakes | 70.50% | 53.84% | 21.03% | 119.98 | 16.44 |
| Matched correct, frequencies | 70.48% | 52.34% | 19.86% | 113.62 | 15.69 |
| Matched correct | 72.25% | 55.66% | 19.31% | 110.16 | 15.24 |
| All correct | 73.94% | 58.24% | 18.56% | 104.30 | 14.39 |
| All submissions | 73.79% | 58.29% | 19.14% | 105.53 | 14.61 |

* Learning frequencies from mistakes added 4.66
  points [3.46, 5.91]. Conditioning on the request
  gave a further 1.10 [0.40, 1.82] and 1.78 on
  4+. Mistakes supply some useful information about
  **when** to try an operation. Against an equal
  volume of correct paths, learning from mistakes
  lost 1.75 points [0.98, 2.55] and increased wrong
  submissions by 1.72 points.
* The marginal effect is different. With all the
  correct data already in hand, removing the errors
  from price learning changed solves by just +0.15
  [−0.27, 0.57] with the library off. With the
  library on, filtering both components changed
  solves by +0.23 [−0.22, 0.67] and wrong answers
  by −0.52 points. The gain over the same amount
  of random data was +0.19 [−0.29, 0.68]. No
  filtering experiment qualifies.

| Primitive prices | Functions | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| All | All | 75.01% | 59.97% | 17.96% | 100.56 | 14.00 |
| All | Correct | 75.03% | 60.07% | 17.76% | 102.81 | 14.33 |
| Correct | All | 75.22% | 60.16% | 17.65% | 98.76 | 13.70 |
| Correct | Correct | 75.24% | 60.35% | 17.44% | 101.04 | 14.09 |
| Random | Same subset | 75.04% | 60.25% | 17.80% | 102.63 | 14.29 |

Reproduced the training grades and matched example
sets. Checked the original models, work and decisions
against earlier runs and independently regraded.
See `launch/mpfit.py`, `launch/mpgrid.py`,
`mp-results.json`, `price-from-mistakes.log` and
`launch/plot-useful-errors.py`. 2026-12-26 Pacific.

## Before learning from programs refuted by visible examples alone

**Can the learner start without a single successful
program in the training signal?** Remove the two
sources of indirect help above. Keep the policy
fixed while generating data, with all prices equal.
Use no hidden tests to decide which examples teach.
The solver still gets to execute programs and see
whether they match parts of a request. Related
[work on partial solutions](traced-learning-from-partial-solutions.md)
adapted to the same question. Here the question
being answered will be new.

1. Use the same mining complements and orders. For
   each request, select a seeded random half of its
   visible examples, rounding up. Search for just
   5k with the ordinary uniform primitive solver,
   lazy evaluation, lifting, caching, discovered
   inverse rules and 10% joins. Do this independently
   on every request, with no price updates or
   invented functions. Skip requests with nothing
   left to check and charge all work.
2. A teaching program must pass the selected pairs
   under whole-program fuel and **produce a concrete
   wrong output** on at least one withheld visible
   pair. A crash alone does not qualify. Throw away
   successful programs, failures to return a program
   and the remaining cases. Refit the primitive price
   predictor from scratch on just these paths, using
   the original visible request as features. Use
   every such path, without a difficulty filter.
3. Also learn only their frequencies, shuffle paths
   between requests with the same input and output
   types on the first visible example, learn only
   from passing answers, and pool the passing and
   refuted submissions. The shuffle keeps singleton
   strata fixed. It tests how much the pairing
   beyond coarse types matters. Verify every label
   and keep the learner away from solutions, hidden
   pairs, deployment features and grades.
4. Freeze on excluded generators at 100k, independently
   regrade and pair by generator with all orders
   together. Compare to equal prices with the same
   discovered rules and to the ordinary fixed solver
   with its own prices and inverse operations. Charge
   input preparation, discovery where used, cold
   search, replay of visible examples, fit and
   deployment. Increase each fixed control to
   110k, 125k, 150k, 200k, 300k, 400k, 600k,
   800k or double further to cover both median
   total CPU and elapsed of the failure learner.
   Report variation across orders.
5. Predict at least a point over the equal-price
   control at covered cost with a positive paired
   95% lower bound and positive 4+. Require a
   gain over the other fixed solver by the same
   criteria to recommend using it in preference to
   that solver. Require half a point with a positive
   lower bound against both frequency and shuffle
   controls to claim useful information in the
   particular pairing. If the main comparison
   passes, check whether such failures are useful
   on a different machine or at the start of a
   stream without successes. No tune, dev or locked
   test. Evidence prefix `ff`. 2026-12-26 Pacific.

## Before carrying the failure rule to typed lists

On the [typed machine](search-learning-across-machines.md#transfer-at-the-middle-budget)
each operation maps over a list. A partially correct
chain matches some entries of the goal and fails
on others. Can these chains teach useful operations?
This machine makes an informative comparison even
if the stack experiment fails. There is a single
ordinary target, and an exact match finishes the job.
There are no withheld grading examples.

* Work only on the original discovery stream of
  deep-corpus-v2, using the same one request per
  root, prepared without solution information. Put
  it into a fixed random practice half and a fixed
  evaluation half by shuffling sorted IDs with
  seed 0, then halving. Check that roots do not
  overlap after the run. Keep distances and root
  identities outside the learner.
* Start at equal prices with the usual type bound.
  On each practice task select a seeded random
  half of the aligned input and output entries
  (round up). Find a first fit using 128 calls,
  then execute on the complete input. Keep only
  nonempty chains giving a concrete disagreement
  outside the selected entries and passing the
  selected entries. Never treat exceptions as
  negative labels. Use the existing type and
  anonymous relation features on the complete
  request. Freeze the [same estimator](../experiments/search_prices.py)
  and solve the other half at 1024 calls. The
  main comparison is to type-bound uniform search
  without practice. Repeat with seeds 0, 1 and 2
  for the mask and request order.
* Also try learning only frequencies from those
  failures, conditioning on requests after shuffling
  chains within each input and output type, and
  learning from only the successful chains of the
  same search. Try choosing a single random entry
  in practice as a sensitivity check. The choice
  of one entry tests whether many weakly grounded
  labels help. Keep either mask fixed between
  teachers. Compare prices, labels and full outputs
  by independent replay. Count processing, fitting,
  full checks and solving from cold processes in
  rotated order. Give the uniform solver 1280, 1536,
  2048 or double again until its median total CPU
  and elapsed cover the main comparison. Pair by
  input root with repeats together.
* Predict some information survives but the learner
  struggles to pay for practice. For a transfer claim
  require a point overall over the covering control,
  a positive paired 95% lower bound and an improvement
  for distance four or more. For a pairing claim
  use the same half-point thresholds as above.
  No held-out corpus split. Prefix `ft`.
  2026-12-26 Pacific.

## Before changing what a failure is an example of

The first complete, audited 100k deployments of
the cold stack learner are in. Its operation counts
on refuted programs reach 66.88%. Pairing those
programs with the original question gives 66.86%.
Putting them together with the visible successes
scores 70.64%, below 72.12% using those successes
alone. The fixed-price cost controls are still
running. This follow-up concerns what to learn
from the **same** demonstrations.

A failed answer may describe a different problem
precisely. [Earlier relabeling](traced-learning-from-discarded-work.md)
used intermediate values whether or not they
answered part of the question. Here every path
under study solves a known part of a real request.
Try the [hindsight idea](https://arxiv.org/abs/1707.01495)
where the evidence is strongest.

* From the cold, refuted programs, keep the labels,
  occurrence counts, order and folds fixed. First
  change their inputs to the predictor. On the
  **achieved** question, pair every input with
  the output that the program really produced.
  Omit refused executions, check serialization
  and require a concrete mismatch. Also try the
  **matched** question, including only examples
  that worked. As a control take an equally large
  seeded random subset of the original question,
  regardless of whether they matched. Never use
  a grade, deployment examples, successful programs
  or a solution key in these three fits.
* Repeat achieved and matched with the successes
  added back unchanged, preserving training order.
  Compare to the original pool and training only
  on successes. No hidden feedback in any update.
  Verify equality of priors for equal label sets.
  Use a fresh process per 100k deployment, audit
  the answers and pair by excluded generator
  across orders. Charge all additional replays
  and fits. Compare against the same paid controls
  as above where available.
* Predict the achieved question improves the original
  pairing and counts by a point. Require at least
  half a point with positive paired lower bounds
  over both and a 4+ gain to conclude that the
  association is useful. For the matched alternative
  also require an advantage over random selection.
  For combining errors with successes require half
  a point and a positive paired lower bound over
  using successes alone, with 4+ ahead, before
  investigating a paid replacement. Report it
  separately if more work buys those gains.
  No dev or locked test. Prefix `fh`. 2026-12-26 Pacific.

## A refuted program teaches frequencies but fails to pay for practice

![Refuted programs against fixed and learned controls](../reports/learning-value-20261221/refuted-by-examples.png)

**The learner can start on visible mistakes alone.
The extra computation matters.** On new requests,
66.86% solved beats equal prices at the same limit by
2.13 points [1.01, 3.27]. After giving that solver
enough search to cover the cost of practice the gain
is 0.03 [−1.06, 1.15], with −0.33 on 4+. The
ordinary hand-set solver beats both.

| Policy | Limit | Solve | Wrong | Total CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Equal prices | 100k | 64.73% | 21.72% | 136.14 | 20.34 |
| Refuted only | 100k | 66.86% | 22.57% | 166.14 | 27.19 |
| Equal prices | 200k | 66.83% | 21.92% | 205.14 | 29.35 |
| Hand-set | 400k | 72.77% | 19.58% | 206.41 | 28.88 |
| Error frequencies alone | 100k | 66.88% | 20.96% | 157.25 | 26.00 |
| Error labels shuffled within type | 100k | 66.63% | 21.24% | 169.62 | 27.63 |
| Passing visible checks | 100k | 72.12% | 19.13% | 144.66 | 24.65 |
| Passing or refuted | 100k | 70.64% | 20.41% | 150.99 | 25.91 |

* Of the practice requests, 32.88% yielded a
  refuted program, 47.46% passed visible checks,
  19.40% gave no answer and 0.26% were invalid.
  The check never needed hidden examples. Every
  refutation included an actual wrong output.
* Full pairing changed solve rate by −0.02 points
  [−0.76, 0.74] against frequencies and +0.23
  [−0.42, 0.89] against shuffling, which moved
  99.48% of the labels. Adding errors to the
  visible successes **lost** 1.48 points
  [0.90, 2.08] and added 1.28 points of mistakes.
  These failures are easy to recognize. Keep
  them separate from earlier answers that met
  every visible requirement.
* Relative to the covering 200k control the
  learner used 19.01% less CPU and 7.34% less
  elapsed. Solve gains by mask were −0.19,
  +0.15 and +0.15 points. At 150k the control
  reached 65.85%, still using less elapsed time
  and the difference already included zero.
  Against 400k hand-set search the change was
  −5.91 [−7.23, −4.61] with 19.51% less CPU
  and 5.83% less elapsed.

Each time is the median of totals over folds.
Both controls cover both times on every repeat.
Verified labels by replay, equal counts across
the error fits and original equal-price decisions.
Deployment grades are independently checked. See
`launch/falsified.py`, `launch/fffit.py`,
`launch/ffgrid.py`, `teach-contradictions.log`,
`ff-results.json` and `launch/plot-refuted-by-examples.py`.
2026-12-26 Pacific.

## Partial failures also teach a different search algorithm

**The information transfers. The fixed-budget advantage
is unclear.** On typed function chains, learning only
from refuted paths gained 2.80 points [1.52, 4.08] at
the same call limit. Counting actions alone gained
2.77 [1.60, 4.01]. The main comparison against
a longer search changed solves by −0.71
[−1.84, 0.39] and lost 0.34 points on 4+. This is
the same pattern as on the stack machine.

| Practice signal | Call limit on new roots | Solve | 4+ | Total CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| None | 1024 | 42.77% | 8.92% | 20.51 | 2.99 |
| Refuted paths | 1024 | 45.57% | 13.21% | 24.50 | 3.53 |
| Frequency of refuted actions | 1024 | 45.53% | 12.69% | 24.08 | 3.46 |
| Shuffle within type | 1024 | 45.21% | 12.64% | 24.46 | 3.57 |
| Match a single entry first | 1024 | 45.04% | 15.27% | 25.05 | 3.65 |
| Full successes | 1024 | 48.19% | 16.87% | 24.44 | 3.58 |
| None | 1280 | 44.15% | 10.63% | 24.70 | 3.50 |
| None | 1536 | 46.28% | 13.55% | 28.60 | 4.07 |

* Only 8.83% of practice requests supplied a
  refutation, 22.23% a full success. Starting with
  one entry raised the refutation rate to 35.04%
  with no clear overall improvement. The paired
  advantage of using the actual request was 0.04
  [−0.64, 0.71] over frequencies and 0.35
  [−0.18, 0.92] over shuffling, which moved 81.92%
  of the labels.
* At 1280 the failure learner saved 0.82% CPU
  and took 0.88% more elapsed. It gained 1.42
  points [0.18, 2.66]. The next control covered
  both clocks in each order, with the learner
  using 14.34% less CPU and 13.28% less elapsed.
  Changes by seed were −1.38, −0.43 and −0.32
  points. There is a large gap between these
  controls.

Replayed practice and evaluation with an independent
executor. Checked root separation, masks, donors,
frozen arrays and decisions. Typed results are from
the discovery split alone. See `launch/ftlive.py`,
`launch/ftgrid.py`, `launch/ftcheck.py`,
`typed-failure-teacher.log`, `ft-timing.json`
and `ft-results.json`. 2026-12-26 Pacific.

## Before narrowing the typed cost comparison

The previous result depends on less than 1% elapsed.
Retime the failure learner and both of its neighbors
in the same bundle. Keep all settings, orders and
the original screen. Include intermediate limits
1344, 1408 and 1472, which give a 6.25% step relative
to the base limit. Retime frequencies and successes
and include 1024 for reference. Use the first control
covering both medians for each learner, verifying
exact decisions against the earlier repetitions.
Check the next larger limit as a sensitivity too.
Expect a smaller positive difference which still
misses the original test. Treat this as the same
experiment with a finer cost grid. No new split or
mask. Prefix `fu`. 2026-12-26 Pacific.

## Correcting the request helps a learner trained only on failures

For a fixed set of refuted programs, **describe what
each actually did**. This improved the stack solve
rate from 66.86% to 67.54% on held-out training
generators. The gain is clear relative to the
original labels. Against plain action counts the
interval still touches zero. Keep using successful
examples alone when available.

| Demonstrations at 100k | Solve | Comparison | Change in points, paired 95% | 4+ change |
|---|---:|---|---:|---:|
| Achieved outputs | 67.54% | Original outputs | +0.68 [0.26, 1.12] | +0.42 |
| Achieved outputs | 67.54% | Counts alone | +0.67 [−0.05, 1.39] | +1.08 |
| Matched examples | 67.40% | Original outputs | +0.54 [0.13, 0.95] | +0.47 |
| Matched examples | 67.40% | Random subset | +0.31 [−0.13, 0.74] | +0.23 |
| Achieved and passing | 70.63% | Passing alone | −1.49 [−2.09, −0.91] | −1.36 |
| Matched and passing | 70.79% | Passing alone | −1.33 [−1.90, −0.79] | −0.98 |

The achieved and matched versions retained 99.37%
and 64.24% of positions respectively. Action counts
stayed fixed. Relative to the original pairing, the
achieved version reduced mistakes by 0.36 points,
at 4.63% more CPU and 4.19% more elapsed. The first
covering equal-price search at 200k trails by 0.71
points [−0.36, 1.82], with the learner using 15.26%
less CPU and 3.46% less elapsed. Hand prices at 400k
still lead by 5.23 [3.94, 6.54]. No policy met
the full screen.

Evidence in `launch/fhfit.py`, `launch/fhgrid.py`,
`relabel-practice.log`, `ff-results.json` and
`fh-results.json`. Replayed the original practice
records and independently checked deployments.
2026-12-26 Pacific.

## Before trying achieved outputs on the typed machine

Test the most promising pairing on another search.
Keep the above typed split, masks, seeds, controls
and budgets. Recompute the complete achieved output
for refuted programs before fitting. Check the same
change after a single entry search, which gives
many more refutations. Use the corresponding prior
only and original labels as controls for each. Also
combine relabeled half-mask failures with the
unchanged visible successes. Verify identities,
examples, labels, unchanged priors and execution.
Use the retimed uniform grid above, extending it
if necessary. This is a test of pairing on the
same evidence, with cost as a separate check.

Predict improvement over using the original task
at the half mask. Require at least half a point
and positive paired lower bounds against original
labels and frequencies plus a 4+ gain. Check
the same screen separately for the single entry
and report the difference in practice yield.
Compare pooling with full successes alone by
the same rule. Use the original one point and
4+ screen against the covering uniform solver
for any fixed cost claim. Prefix `fv` in the
same evidence folder. 2026-12-26 Pacific.

## A narrower budget interval favors useful programs

The result for the typed failure learner remains
inconclusive. Collecting only counts technically
passes the median cost screen. That claim rests on
**less than 1% elapsed** and fails with a slightly
larger allowance. Successful programs give a much
clearer advantage.

| Learner at 1024 | Solve | First covering limit | Gain in points, paired 95% | 4+ gain | Gain one step higher |
|---|---:|---:|---:|---:|---:|
| Refuted programs | 45.57% | 1344 | +0.78 [−0.43, 1.99] | +1.89 | +0.46 [−0.78, 1.67] |
| Refuted action counts | 45.53% | 1280 | +1.38 [0.18, 2.62] | +2.06 | +0.74 [−0.43, 1.91] |
| Successful programs | 48.19% | 1280 | +4.04 [2.62, 5.53] | +6.23 | +3.40 [2.06, 4.79] |

The original learner saved 5.48% CPU and 3.67%
elapsed against 1344, within both budgets in every
order. At 1280 it still cost 0.72% more elapsed.
The counts model saved 1.88% CPU and 0.83% elapsed
on the medians, but in the worst order needed
8.15% more elapsed. Successes still win at 1536
by 1.91 points [0.71, 3.16]. Order, practice,
learned arrays, actions, attempts and grades
reproduced exactly wherever the runs overlapped.
Evidence in `launch/fugrid.py`, `launch/fucheck.py`,
`narrower-typed.log`, `fu-timing.json` and
`fu-results.json`. 2026-12-26 Pacific.

## Relabeling does not travel to the typed machine

![Achieved outputs compared on both machines](../reports/learning-value-20261221/correct-the-target.png)

Predicting the operations from the **achieved**
typed output scored 45.53%. The change was
−0.04 points [−0.53, 0.50] vs the original output
and 0.00 [−0.67, 0.71] vs counts. The respective
4+ changes were +0.11 and +0.63. Neither machine
clearly gained overall from conditioning on what
a failure did compared with counting operations.

* Single entry training, where 35.04% supplied a
  refutation instead of 8.83%, reached 45.18%.
  This gains 0.14 [−0.43, 0.71] over original
  labels and 0.14 [−1.06, 1.38] over counts.
  The 4+ rates are more interesting. The relabeled
  learner reached 15.67%, 3.09 points above counts
  but just 0.40 above the original labels.
* Pooling with successes reached 48.48%, gaining
  0.28 [−0.28, 0.89] on successes and 0.46 on 4+.
  The combination beats a longer uniform search
  at 1344 by 3.69 [2.38, 5.07]. Only the successes
  have a convincing case for inclusion.
* By the cost rule the half-mask learner gains
  1.38 [0.18, 2.62] at 1280 with 1.21% less CPU
  and 0.37% less elapsed. The advantage is fragile.
  One order took 1.76% longer, and the gain against
  1344 is 0.74 [−0.43, 1.95]. The single-entry
  version gained 0.39 [−1.31, 2.09] at 1344.

Used the retimed controls. Independent replay
reconstructed the models and checked decisions, including
the original prior under each relabeling.
See `launch/fvlive.py`, `launch/fvgrid.py`,
`launch/fvcheck.py`, `discovery-relabel.log`,
`fv-results.json` and `launch/plot-correct-the-target.py`.
2026-12-26 Pacific.
