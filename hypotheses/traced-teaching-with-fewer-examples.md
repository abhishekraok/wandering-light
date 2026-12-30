# Can a small teaching set rule out the easy wrong answers?

## Before choosing which examples a practice solver sees

The [one-pass learner](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
checks practice answers on a larger exam than
the one used in its search. It discards many
plausible programs. [Including more cases
up front](traced-learning-from-corrections.md)
or [returning a counterexample](traced-counterexample-teacher.md)
can yield better demonstrations at a high
price. Can the teacher use the examples
it already owns to get a more informative
search with a **smaller** set of constraints?
Only the teacher constructing practice
problems gets this choice. The policy still
learns with the original question as input.
Deployment uses only displayed pairs.

[Pu et al.](https://proceedings.mlr.press/v80/pu18b.html)
suggest looking for examples that are hard to
predict from those already chosen. Use a
simple linear version. Give each pair a row
of features. Ask for a row with high residual
variance given the previous rows. With K the
Gram matrix of these vectors, the variance at
i given indices S is

    K[i,i] − K[i,S] (I + K[S,S])⁻¹ K[S,i].

This greedily increases log determinant.
The features summarize sizes, equality,
order and value relations as in the existing
[policy](../experiments/traced_fragments/policy.py).
Center inside each question and divide by the
standard deviation floored at 0.25. Add a
constant. Also try a cheaper representation
of each displayed pair from serialized length,
token repetition and overlap, with no parsing
or execution.

* First check the signal on incorrect practice
  proposals from the combined learner. Use
  `d28lp0-group` and verify the candidate
  programs on ordinary training data. Include
  a rejected early exit when present, otherwise
  a wrong submission. Require the candidate
  to pass the shown pairs. All scoring
  requests, including training tune, remain
  excluded. Select from the further **training**
  pairs alone in this diagnostic. The originals
  cannot expose these errors by construction.
  Never consult reference code or the identity
  of the mistaken program to select examples.
* Measure how often a randomly selected
  constraint, half the normal width, or the
  normal width would rule the program out.
  Use exact sampling probabilities without
  replacement and all pairs if there are
  too few. Compare to greedy selection in
  each representation, shortest and longest
  examples by joint string length, and taking
  the most unusual rows first without updating
  the residual. Prefer earlier positions on
  ties. Also compare cost proxies from the
  length of selected inputs and outputs.
  Check each greedy step by an independent
  calculation. Pair by source. This diagnostic
  cannot establish training efficiency or
  transfer to solving.
* Predict at least five points more rejections
  on the half-width exam with the policy
  representation than with random selection,
  with a positive lower 95% bound. To advance
  use the first representation clearing that
  requirement, preferring the cheaper one
  if within two points and requiring fewer
  characters at half width than random selection
  at full width. Test both widths live. Otherwise stop and reassess.
  A live test must reshuffle the whole
  teaching pool, verify every lesson on the
  entire original exam, charge selection and
  compare with uniform examples. No dev or
  locked test. Prefix `d28my`. 2026-12-30 Pacific.

## Unusual pairs miss many errors as a first test

![How often extra examples refute incorrect training proposals](../reports/learning-value-20261221/teaching-with-a-compact-exam.png)

**The first choice was poor.** On a single
additional test the policy features exposed
46.10% of existing errors versus 61.25% for
a uniform draw. Half the normal width of
checks exposed 80.60% versus 86.07%. The cheap
features did better, missing the five point
threshold at +3.10 [−0.11, +6.35].

| Selection rule | First | Half width | Full width | Length at half width | Length at full width |
|---|---:|---:|---:|---:|---:|
| Uniform random | 61.25% | 86.07% | 93.77% | 100.00% | 100.00% |
| Shortest | 38.29% | 67.25% | 84.13% | 67.16% | 71.95% |
| Longest | 62.47% | 84.89% | 91.18% | 134.84% | 129.32% |
| Unusual policy features | 46.10% | 73.05% | 86.65% | 76.01% | 80.36% |
| Diverse policy features | 46.10% | 80.60% | 93.45% | 76.86% | 82.96% |
| Unusual text features | 44.58% | 73.30% | 89.17% | 85.32% | 92.41% |
| Diverse text features | 44.58% | 89.17% | 96.98% | 96.28% | 98.21% |

* Diverse selection discounts the directions
  already tested. With the text features this
  gained 15.87 points [+11.59, +20.32] over
  picking outliers at half width. At full width
  it gained 3.20 [+1.23, +5.20] over random.
  The more elaborate features picked especially
  short examples and lost 5.46 points
  [−9.66, −1.37] to random at half width.
  Length compares total input and output
  characters to random at the same width.
* Eligible proposals occurred on 19.34% of
  practice requests. Early guesses supplied
  31.99% of the mistakes in this comparison.
  Each candidate already passed every shown
  example. Its accuracy on additional examples
  need not predict how often new problems
  could be solved after changing the exam.
  Paired 95% intervals vary the generating
  sources. Uniform rates are exact expectations
  for these pools.
* Verified the original grades by replay,
  the eligible set and each greedy choice
  by a separate solve of the linear equations.
  Both methods missed the screen. No live
  search, tune, dev or locked test here.
  Registration `13db3390`. See
  `checkpoints/learning-value-20261221/` for
  `d28my-results.json`, `d28my.log`,
  `launch/d28mygrid.py` and
  `launch/d28myselect.py`. 2026-12-30 Pacific.

## Before starting with a typical example

The diverse exam using text alone improved
despite doing poorly at the first step.
Start instead with the example closest to
the mean feature vector. Keep the same
greedy rule on the remaining pairs. Also
try starting with the longest, with the
closest to median length, and with a
uniformly drawn example. Use earlier
positions on ties and average over all
random starts within each request. Keep
the cheap features and the same eligible
mistakes. Compare to the original greedy
order and uniform selection without
replacement. Use the same replay and
paired intervals. Check residual updates
and recover both old rates.

Predict a half-width exam starting from a
typical pair beats random by at least five
points with a positive lower 95% bound and
is within a point of the original greedy
rule at full width. Require this to try
the shorter exam in new practice search.
Keep the alternatives as diagnostics.
These are follow-ups on the same mistakes.
No tune, dev or locked test. Prefix
`d28mz`. 2026-12-30 Pacific.

## A typical first example helps once

![Detection under different choices of the first example](../reports/learning-value-20261221/a-typical-first-example.png)

**Keep the original exam width for the next
comparison.** A typical first pair caught
61.96% of mistakes, up from 44.58% for the
initial outlier. At half width it gave
86.15%, almost the same as random. The full
greedy exam was consistently more informative
than random selection regardless of the start.

| Start, then greedy | First | Half width | Full width | Full length vs random |
|---|---:|---:|---:|---:|
| Largest initial residual | 44.58% | 89.17% | 96.98% | 98.21% |
| Closest to the mean | 61.96% | 86.15% | 97.23% | 97.88% |
| Median length | 59.45% | 86.65% | 97.23% | 98.02% |
| Longest | 62.47% | 88.92% | 97.23% | 98.80% |
| Random first | 61.25% | 87.70% | 97.01% | 98.07% |
| Uniform throughout | 61.25% | 86.07% | 93.77% | 100.00% |

* Against uniform sampling the typical start
  gave +0.08 points [−3.39, +3.56] at half
  width and +3.46 [+1.53, +5.45] at full
  width. Compared to the original greedy
  rule the half-width change was −3.02
  [−6.28, +0.25]. No shorter exam passes.
  The full-width result uses the same mistakes.
  All intervals are paired 95% by source.
* The first check compared different placeholders
  for previously chosen examples and stopped.
  Matched them in the independent calculation,
  restarted and verified the residuals, stored
  choices, replayed failures and uniform rates.
  Training only, no new search. Registration
  `431c585d`. See
  `checkpoints/learning-value-20261221/` for
  `d28mz-results.json`, `d28mz.log`,
  `d28mzcheck.log`, `launch/d28mzgrid.py`,
  `launch/d28mzcheck.py` and
  `launch/d28myselect.py`. 2026-12-30 Pacific.

## Before giving the practice solver a different exam of the same size

**Can selecting across the full teaching pool
improve the programs we learn from?** The
half-width idea missed. At the original
width the simple diverse set rejected more
mistaken programs with every start. Now test
it on actual practice. Extra cases can also
disqualify solutions the search would still
find useful, or make examples slower to run.

* Keep the [combined procedure](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
  on mining data with the public optimizer,
  stopping fit and 96 learned functions.
  Compare original questions, uniform
  selection, and diversity from text features
  with the original greedy start. All sets
  have the same width as the displayed pairs.
  Combine the displayed and additional pairs
  **only during practice** and shuffle before
  either selection with the same seed per
  request, derived from 942773 and its
  displayed inputs. No training tune or
  evaluation pairs in the teacher.
* Only the search for a practice program
  sees the selected panel. Grade proposed
  early exits and final lessons on the
  complete original exam. Fit prices,
  functions and early decisions from the
  original requests as before. Check the
  controls against stored rows and weights.
  Verify each panel selection, source
  exclusions, training checks, price fit,
  learned functions, stopping decisions
  and grades. Measure verified practice,
  changed lessons, search work and new
  errors. These practice rates include
  privileged evidence and are not deployment
  scores.
* Try 100k practice. Also compare all three
  methods with 50k practice to ask whether
  a better exam can replace some depth.
  Deploy at 100k and 200k on training tune
  with the same indexed reserve, final
  formula and early prediction. Compare
  attempts and calls. No wall or
  CPU claim from this diagnostic. No dev
  or locked test.
* Expect at least five points more verified
  practice with diversity over original at
  100k and a point over uniform. For the
  next comparison require at least half
  a point more mean tune solves than original
  100k, no loss on 4+ on average and no more
  than half a point lost at either budget.
  Also advance a shorter practice run with
  no average loss overall or on 4+ and at
  least 15% fewer practice executions.
  Prefer cheaper search on ties. Separate a
  benefit of diversity from offering different
  examples by requiring it to beat uniform.
  Survivors need a separate comparison at
  matched total CPU and elapsed on excluded
  sources before dev. Prefix `d28na`.
  2026-12-30 Pacific.

## Diversity gives more correct lessons with no clear benefit on new requests

![Practice cases and solves from equally wide exams](../reports/learning-value-20261221/teaching-with-a-different-exam.png)

**Keep the original cases for practice.**
At full depth the diverse selection gained
4.68 points [+3.23, +6.18] in verified
solutions. It lost 0.34 points at each
deployment budget. At half depth it saved
29.08% of practice executions but missed
the requirement to hold both average
solve rates.

| Practice exam | Verified | Wrong | Attempts | Executions | Tune 100k | Tune 200k | 4+ at 100k | 4+ at 200k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 100k | 70.04% | 18.07% | 100.00% | 100.00% | 76.98% | 77.32% | 68.14% | 69.03% |
| Uniform 100k | 73.65% | 11.30% | 110.76% | 136.80% | 75.60% | 76.29% | 65.49% | 67.26% |
| Diverse 100k | 74.72% | 9.79% | 114.13% | 113.44% | 76.63% | 76.98% | 67.26% | 68.14% |
| Original 50k | 67.36% | 17.63% | 59.89% | 64.76% | 76.29% | 76.63% | 67.26% | 68.14% |
| Uniform 50k | 71.07% | 10.91% | 64.72% | 83.32% | 76.98% | 75.95% | 67.26% | 65.49% |
| Diverse 50k | 71.65% | 9.06% | 66.12% | 70.92% | 76.63% | 77.32% | 67.26% | 69.03% |

* Extra examples in the teacher's exam
  comprised 69.40% on average for diversity
  and 80.99% for uniform selection. All
  lessons were checked on the original
  complete exam. The practice columns and
  relative work are privileged teacher
  results. The gain for diversity over uniform
  was 1.07 points [0.00, +2.13] at 100k practice.
  Against original, diversity added verified
  solutions on 7.06% of all practice requests,
  lost them on 2.39% and changed actions on
  0.88% while both stayed correct.
* New requests used the original examples.
  Full-depth diversity changed solves against
  the original by −0.34 [−2.17, +1.43] and
  −0.34 [−2.37, +1.74]. Wrong answers were
  17.87% and 18.90% versus 17.87% at both
  limits. Half-depth diversity cost 8.50%
  and 14.00% extra VM executions on tune,
  eroding the practice savings. Paired 95%
  intervals by generating source. No clock
  claim, dev or locked test.
* The first launch expected a null policy.
  The runner wraps the untrained policy
  with an empty model. Fixed the assertion
  before practice. An audit combined disjoint
  practice and tune requests and flagged the
  other split as missing. Ran independent
  audits on each split using the same
  outputs. Reconstructed selections, checked
  exclusions, refitted prices and stopping
  rules, recovered the original model and
  deployment, and verified all grades.
* Registered in `7f1f5c86`. See
  `checkpoints/learning-value-20261221/`
  for `d28na.log`, `d28na-original-100000-train.log`,
  `d28nav.log`, `d28nacheck.log`, `d28naread.log`,
  `d28na-cells.json`, `d28na-results.json`,
  `launch/d28nagrid.py`, `launch/d28naentry.py`,
  `launch/d28navgrid.py`, `launch/d28naventry.py`,
  `launch/d28navcell.sh`, `launch/d28naout.sh`,
  `launch/d28nacheck.py`, `launch/d28naread.py`,
  `launch/d28myselect.py` and `launch/d28mfcheck.py`.
  2026-12-30 Pacific.

## Before changing one part of a learner at a time

**Were the extra lessons helpful in one
role but harmful in another?** A verified
program teaches a price model what to
predict and a compressor which functions
to keep. Early proposals also teach when
to stop. The teacher using more examples
might discover a better vocabulary while
teaching a miscalibrated stopping rule,
or vice versa.

* Use the [original and diverse exams at
  100k](#diversity-gives-more-correct-lessons-with-no-clear-benefit-on-new-requests)
  as separate sources for each of the three
  decisions. For each choice of vocabulary,
  recompress both sets of verified paths
  with that vocabulary fixed before fitting
  prices. Transfer the stopping rule unchanged.
  Reproduce the two original fits. Check
  expansions, grades, stopping decisions
  and training exclusions. Keep original
  examples at deployment on training tune
  at both 100k and 200k.
* Average the paired change in correct, wrong,
  VM executions and attempts for each switch
  over settings of the other two switches
  and both budgets. Also report each
  combination and order of magnitude of
  the gains and losses hidden by averaging.
  Pair by source for uncertainty. No timing,
  dev or locked test.
* Predict the main reason the practice gain
  disappears is the change of vocabulary.
  Expect it to change which requests are
  solved the most and cost at least half a
  point on average. Treat a role as worth
  isolating in a new affordable single-pass
  learner if it adds at least half a point
  on average, does not lose on longer tasks
  and adds less than half a point wrong.
  Otherwise keep the original procedure.
  The crossed combinations require both
  sets of practice runs and are diagnostic
  only. Prefix `d28nc`. 2026-12-30 Pacific.

## A different exam helps prices but hurts function selection on tune

![Factorial comparison of the sources of three kinds of learning](../reports/learning-value-20261221/what-the-teacher-changes.png)

**Test using corrections for prices alone.**
The average price change gained 0.52 points
and the average vocabulary change lost 0.69.
The intervals include zero. Replacing only the
price examples reached **77.84%** against
77.15% for the original learner. Both teachers
had to run to produce the mixed models.

| Use diverse lessons for | 100k | 200k | Average | 4+ average | Wrong | VM executions vs original |
|---|---:|---:|---:|---:|---:|---:|
| Nothing | 76.98% | 77.32% | 77.15% | 68.58% | 17.87% | 0.00% |
| Prices | 77.32% | 78.35% | 77.84% | 69.47% | 17.35% | −0.43% |
| Functions | 76.29% | 76.63% | 76.46% | 67.70% | 18.38% | +3.96% |
| Stopping | 76.98% | 76.98% | 76.98% | 68.14% | 18.04% | +5.93% |
| Prices and stopping | 77.32% | 78.01% | 77.66% | 69.03% | 17.53% | +3.79% |
| Functions and stopping | 76.63% | 76.63% | 76.63% | 68.14% | 18.21% | +7.44% |
| Functions and prices | 76.63% | 77.32% | 76.98% | 68.14% | 18.21% | +4.59% |
| Everything | 76.63% | 76.98% | 76.80% | 67.70% | 18.38% | +8.05% |

| Change averaged across the other settings | Solves in points, paired 95% | 4+, points | Wrong, points | Newly solved | Lost | Attempts | VM executions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Functions | −0.69 [−1.59, +0.13] | −0.88 | +0.60 | 0.26% | 0.95% | +1.08% | +3.60% |
| Prices | +0.52 [−0.84, +1.90] | +0.44 | −0.26 | 1.33% | 0.82% | −2.34% | −0.32% |
| Stopping | −0.09 [−0.40, +0.12] | −0.22 | +0.09 | 0.04% | 0.13% | +5.34% | +4.19% |

* The sets of new functions overlapped by
  82.29%. Changing them lost solves at
  every setting, but prices changed
  **more** outcomes. That part of the
  prediction failed. The isolated price gain
  of 0.69 points [−0.53, +1.98] compares to
  changing nothing. Intervals vary the
  generating sources, keeping paired settings
  and budgets together.
* Recompressed verified lessons under each
  vocabulary and checked the expansions.
  An initial check compared literal sequences,
  which can reorder arguments of commutative
  operations. Corrected it to compare the
  solver's canonical trees. Reproduced both
  original fits, checked exclusions and
  decisions and regraded the deployments.
  Training tune only. No timing claim.
  Registered in `de3749f5`. See
  `checkpoints/learning-value-20261221/`
  for `d28nc.log`, `d28nccross.log`,
  `d28nc-results.json`, `launch/d28ncgrid.py`,
  `launch/d28nccross.py`, `launch/d28naread.py`,
  `launch/d28navgrid.py` and `launch/d28mfcheck.py`.
  2026-12-30 Pacific.

## Before assigning a different job to corrected solutions

Can a learner use a hard exam only when its
first answer fails? The [factorial result](#a-different-exam-helps-prices-but-hurts-function-selection-on-tune)
suggests letting the corrections teach prices
while ordinary solutions still supply the
language and early decisions. This lets us
ask each teacher for less work and cap the
combined attempts.

* Replay the original exam at 50k on training.
  If it returned an incorrect program, let
  the diverse exam try for 50k. Keep the first
  verified path and otherwise any verified
  correction. Use the original 50k inventions,
  fit prices on the union after fixed-vocabulary
  compression and leave stopping trained on
  the original 50k checks. Pair by original
  question, preserving training order.
  Compare repricing with relearning both
  functions and prices, substituting a
  uniform exam, and letting the diverse teacher
  also try blanks. Charge requests for the
  second search only where selected. This
  replay uses saved independent practice rows.
  Check all selections, path expansions, fits,
  exclusions and grades.
* Compare against original at 50k and 100k and
  diverse at 50k. Test on training tune at
  100k and 200k deployment. Predict at least
  15% fewer practice executions than original
  100k, an average solve advantage of half a
  point over original 50k and no average loss
  compared with original 100k on overall and
  4+. Allow at most half a point more wrong
  and 5% extra deployment executions. Average
  scores equally over budgets. Sum work over
  both. Require prices alone to beat changing
  both for a claim about separating the
  roles. Prefer a uniform exam if tied. Advance
  a passing rule to a fresh live cost screen.
  No dev or locked test. Prefix `d28ne`.
  2026-12-30 Pacific.

## Correcting failed answers for prices alone misses the target

![Correction costs and solve rates over search limits](../reports/learning-value-20261221/using-corrections-only-for-prices.png)

**Keep ordinary 100k practice.** Correcting
wrong answers on a different exam brought
verified lessons from 67.36% to 73.45%.
Using the corrections only for prices left
average solves at 76.46%. On the longer
problems it recovered the half-depth loss,
tying ordinary 100k at 68.58%.

| Procedure | Verified practice | Practice executions | Tune 100k | Tune 200k | Average | 4+ average | Wrong | Deployment executions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 100k | 70.04% | 100.00% | 76.98% | 77.32% | 77.15% | 68.58% | 17.87% | 100.00% |
| Original 50k | 67.36% | 64.76% | 76.29% | 76.63% | 76.46% | 67.70% | 18.90% | 104.43% |
| Diverse 50k | 71.65% | 70.92% | 76.63% | 77.32% | 76.98% | 68.14% | 18.04% | 111.89% |
| Correct prices | 73.45% | 85.50% | 75.95% | 76.98% | 76.46% | 68.58% | 18.90% | 102.15% |
| Also relearn functions | 73.45% | 85.50% | 75.60% | 76.29% | 75.95% | 67.26% | 19.07% | 103.90% |
| Uniform correction | 73.21% | 89.02% | 75.95% | 76.63% | 76.29% | 68.14% | 19.07% | 100.69% |
| Also retry blanks | 73.45% | 117.91% | 75.95% | 76.98% | 76.46% | 68.58% | 18.90% | 102.15% |

* Starting with original 50k, a wrong answer
  triggered a retry on 17.63% of practice.
  Retrying all failures raised that share to
  32.64% without further verified lessons.
  Correcting prices alone changed tune solves
  by 0.00 points [−1.32, +1.25] against 50k,
  −0.69 [−2.06, +0.48] against 100k and +0.52
  [−0.82, +1.99] against also relearning
  functions. Paired 95% by generating source.
  The last contrast does not establish a
  benefit for the separation.
* Replayed independent runs at 50k, keeping
  the verified first path when present.
  Relative execution counts charge the retry
  only when requested. Checked both
  teachers against the original exams, price fits,
  expansions, selections, exclusions, stop
  decisions and grades. No timing, dev or
  locked test. Registered in `38f7ac20`.
  See `checkpoints/learning-value-20261221/`
  for `d28ne-results.json`, `d28ne.log`,
  `d28na-cells.json`, `launch/d28negrid.py`,
  `launch/d28nccross.py`, `launch/d28naread.py`
  and `launch/d28navgrid.py`. 2026-12-30 Pacific.

## Before separating corrections from discarded lessons

**Does it matter which lessons disappear?**
In the [two full practice runs](#a-different-exam-helps-prices-but-hurts-function-selection-on-tune)
changing the price evidence alone gave a
positive estimate. In the cheaper trial
adding successes after an error did little.
There is also a depth difference. Try to
resolve the discrepancy before making
another practice rule.

* Keep original functions and stopping from
  100k practice. Starting with its verified
  paths, add verified successes unique to
  diversity, drop those unique to original,
  or substitute the diverse path on common
  successes. Try all combinations. Keep
  practice order, recompress under the same
  definitions and refit prices as above.
  Reproduce both endpoints. Check path
  expansions, exclusions, grades and stop
  decisions. Score on training tune at the
  same 100k and 200k deployment limits.
* Decompose the earlier change by averaging
  the marginal effect of each intervention
  over all possible orders. Pair by source,
  with both limits together. Also report
  each effect alone. Expect adding successes
  to explain less than half the average gain
  and removal to supply the largest part.
  Look for a cheaper approximation only if
  an isolated change gains at least half
  a point, the order average is positive
  and 4+ holds on average. This is a
  diagnostic using both exams. No timing,
  dev or locked test. Prefix `d28nf`.
  2026-12-30 Pacific.

## The price gain comes from adding lessons and changing paths

![Which edits to the price lessons matter](../reports/learning-value-20261221/separating-extra-successes.png)

**Keep the original solutions.** Adding
verified successes alone yielded **78.18%**
versus 77.15% on training tune. The gain of
1.03 points [+0.17, +2.18] used both teachers
at full depth. Contrary to the prediction,
removing the lessons unique to the first
exam never gave a positive marginal gain.

| Edit price lessons | Verified | Tune 100k | Tune 200k | Average | 4+ average | Wrong | VM executions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 70.04% | 76.98% | 77.32% | 77.15% | 68.58% | 17.87% | 100.00% |
| Add | 77.11% | 77.66% | 78.69% | 78.18% | 69.47% | 16.84% | 98.41% |
| Drop | 67.66% | 76.98% | 76.98% | 76.98% | 69.03% | 18.04% | 102.00% |
| Change | 70.04% | 77.66% | 78.01% | 77.84% | 68.58% | 17.18% | 100.55% |
| Add and change | 77.11% | 77.66% | 78.69% | 78.18% | 69.47% | 16.84% | 100.06% |
| Add and drop | 74.72% | 76.98% | 78.35% | 77.66% | 69.03% | 17.53% | 97.80% |
| Drop and change | 67.66% | 77.66% | 78.01% | 77.84% | 68.58% | 17.18% | 103.57% |
| All edits | 74.72% | 77.32% | 78.35% | 77.84% | 69.47% | 17.35% | 99.57% |

| Average contribution in points | Solved | Solved on 4+ | Wrong |
|---|---:|---:|---:|
| Add new successes | +0.52 [−0.40, +1.48] | +0.74 [−0.53, +2.35] | −0.43 |
| Drop old successes | −0.26 [−0.94, +0.35] | +0.07 [−0.20, +0.46] | +0.34 |
| Change shared paths | +0.43 [−0.03, +1.02] | +0.07 [−0.56, +0.63] | −0.43 |

* Averaging the marginal effects over all
  orders attributes 75.00% of the combined
  solve gain to extra successes. Their effect
  ranges from 0.00 to 1.03 points. Changing
  paths alone gained 0.69 [−0.18, +1.88]
  points but added 0.00 points on top of
  extra successes. Intervals pair 95% by
  generating source. Results depend on the
  selected pair of teachers and train depth.
* Verified refers to practice lessons used
  for prices. Executions are deployment only.
  Original functions and stopping throughout.
  Checked both endpoints, exclusions,
  canonical expansions, fits, early decisions
  and grades. No timing, dev or locked test.
  Registered in `ade09877`. See
  `checkpoints/learning-value-20261221/`
  for `d28nf-results.json`, `d28nf.log`,
  `launch/d28nfgrid.py`, `launch/d28negrid.py`,
  `launch/d28nccross.py` and `launch/d28naread.py`.
  2026-12-30 Pacific.

## Before spending only what the first answer left over

**Does a short alternative search after
a wrong answer teach a full-depth solver?**
The [earlier retry](#correcting-failed-answers-for-prices-alone-misses-the-target)
halved the depth of the first search. Now
keep it at 100k, including its inventions
and stopping decisions.

* Use the same original practice run. Trigger
  only if the final program is wrong and
  attempts remain. Limit the retry to the
  smaller of the remainder and 10k attempts.
  Use the same diverse practice selection
  and early verification. Add verified
  corrections to the price fit in original
  order. Cap both searches together at 100k
  per practice request. Also try a 2k limit,
  the full remainder and a uniform exam
  at 10k. Use independent search on the
  second exam and grade it on all original
  evidence. Verify every selected request,
  limit, grade, path, fit and stop decision.
* Measure practice recovery of the extra
  lessons, executions and attempts relative
  to the original. Deploy at 100k and 200k
  on ordinary training tune. Compare to the
  original, and for diagnosis the full
  add-only run. Pair by source with both
  budgets together.
* Predict the 10k retry keeps at least half
  the extra successes for at most 10% more
  practice executions. For a live cost study
  require an average gain of at least half
  a point in solves, no loss on 4+ overall,
  no higher wrong rate, and no more than
  10% extra practice executions. Prefer
  least added work among passing rules.
  Choose uniform on ties. No timing, dev
  or locked test. Prefix `d28ng`.
  2026-12-30 Pacific.

## A short retry adds useful lessons inside the original attempt limit

![Practice retries, scores and later work](../reports/learning-value-20261221/spending-the-unused-practice-budget.png)

**Test the 2k retry at measured cost.** Across
both limits it raised tune solves from 77.15%
to 78.01%. It added 1.20% to practice executions
and saved 1.98% of deployment executions.
The solve difference of 0.86 points [0.00, +1.96]
is uncertain. The control with uniform examples
also did well at 10k.

| Retry | Verified practice | Extra attempts | Extra executions | Recovered | Tune 100k | Tune 200k | 4+ average | Wrong | Later executions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 70.04% | 0.00% | 0.00% | 0.00% | 76.98% | 77.32% | 68.58% | 17.87% | 100.00% |
| Diverse up to 2k | 73.50% | 0.86% | 1.20% | 47.59% | 78.01% | 78.01% | 69.03% | 17.18% | 98.02% |
| Diverse up to 10k | 74.96% | 3.41% | 4.34% | 68.28% | 77.66% | 78.01% | 69.47% | 17.18% | 96.89% |
| Uniform up to 10k | 74.82% | 3.27% | 4.87% | 61.38% | 77.66% | 78.01% | 69.47% | 17.35% | 97.85% |
| Diverse remainder | 76.67% | 17.64% | 17.44% | 93.79% | 77.66% | 78.35% | 69.03% | 16.84% | 98.72% |

* Only 13.49% of practice qualified to try
  again. Recovered is the share of [additional
  lessons from two full searches](#the-price-gain-comes-from-adding-lessons-and-changing-paths)
  also verified by the retry. The 10k prediction
  passed, with solves up 0.69 points
  [−0.53, +1.97]. The 2k rule passed the
  deployment screen at the lowest extra cost.
  Its change at 4+ was +0.44 [0.00, +1.44]
  points and in wrong answers −0.69
  [−1.85, +0.18]. Paired 95% by source.
* Replayed the first search then ran the
  retries on eligible training requests.
  Refit prices on the original displayed
  examples using both sets of verified paths.
  Checked the per-request combined limit,
  selection, paths, exclusions, decisions
  and grades. No timing, dev or locked test.
  Registered in `a1b2e0a0`. See
  `checkpoints/learning-value-20261221/`
  for `d28ng-results.json`, `d28ng.log`,
  `d28ng-retry.jsonl.gz`,
  `launch/d28nggrid.py`, `launch/d28ngentry.py`,
  `launch/d28ngcell.sh`, `launch/d28nfgrid.py`,
  `launch/d28negrid.py` and `launch/d28myselect.py`.
  2026-12-30 Pacific.

## Before paying for a second exam inside one practice job

* Run the [2k retry](#a-short-retry-adds-useful-lessons-inside-the-original-attempt-limit)
  inline. Only an incorrect final program
  with attempts left triggers the second exam.
  Allow up to 2k and at most 100k total
  practice attempts. Test diversity and
  uniform selection separately. Use corrections
  for prices only. Keep the first verified
  paths, the definitions and stopping learned
  from the original practice. Check reproduction
  against the separate 2k search on full
  practice. Include time to choose examples,
  search, check and fit. Use the same public
  [combined deployment](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver).
* Hold out generating sources in turn. Run
  fresh practice and deployment in rotated
  orders with warm native builds and separate
  processes. Compare against the combined
  learner with ordinary full practice at
  100k and deployment at 200k. Sum costs
  over folds then take medians over orders.
  Starting at 200k choose the highest measured
  deployment limit that fits both CPU and
  elapsed. Step by 25k up to the first miss
  or down to the first fit. Halve below 100k
  or double above 300k if needed. Freeze by
  timing before comparing grades. Report
  agreement between orders. Verify control
  answers, correction checks and original
  fits and independently regrade.
* Expect at least half a point in extra
  solves at the chosen limit with a positive
  lower paired 95% bound by source, no average
  loss at 4+ and under half a point more wrong
  against the combined learner. Require all
  for dev. To claim diversity adds value
  require a positive lower bound against
  uniform too. If both pass without such a
  difference, prefer uniform. Report the
  same 200k attempt comparison separately.
  No dev or locked test. Prefix `d28ni`.
  2026-12-30 Pacific.

## A retry pays for more lessons but misses on long programs

![Paid comparison on held-out sources](../reports/learning-value-20261221/charging-for-the-retry.png)

**Keep ordinary practice.** The diverse retry
brought verified coverage from 70.04% to
73.50%. At the affordable deployment limit
solves moved from 77.30% to 77.50%, a change
of +0.19 points [−0.30, +0.69]. Longer
programs lost 0.70 points [−1.69, +0.28].
Neither retry met the dev criteria.

| Practice | Deployment | Solved | 4+ solved | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|---:|
| First only | 200k | 77.30% | 64.89% | 18.31% | 0.00% | 0.00% |
| Diverse | 175k | 77.50% | 64.19% | 17.88% | −6.00% | −5.17% |
| Uniform | 175k | 77.45% | 64.19% | 17.92% | −6.83% | −5.75% |
| Diverse | 200k | 77.59% | 64.33% | 17.92% | +1.19% | +1.24% |
| Uniform | 200k | 77.50% | 64.19% | 18.02% | +1.49% | +1.33% |

* With equal deployment limits, diverse changed
  solves by +0.29 [−0.20, +0.79] and 4+ by
  −0.56 [−1.54, +0.42]. The longer problems
  also lost ground before shortening deployment.
  Uniform verified 73.45% during practice. At
  175k it gained 0.15 points [−0.34, +0.64].
  Diverse minus uniform was +0.05 [−0.15, +0.25].
  Differences use unrounded rates and 95%
  intervals paired by generating source.
* Practice allowed a retry up to 2k for the
  13.49% with a wrong program and remaining
  attempts. We kept the 100k combined cap.
  This added 1.20% and 1.28% practice executions
  for diverse and uniform. The ordinary job
  cost 196.60 CPU seconds and 32.10 elapsed.
  Costs include example selection, search,
  grading and fitting. The reduction at 175k
  includes the shorter deployment.
* Both 175k jobs fit both clocks in every
  order. At 200k, diverse exceeded budget
  in every order and uniform fit only in
  the middle order. The limit was chosen
  by medians over rotated orders after
  summing costs across folds. Timed with
  other work on separate cores.
* Checked the inline teacher against the
  [separate retry](#a-short-retry-adds-useful-lessons-inside-the-original-attempt-limit),
  refit weights and decisions, verified all
  exclusions, matched repeated answers and
  regraded. No dev or locked test. Registered
  in `e45dfd67`. See
  `checkpoints/learning-value-20261221/` for
  `d28niproof-preflight.json`, `d28ni-training.json`,
  `d28ni-frozen.json`, `d28ni-results.json`,
  `d28ni.log`, `launch/d28nipilot.py`,
  `launch/d28nientry.py`, `launch/d28nicell.sh`,
  `launch/d28nifit.py`, `launch/d28nigrid.py`,
  `launch/d28nicheck.py`, `launch/d28naventry.py`
  and `launch/d28mfcheck.py`. 2026-12-30 Pacific.
