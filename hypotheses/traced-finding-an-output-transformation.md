# Can search recognize the right computation in different units?

## Before fitting an exact change of units

A column can miss every output and still
compute exactly the pattern the question
asks for. Instead of enumerating arithmetic
constants during search, fit a small final
transformation **to the work already done**.
[Linear scaling in symbolic regression](https://doi.org/10.1007/3-540-36599-0_7)
uses a related idea. Here require exact
agreement and emit an ordinary program
which must run from scratch. The earlier
[literal study](traced-literal-invention.md)
inserted proposed constants into the search.
A final transformation can apply to any
retained expression, including learned ones.

* Start with the 100k ordinary one-pass
  learner using selective verification, PCG,
  96 functions, 10% joins, separate fits with
  each scoring source excluded, and training
  tune separately. Replay blank submissions.
  Require the same decisions and work counters.
  Keep only columns completed in the existing
  chart, including those completed during
  backward search. Match each row in the order
  used by search. No new queries or actions
  in search. Compare also on blanks after
  reserving 10% for indexed questions on
  excluded training sources, retaining every
  submission of that solver.
* On integer goals, look for a varying z with
  y = (az + b) / c on every displayed example.
  Use reduced signed integers with positive c.
  Require exact division on all shown values.
  For flat list goals, also try the same
  transformation on every element, allowing a
  constant sequence before or after the result.
  Infer the fixed ends by agreement on all rows.
  Try enclosing a varying scalar as a singleton
  too. Include constant results as a separate
  literal control. Compile the transformation
  with ordinary integer division and ordinary
  stack operations, verifying each full answer.
* Require at least three distinct observed
  arguments to infer scale and offset together
  in the main rule. Report the opportunity with
  two as well. Rank by search cost plus twice
  the log cost of writing the parameters as
  signed binary integers and a fixed cost per
  added operation. Compare raw inputs alone,
  identity on values with fixed list ends,
  a single translation or multiplication,
  and unrestricted exact fitting. Include
  a looser ranking by chart cost alone. Freeze
  before consulting any hidden grade. Record
  unsupported questions and failures.
* Predict at least 0.50 percentage points of
  gains on excluded training requests, counting
  every request. Require the main rule to add
  at least 0.25 points beyond the indexed
  solver on that same scale, positive change
  on 4+, positive on tune beyond ordinary
  search and more correct than wrong additions
  to try timing. Credit retained computation
  only for gains beyond raw inputs. No dev
  or locked test. Prefix `d28gg` in the main
  checkout's `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Most of the gain in changing units is available from raw inputs

![Exact transformations on search results and raw inputs](../reports/learning-value-20261221/changing-units.png)

**The extension gains 0.24 points [0.05,
0.48] on excluded sources but only 0.15
[0.00, 0.34] after reserving 10% for indexed
search.** This falls short of the timing
screen. Tune looks more encouraging, with
a 1.03 point gain [0.00, 2.81], mostly
from fixed list ends on raw inputs.

| Choice on blanks | Excluded | 4+ | Wrong | After indexed search | Tune |
|---|---:|---:|---:|---:|---:|
| Original | 75.74% | 61.52% | 17.29% | 76.38% | 74.91% |
| Raw inputs only | 75.89% | 61.52% | 17.29% | 76.47% | 75.60% |
| Fixed ends only | 75.79% | 61.52% | 17.29% | 76.38% | 75.60% |
| Change units only | 75.94% | 61.80% | 17.34% | 76.52% | 75.26% |
| Allow both | 75.99% | 61.80% | 17.34% | 76.52% | 75.95% |

* Among excluded requests, 0.10% had a
  correct program unavailable by fitting
  raw inputs alone. This fell to 0.05%
  after indexed search. There, 4+ rose from
  63.06% to 63.20%, wrong from 17.68% to
  17.73%. A fixed answer alone added nothing.
  Allowing a shift or scale alone, a
  minimum of three distinct arguments even
  for a single parameter, accepting two,
  using only computed values and ranking by
  chart cost gave the same solve rates as
  the full method. The selected answers
  reached the best available solve rates.
* Reproduced every blank and its search
  counters, including the separate indexed
  search when applicable. Collected completed
  columns only from direct search, at 90k
  where 10% was reserved. Charged six per
  added operation and twice the natural log
  of two per signed parameter bit. Verified
  every proposal on the displayed examples,
  froze the choices, then independently graded
  them. Intervals resample by source.
* Registration `395fb9e7`. A synthetic check
  caught reversed list construction operands
  before the first proposal run. See
  `d28gg-archive.json`, `d28gg-frozen.json`,
  `d28gg-checked.json`, `d28gg-results.json`,
  `launch/d28ggcollect.py`, `launch/d28ggcreate.py`,
  `launch/d28ggbuild.py`, `launch/d28ggreplay.py`
  and `launch/d28ggscore.py`. 2026-12-29 Pacific.

## Before matching two columns by their unexplained variation

If two columns u and v together explain y as
a weighted sum plus an offset, removing the
variation explained by y from each should
leave proportional remainders. This gives a
way to search for [a sparse fit](https://www1.pub.informatik.uni-wuerzburg.de/eurocg2020/data/uploads/papers/eurocg20_paper_68.pdf)
among the solver's results without enumerating
all pairs. Use exact integer arithmetic. No
program descriptions enter this test.

* Reuse the same verified charts and the
  earlier single-column answers on blanks.
  For a varying goal y choose positions i and
  j where it differs. For each column u,
  subtract its value at i, multiply by the
  change in y from i to j and subtract the
  centered y times the change in u. Divide
  out the common divisor and normalize the
  sign. Group by that key. Ignore a zero key,
  which the single-column method covers.
  Keep the cheapest member of each distinct
  direction after centering alone within
  a group. Try up to eight directions per
  group in order of cost. Require full rank.
* Fit cy = au + bv + d with positive c,
  checking every row before compilation.
  Include flat lists with the target shape
  and broadcast a scalar across a list when
  the other column has the right shape. Use
  all elements for one fit. No fixed ends
  here. Require at least four distinct
  observed argument pairs, also test three.
  Compare no offset, sum and difference
  without scaling, raw inputs alone and
  the ordinary price without a parameter
  charge. Use the earlier cost of operations
  and parameter bits in the main comparison.
  Keep the first verified fit among the best
  eight for each rule. Keep all previous
  answers. Check every emitted program on
  displayed examples before freezing. Verify
  against exhaustive pairing on short charts.
* Predict a further 0.25 points among all
  excluded requests beyond the single-column
  fallback, including some correct 4+ answers.
  For timing require total gains of at least
  0.40 points above the unmodified indexed
  reserve, positive on tune over ordinary
  search, and more correct than wrong new
  submissions. Compare how often the new
  answers require computation on both sides.
  No dev or test. Prefix `d28gh` in the
  same directory. 2026-12-29 Pacific.

## Combining columns finds correct answers and more mistakes

![Sparse combinations on completed expressions](../reports/learning-value-20261221/sparse-combinations.png)

**The pair search works. The acceptance rule
is too permissive.** Together with single
transformations, the new choice raises 75.74%
to 76.77% on excluded training sources, +1.02
points [0.59, 1.50]. With 10% reserved for
indexed search, 76.38% rises to 77.01%,
+0.63 [0.29, 1.03]. But the indexed version
adds 1.36 points of wrong answers. Do not time
the unconditional rule.

| Cumulative | Ordinary | 4+ | Wrong | Indexed | 4+ indexed | Wrong indexed | Tune |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 75.74% | 61.52% | 17.29% | 76.38% | 63.06% | 17.68% | 74.91% |
| Single result | 75.99% | 61.80% | 17.34% | 76.52% | 63.20% | 17.73% | 75.95% |
| Then combine two | 76.77% | 63.06% | 18.85% | 77.01% | 63.76% | 19.05% | 76.29% |

* **What is new?** Over the single result
  the pair adds 0.78 points [0.39, 1.21] to
  ordinary and 0.49 [0.19, 0.84] to indexed
  search. Of its additional successes, 56.25%
  and 50.00% use computed expressions on both
  sides. Every selected correct pair had
  denominator one. The price of the median
  correct pair after indexed search was
  54.78, versus 76.77 when wrong. These are
  observations on the current sample.
* **How much matching?** On ordinary blanks
  remaining after single transformations,
  examined 0.000094% of possible pairs of
  columns with nonzero remainders. This includes
  the effect of the width limit and suppressing
  repeated directions. Kept list and scalar
  representatives separate. Synthetic tests
  compared the exact key to exhaustive solution
  of the equations before truncation and
  checked generated programs, including
  negative coefficients. These figures omit
  the cost of scanning columns, matching and
  running the emitted programs.

| Pair rule applied after single result | Ordinary | Wrong | Indexed | Wrong indexed | Tune |
|---|---:|---:|---:|---:|---:|
| Raw arguments only | 76.13% | 17.39% | 76.67% | 17.73% | 75.95% |
| Addition or subtraction | 76.33% | 17.54% | 76.57% | 17.83% | 76.29% |
| No offset | 76.57% | 17.97% | 76.81% | 18.22% | 76.29% |
| Computed on both sides | 76.72% | 18.85% | 77.01% | 19.05% | 76.29% |
| Chart price only | 76.72% | 18.90% | 76.96% | 19.09% | 76.29% |
| Parameters up to eight in magnitude | 76.42% | 18.22% | 76.67% | 18.41% | 76.29% |
| Full rule | 76.77% | 18.85% | 77.01% | 19.05% | 76.29% |

Allowing three distinct argument pairs made
no difference to solve rates. The small
parameter check was exploratory. All emitted
programs passed visible verification. Scoring
used newly replayed grades after freezing.
Intervals resample by source. See registration
`69057d40`, `d28gh-frozen.json`, `d28gh-checked.json`,
`d28gh-results.json`, `launch/d28ghfit.py`,
`launch/d28ghgrid.py` and `launch/d28ghscore.py`.
2026-12-29 Pacific.

## Before making the fit predict one answer at a time

A pair can have an exact fit because there are
many columns to choose from. Would the solver
have chosen it without seeing the answer on
one of the rows? Test stability of the readout
on a **fixed chart**. This is a diagnostic,
since the chart itself used all the rows.

* Start with the earlier single answers.
  For each proposal of the main pair rule
  keep the full chart and prices, then omit
  one displayed example at a time from the
  fitting problem. Use the other examples to
  choose the cheapest exact full-rank pair,
  with the same width limit and scoring.
  Now the minimum support is three distinct
  argument pairs. Test that program on the
  missing row. Compare requiring agreement
  on every row or at least 80%. Count an
  inability to predict as disagreement.
* Compare a simpler rule charging the price
  of encoding the answers instead. Take the
  signed binary length of all the observed
  integers with one continuation bit per bit,
  charging one sign bit per integer. Convert
  to the same price units. Admit only if the
  program costs less than this. Also compare
  a chart-relative threshold of one and a half
  times the greatest cost of a retained column,
  and twice that greatest cost. Keep identical
  factor costs across tasks. Compare requiring
  integer coefficients with each rule as a
  separate exploratory control, since the
  observed denominators motivate it.
* Predict stronger precision for leave-one-out
  than for the unconditional rule. For timing
  require cumulative improvement of at least
  0.40 points above the unmodified indexed
  reserve with more added correct than wrong
  answers, positive change on 4+, positive
  gains on ordinary search and tune, and more
  correct than wrong for pair additions alone
  above the single solver on both excluded
  archives. Favor the less expensive acceptance
  rule if its gain is within 0.10 points of
  the best qualifying rule. All thresholds and
  comparisons are exploratory on reused data.
  No dev or test. Prefix `d28gi`. 2026-12-29 Pacific.

## Limiting the price of a pair works as well as refitting without each example

![Accepting a combination or leaving the original blank](../reports/learning-value-20261221/accepting-a-combination.png)

**Take the inexpensive rule to timing.**
Allow a pair whose price including the
parameters is at most twice the highest price
among retained scalar and flat list columns.
Keep the earlier single transformations.
This gives 76.86% on the indexed archive,
+0.49 points [0.19, 0.85] and +0.19 wrong,
relative to the unchanged solver. The
ordinary archive gains 0.88 [0.48, 1.32]
and +0.29 wrong. All of these comparisons
still omit the cost of the new search.

| Accept pairs when | Ordinary | Wrong | Indexed | Wrong indexed | Tune |
|---|---:|---:|---:|---:|---:|
| Never, keep single fits | 75.99% | 17.34% | 76.52% | 17.73% | 75.95% |
| Always | 76.77% | 18.85% | 77.01% | 19.05% | 76.29% |
| Predict every omitted row | 76.52% | 17.54% | 76.86% | 17.88% | 75.95% |
| Predict at least 80% | 76.62% | 17.88% | 76.91% | 18.12% | 76.29% |
| Cheaper than outputs | 76.67% | 18.17% | 76.91% | 18.41% | 76.29% |
| At most 1.5 times the highest price | 76.28% | 17.44% | 76.62% | 17.73% | 75.95% |
| At most twice the highest price | 76.62% | 17.58% | 76.86% | 17.88% | 76.29% |
| Also require integer coefficients | 76.62% | 17.58% | 76.86% | 17.88% | 76.29% |

* Correct pair proposals predicted 85.00% of
  omitted rows on the indexed archive against
  43.21% for mistakes. On ordinary the figures
  were 87.50% and 48.39%. These predictions
  refit the combination after dropping a row,
  using a chart the solver had already generated
  on all rows. Fresh examples remain necessary
  for an independent check.
* The simpler rule got 70.00% of the pair
  additions right on indexed search, 72.22%
  on ordinary. The corresponding 4+ solve
  rates including single transformations were
  63.62% and 62.92%. The exploratory integer
  condition with 80% row agreement reached
  76.91% indexed. Prefer the simpler test.
  These rules were designed after seeing the
  unconditional results. Intervals pair by
  source and exclude selection uncertainty.
* Registration `2f7166aa`, `d28gi-frozen.json`,
  `d28gi-results.json`, `launch/d28girefit.py`,
  `launch/d28gigrid.py` and `launch/d28giscore.py`.
  2026-12-29 Pacific.

## Before paying for the exact fit during a live search

* Implement the two stages in a private
  build. On a direct miss use only the
  completed chart. Return the cheapest
  single transformation if available,
  otherwise the cheapest pair within twice
  the maximum price. Use the exact direction
  test above and a bounded integer range
  for safe native arithmetic. Skip unsupported
  cases and report any differences. Allow one
  final verification of the best proposal.
  Never supersede a regular or indexed answer.
  Include the cost of computing a proposal
  even if an indexed subproblem rescues the
  request. Preserve ordinary grading.
* Repeat at 100k with the same PCG models
  and held-out training sources, ordinary
  search and the 10% indexed reserve. Compare
  with their unmodified versions and the new
  code disabled. Check paths, counters and
  grades against earlier records. Require the
  original decisions on every answered case.
  Differentially test fitting and code generation
  and independently regrade the live submissions.
* Run fresh processes with warm builds,
  three rotations. Sum the folds and compare
  medians for CPU and elapsed. Charge common
  training and the whole deployment including
  grading. Give cheaper original solvers
  enough attempts to cover both clocks
  in the order 100k, 105k, 110k, 125k, 150k,
  175k, 200k then double. Include the 50%
  reserve as another competitor to the
  leading new solver. Stop rising on cost
  only. Report sensitivity across rotations.
* Predict the indexed combination improves by
  at least 0.25 points over both ordinary and
  small reserve controls at covering limits,
  with positive 4+ and no more than 0.50 points
  more wrong. Apply that screen also to the
  ordinary combination. To advance to dev
  require a positive paired lower bound
  against the stronger of those controls or
  a gain of at least 0.40 points with a
  nonnegative lower bound, and at least a tie
  against the larger reserve at covering cost.
  Use one frozen setting with the better
  minimum gain across all three controls,
  favoring ordinary within 0.10 points. Treat
  [sharing between questions](traced-reusing-answers.md)
  separately, here each request is independent.
  No dev or locked test in this comparison.
  Prefix `d28gj`. 2026-12-29 Pacific.

## A cheap final formula beats longer search on excluded sources

![Solves and costs after charging all stages](../reports/learning-value-20261221/cost-of-combining-columns.png)

**Advance only the combination with a 10%
indexed reserve.** At 100k it solved 76.86%
versus 76.47% at 105k without fitting the
formula, +0.39 points [0.05, 0.77]. It also
improved 4+ by 0.42 points and added 0.24
points of wrong submissions. At the same
100k the extra work cost 0.54% CPU and 0.46%
elapsed on the full bill.

| 100k solver with fit | Covering comparison | Solve gain in points [95% interval] | Change on 4+ | Change in wrong | CPU | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| 10% reserve | Ordinary 105k | +1.12 [0.61, 1.67] | +2.11 | +0.44 | −0.59% | −0.41% |
| 10% reserve | 10% at 105k | +0.39 [0.05, 0.77] | +0.42 | +0.24 | −1.24% | −1.06% |
| 10% reserve | 50% at 110k | +0.73 [0.29, 1.22] | +0.98 | +0.15 | −0.28% | −0.23% |
| Ordinary | Ordinary 105k | +0.88 [0.48, 1.32] | +1.40 | +0.15 | −1.92% | −1.56% |
| Ordinary | 10% at 100k | +0.24 [−0.24, 0.73] | −0.14 | −0.10 | −0.80% | −0.71% |
| Ordinary | 50% at 105k | +0.49 [−0.05, 1.05] | +0.42 | −0.15 | −0.88% | −0.91% |

* The indexed combination saved 0.90% to
  2.02% CPU and 0.55% to 1.62% elapsed
  across rotations against 10% at 105k.
  Against the other controls individual
  rotations can favor either on time.
  The comparisons use the sum over exclusions,
  then the median for each clock. Intervals
  resample whole sources. Choosing the price
  rule on these sources makes this exploratory.
* The first pilot misread the plan layout,
  the next failed to summarize missing action
  names. Fixed both before timing. The third
  matched the 76.29% tune replay. Both live
  solvers and the build with fitting disabled
  reproduced 100% of the expected submissions
  and original search counters. Independent
  grading and all repeat checks passed.
* Synthetic comparisons under the undefined
  behavior sanitizer agreed with the Python
  reference on 96.07% of cases. If the first
  list consisted only of fixed ends, the fitter
  anchored the line at an item in the suffix.
  Using the first actual middle item restored
  100% agreement, including signs, division,
  broadcasting, empty lists and large integers.
  Skip pair fitting below four flattened items,
  where the support condition is impossible.
  Those fixes came **after** timing. No change
  to an observed decision was needed to match
  the reference on the actual comparison.
* Registration `8b9a5f6d`, `d28gj3-pilot-parity.json`,
  `d28gj-parity.json`, `d28gj-timings.json`,
  `d28gj-results.json`, `d28gjx-results.json`,
  `d28gjx2-results.json`, `launch/d28gjgrid.py`,
  `launch/d28gjbase.py`, `launch/d28gj.hpp`,
  `launch/d28gjdecoder.py`, `launch/d28gjx.cpp`,
  `launch/d28gjx2.hpp`, `launch/d28gjdiff.py`,
  `launch/d28gjx2diff.py`. 2026-12-29 Pacific.

## Before testing the frozen combination on dev

* Fix the empty first middle segment as
  above. Require agreement with the reference
  on all the synthetic cases, then recheck
  actual programs and search counters against
  the timed indexed combination on the
  excluded training sources. Investigate
  any discrepancy before dev. Keep the
  10% reserve and the same price cap.
* With the same one-pass, 96-function PCG
  policy from [the shorter fit](traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev),
  evaluate on the **reused** traced dev split.
  Freeze at 100k. Compare ordinary, 10%
  reserve and 50% reserve separately at 100k
  and their first budgets covering the new
  solver on both CPU and elapsed. Use the same
  rising budgets as above. Same training,
  grading, three rotations, independent replay,
  timing and paired interval rules. Keep
  ordinary submissions at the same 10% reserve
  unchanged, also check search counters. No
  sharing across tasks or tuning on dev.
* Expect an improvement of at least 0.25 points
  over the strongest covering control, positive
  on 4+ and at most 0.50 points more wrong.
  Distinguish an improvement with a positive
  lower bound from an uncertain gain. To justify
  maintaining a new optional solver require that
  improvement in the point estimates, and no
  regression against any control in solves at
  equal attempts. A miss ends this dev comparison.
  Keep the locked test closed. Prefix `d28gk`,
  2026-12-29 Pacific.

## The formula adds half a point on reused traced dev with an uncertain gain

![Frozen fit and the first budgets that cover its cost](../reports/learning-value-20261221/final-formula-on-dev.png)

**Keep it optional.** The 10% reserve with
the new fit solved **66.83%** at 100k, up
from **66.33%** with the same reserve and
no fit. The point estimate clears the screen
but the 95% interval by source includes zero.
Wrong answers rose from 19.83% to 20.17%.
The new programs use only work from the
current request.

| Alternative | Solved | 4+ | Wrong | New solver's gain in points [95% interval] | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|---:|
| Fit, 10% at 100k | 66.83% | 42.00% | 20.17% | — | — | — |
| 10% at 100k | 66.33% | 41.67% | 19.83% | +0.50 [0.00, 1.15] | −0.83% | −0.20% |
| Ordinary 110k | 65.83% | 41.00% | 19.83% | +1.00 [0.00, 2.08] | −0.86% | −0.34% |
| 50% at 125k | 66.00% | 41.67% | 20.67% | +0.83 [0.17, 1.64] | −3.22% | −2.00% |

* These are the first covering medians, with
  practice, fitting and grading included.
  At 100k ordinary solved 65.83%, the 50%
  reserve 66.17%. Against the strongest
  control the cost changes by rotation ranged
  from −1.25% to +0.50% CPU and −1.12% to
  +0.99% elapsed. Do not infer a speedup.
  The earlier [batch comparison](traced-reusing-answers.md#sharing-misses-the-target-on-traced-dev)
  reached 66.67% with the 10% reserve at
  125k. The apparent lead is small enough to
  warrant checking the public implementation
  against a longer independent run as well.
* With the empty-list fix, 100% of earlier
  decisions, charges and grades matched on
  the excluded sources. On dev all existing
  10% submissions and work counters matched,
  all rotations agreed, and independent grading
  passed. The same dev sources have been used
  before. No locked test.
* Registration `12a8b4bb`, `d28gk-checked.json`,
  `d28gk-frozen.json`, `d28gk-results.json`,
  `launch/d28gkgrid.py`, `launch/d28gkbase.py`,
  `launch/d28gjx2.hpp`, `launch/d28gjdecoder.py`,
  `launch/d28gkrun.py`. 2026-12-29 Pacific.

### Before reproducing the fit with the public command

Keep the price rule and search order frozen.
For the optional `--affine` implementation check
the synthetic comparisons under the sanitizer
and every excluded-source and reused dev
program, grade and original work counter.
A change in an actual decision needs explanation.
At 100k repeat with the flag enabled and disabled
under the same 10% reserve. Include a 105k
disabled control even if 100k already covers both
clocks. Rise through the remaining budgets above
only if needed to cover the enabled cost. Same
three rotations and regrading. I expect identical
decisions and the 105k control to cover time, but
the earlier uncertain solve gain could shrink.
Keep the default off regardless. Prefix `d28gm`,
2026-12-29 Pacific.

## Before offering the new explanation on answered questions

There is a more important question than
whether a new way to finish can fill blanks.
Can it detect when the original explanation
was an accident? The [earlier integer mixtures](traced-mixing-computations.md)
had room to repair wrong answers, but also
risked many more correct ones. Measure the
opportunity **at the moment of submission**,
without spending the rest of a budget to
collect alternatives.

* On the 100k excluded training sources use
  the one-pass PCG models and the same 10%
  reserve, with ordinary search on tune as a
  second check. Inspect the original direct
  chart even when the indexed procedure gave
  the answer. Record complete columns only,
  require the original programs and work
  counters, and keep these charts for studying
  other general methods. Never feed grades to
  the search. Count changes as shares of all
  requests. Ignore blanks for interventions,
  so any gain would be on top of the earlier
  fallback.
* Freeze single and pair proposals as above,
  including the original price cap for pairs.
  On nonconstant targets switch to the cheapest
  formula if its price is strictly below the
  price of the original answer. Compare always
  switching, requiring a margin of one operation
  (6 price units), testing the previous order
  of single then pair, and the best possible
  choice between the current program and the
  cheapest proposal. Report the opportunity with
  either family and before the pair price cap.
  Keep scalar and sequence targets separate.
* My prediction is that pricing alone will
  not distinguish simpler rules from accidental
  agreement. Try learning that distinction only
  for at least 0.75 points repairable by the
  cheaper of the two proposals on excluded
  requests and 0.25 points on tune, or a
  simple rule already gaining 0.25 overall and
  improving 4+ on excluded sources without
  losing on tune. Require live timing before
  any compute claim. No dev or test.
  Prefix `d28gl`. 2026-12-29 Pacific.

## Keep existing answers when a simple formula also fits

![Which formulas repair or spoil an earlier answer](../reports/learning-value-20261221/can-a-formula-repair-an-answer.png)

**Leave the fallback on blanks only.** Changing
an existing answer when a formula was cheaper
gained 0.05 points [−0.20, 0.30] on excluded
sources and 0.00 on both 4+ and tune. With a
margin of one operation the gain was still
only 0.10 points [0.00, 0.25]. Switching
whenever the cheapest proposal was available
lost 0.93 points [−1.70, −0.15].

| Alternative | Can repair on scalar goals | On lists | Overall | Can spoil overall | Can repair on tune |
|---|---:|---:|---:|---:|---:|
| Cheapest | 1.29% | 0.68% | 1.07% | 2.00% | 0.00% |
| Single first | 1.21% | 0.68% | 1.02% | 2.00% | 0.00% |
| Single alone | 0.53% | 0.41% | 0.49% | 0.83% | 0.00% |
| Pair alone | 0.99% | 0.27% | 0.73% | 1.70% | 0.00% |
| Cheapest without the cap | 1.44% | 0.82% | 1.22% | 4.48% | 0.00% |

* Even choosing perfectly between the prior
  answer, the single proposal and the pair
  offered 1.12 points with the cap and 1.32
  without. Neither gave any opportunity on
  tune. Skip learning a selector. Tune used
  ordinary search and exclusions used the 10%
  reserve. These are different source groups
  and policies. The contrast cannot establish
  which difference matters.
* Search replay reproduced the programs,
  costs and work counters. Only fully computed
  columns were eligible. Shown replay passed
  for all offers. Proposals were frozen before
  checking hidden results. The table counts
  shares of all requests in the stated group
  with no changes on blanks. These are
  opportunities before computation costs.
* Registration `24b4c1d3`, `d28gl-archive.json`,
  `d28gl-frozen.json`, `d28gl-grades.json`,
  `d28gl-results.json`, `launch/d28glcreate.py`,
  `launch/d28glcollect.py`, `launch/d28glfreeze.py`,
  `launch/d28glscore.py`. 2026-12-29 Pacific.

## Public replay and the cost of five percent more search

![The 105k control closes most of the gap](../reports/learning-value-20261221/public-final-fit.png)

**The public [command](../docs/GUIDE.md#fit-action-prices-with-preconditioned-conjugate-gradients)
matches the screened behavior. Keep the
default off.** The 10% reserve with the final
formula reached 66.83% on reused dev, compared
with 66.33% for the same budget and 66.67%
with 5% more attempts. That extra allowance
is enough to reverse the order on 4+.

| Public setting | Solved | 4+ | Wrong | Fit advantage in points [95% interval] | Fit CPU change | Fit elapsed change |
|---|---:|---:|---:|---:|---:|---:|
| 100k with fit | 66.83% | 42.00% | 20.17% | — | — | — |
| 100k without | 66.33% | 41.67% | 19.83% | +0.50 [0.00, 1.15] | −0.04% | −0.04% |
| 105k without | 66.67% | 42.33% | 19.83% | +0.17 [−0.52, 0.91] | −1.12% | −1.11% |

* The 100k control covered both medians.
  Cost changes across rotations ranged from
  −0.31% to +0.21% CPU and −0.43% to +0.15%
  elapsed. At 105k the fit was cheaper in
  every rotation. Against that longer search,
  the 100k fit gained 0.50% of requests and
  lost 0.33%. There is no robust dev lead.
* [Search and matching](../experiments/traced_fragments/affine.hpp)
  use the full integer residual as a key
  and compare at most eight directions per
  group after sorting by price. The [compiler](../experiments/traced_fragments/affine.py)
  emits a regular stack program and checks
  it on shown inputs. The implementation
  reproduced 100% of the compared programs,
  grades and original work counters on the
  exclusions and dev. Synthetic checks under
  the sanitizer matched 100%. Updated an
  incorrect arithmetic expectation and the
  deadline test for the new native argument.
  Lint and the affected tests passed, with the
  separate Hub payload check skipped in the
  worktree.
* Registration `24b4c1d3`, code `11969876`,
  `d28gmx2-results.json`, `d28gm-checked.json`,
  `d28gm-frozen.json`, `d28gm-results.json`,
  `launch/d28gmdiff.py`, `launch/d28gmx.cpp`,
  `launch/d28gmgrid.py`. 2026-12-29 Pacific.

## Before asking what the extra computation owes to learning

A policy that learns which features to compute
can also leave fewer unanswered questions.
A stronger solver might then appear to benefit
less from a final formula. Conversely, a
larger gain from a formula on a weak solver
could come entirely from more opportunities.
Compare the same requests and the same
attempts first.

* Use the training exclusions, no dev or test.
  Keep the 10% indexed reserve and the same
  10% joins, lazy search, cached calls and
  scheduling. Compare the fixed lifted menu,
  PCG prices learned on the verified practice
  solutions without new functions, and the
  original one-pass learner with 96 learned
  functions. Both learners see exactly the
  same verified practice and use the same
  optimizer. Run each with and without
  `--affine` at 10k, 100k and 400k attempts.
  Require every previous answer and original
  work counter to match within a pair.
  Independently regrade submissions. Record
  one bill including practice, fitting and
  deployment for scale. These timings alone
  cannot decide a fixed-cost winner.
* Report additional solves and mistakes as
  shares of all requests. On common blanks
  measure what each learner adds beyond the
  other strategies. Among extra correct answers
  using a learned function, what share do the
  other solvers also answer? Credit learning
  only for successes the weaker procedure
  misses. Count shorter fallback successes
  that survive, get replaced by an ordinary
  solution, or get lost at larger budgets.
* Predict that a fixed menu already gets
  at least half the extra solves at 100k,
  that the learner can still add 0.25
  points on common blanks over fixed, and
  that longer search absorbs a majority
  of the 10k gains. A different question
  is whether a more powerful search still
  benefits. At 400k require +0.25 points
  from the fit on the full learner, positive
  on 4+, at most +0.50 wrong and more added
  solves than mistakes before testing
  whether the formula pays for itself
  at a longer budget. Freeze this comparison
  independently of any later deployment.
  Prefix `d28gn`. 2026-12-29 Pacific.

## Most early gains move into the search itself

![The contribution of a final fit across search budgets](../reports/learning-value-20261221/where-formulas-help.png)

**Keep the formula as a short-search option.**
On excluded training sources its contribution
to the full learner fell from 1.12 points
[0.68, 1.62] at 10k to 0.49 [0.19, 0.85]
at 100k and 0.24 [0.05, 0.49] at 400k. At
400k it added 0.56 points on 4+ and 0.19
wrong. This misses the 0.25 point screen for
extending the fit to longer searches.

| Allowance | Search | Before | With fit | Extra wrong | Added on common blanks¹ | CPU² | Elapsed² |
|---|---|---:|---:|---:|---:|---:|---:|
| 10k | Fixed | 64.20% | 65.71% | 0.34% | 0.63% | 15.96% | 16.05% |
| 10k | Prices | 71.46% | 72.67% | 0.34% | 1.02% | 81.23% | 81.91% |
| 10k | Prices and functions | 72.14% | 73.26% | 0.39% | 0.93% | 81.91% | 84.91% |
| 100k | Fixed | 72.33% | 72.97% | 0.29% | 0.24% | 38.44% | 35.14% |
| 100k | Prices | 74.96% | 75.45% | 0.19% | 0.39% | 99.48% | 97.14% |
| 100k | Prices and functions | 76.38% | 76.86% | 0.19% | 0.34% | 100.00% | 100.00% |
| 400k | Fixed | 74.43% | 74.87% | 0.24% | 0.19% | 82.95% | 73.77% |
| 400k | Prices | 76.08% | 76.47% | 0.24% | 0.19% | 138.20% | 131.06% |
| 400k | Prices and functions | 77.69% | 77.93% | 0.19% | 0.15% | 138.82% | 134.02% |

¹ Share of all requests solved by the fit
when every search originally left them blank.
² Cost with the fit relative to the full
learner at 100k, including each exclusion's
practice, training and deployment. Single
timings, with the same verified practice for
both learners. Fixed search has no practice cost.

* **Who gets credit?** At 100k the solver
  without learning already found 50.00% of the
  full learner's extra successes through the
  formula and 70.00% by any route. Prices alone
  with the formula solved 80.00% of them.
  Only 20.00% of the extra successes used a
  learned function. Half of those were unique
  to the full learner. On common blanks the
  advantage over fixed was 0.10 points [0.00,
  0.25], below the prediction. The gains
  from learning show up chiefly in the
  programs found **before** the formula.
* **What survives?** Of the extra successes at
  10k for the full learner, 82.61% were solved
  at 400k without the extra step, 8.70% still
  used it and 8.70% became mistakes. The
  corresponding shares for fixed search were
  77.42%, 6.45% and 16.13%. A longer search
  can commit to a different answer first.
* Registration `07653595`, `d28gn-frozen.json`,
  `d28gn-verified.json`, `d28gn-results.json`,
  `launch/d28gnlive.py`, `launch/d28gnscore.py`.
  Original decisions and work counters matched,
  and independent grading passed. No dev or test.
  2026-12-29 Pacific.

## Before charging for learning as well as search

* Fix the full learner with the 10% reserve
  and final fit at 100k. The previous experiment
  gave fixed search as little time at deployment
  as the learner. Now let each competitor spend
  **the total cost**. Compare with prices alone
  and with the original fixed menu, both with
  the same reserve, fit and scheduling. This
  tests learning with the fit available to all.
  The preceding section tests the fit itself.
* Use warm builds, fresh processes and three
  rotations on the same training exclusions.
  Include the previous practice and optimization
  cost once per exclusion and the current
  deployment with grading. Sum exclusions and
  compare median CPU and elapsed. Start the
  price learner at 100k and fixed at 400k,
  both previously measured. Give price learning
  105k, 110k, 125k, 150k, 175k, 200k and double.
  Give fixed search 500k, 600k, 700k, 800k, 1M
  and double. Stop at the first covering medians
  based on clocks alone. Check agreement across
  rotations and regrade. Report the preceding
  budget and timing sensitivity.
* Predict the full learner leads the stronger
  covering control by at least 0.50 points with
  a positive 95% lower bound paired by source,
  gains on 4+ and at most 0.50 points more wrong
  against each. Require this before a frozen
  comparison of the **same** 100k learner on
  reused dev with total costs matched to these
  alternative learners. No dev or test now.
  Prefix `d28go`. 2026-12-29 Pacific.

## Learning beats spending the training cost on search

![Learning compared with the first search budgets to cover both clocks](../reports/learning-value-20261221/learning-or-more-search.png)

**Advance the comparison to reused dev.**
On excluded training sources the full learner
at 100k solved 76.86%. Prices alone at 125k
reached 75.60%, a gain of 1.27 points [0.20,
2.33] for the full learner. Fixed search at
700k reached 75.40%, a gain of 1.46 [0.15,
2.76]. Each solver had the same extra route
for lists and the same final fit. The price
learner used the same practice solutions.
Learning changes both the available operations
and the prices assigned to them.

| Full learner against | 4+ difference | Wrong difference | CPU | Elapsed |
|---|---:|---:|---:|---:|
| Prices at 125k | +2.67 [0.57, 4.70] | −1.51 [−2.59, −0.45] | −2.88% | −0.36% |
| Fixed at 700k | +3.51 [1.00, 6.08] | −2.87 [−4.22, −1.55] | −16.29% | −5.03% |

* Differences in percentage points with 95%
  intervals paired by source. Wrong includes
  all requests in the denominator. At the
  preceding budgets the price learner reached
  75.50% and fixed search reached 75.21%.
  Both already used more CPU and less elapsed
  time than the full learner. The conclusion
  holds on either side of the time boundary.
* Median CPU and elapsed include the original
  practice and fit once per exclusion and the
  current search and grading. We rotated the
  deployments. The comparison with prices is
  close on time. The full learner used between
  0.41% less and 0.53% more elapsed time across
  rotations. Every rotation favored the full
  learner on CPU and against fixed on both clocks.
* Independent regrade passed. Every rotation
  reproduced the submissions. Registration
  `1cfa3314`, `d28go-frozen.json`,
  `d28go-results.json`, `launch/d28gogrid.py`,
  `launch/d28gnlive.py`. No dev or locked test.
  2026-12-29 Pacific.

## Before asking what training pays for on reused dev

* Replay the same public one-pass solver at
  100k, with the 10% indexed reserve and
  optional fit, and require the prior programs
  and grades. Use the same original practice
  and the full learner's previously measured
  training cost. Train a prices-only learner
  with the same PCG settings on those verified
  solutions. Include its training charge.
  The third solver uses the fixed menu and
  pays no training. Give all the same search
  settings and fit.
* First covering CPU and elapsed medians,
  including grading, with three rotations.
  Give prices alone 100k, 105k, 110k, 125k,
  150k, 175k, 200k, then double. Give fixed
  search 150k, 200k, 250k, 300k, 350k, 400k,
  500k, then double. Advance each on time
  alone. Require replay and matching decisions
  across repeats.
* Predict at least +0.50 points against
  both longer searches, an improvement on
  4+ and at most +0.50 points wrong.
  Use 95% intervals paired by source. Separate
  the value of learning prices from the
  incremental value of functions. Require a
  positive lower bound against both controls
  for a clear gain from the full procedure
  at this budget. This tests a previously
  evaluated configuration on previously used
  dev sources. No tuning or locked test.
  Prefix `d28gq`. 2026-12-29 Pacific.

## Prices alone tie the full learner on reused dev

![Search at the first budgets to cover the cost of learning](../reports/learning-value-20261221/learning-cost-on-dev.png)

**The solve advantage on excluded training
sources did not carry to reused dev.** Prices
alone at 105k and prices plus functions at
100k both reached 66.83% overall and 42.00%
on 4+. Each solved 1.67% of all requests
that the other missed. The difference was
0.00 points [−1.47, 1.48]. The full learner
made fewer mistakes, 20.17% vs 21.50%, a
difference of −1.33 [−2.98, 0.17]. Neither
difference establishes an incremental benefit
from adding the library at this budget.

| Fixed search | Solved | 4+ | Wrong | CPU¹ | Elapsed¹ |
|---|---:|---:|---:|---:|---:|
| 400k | 65.83% | 41.33% | 23.50% | 97.73% | 85.72% |
| 500k | 65.67% | 41.00% | 24.00% | 110.29% | 97.22% |
| 1M | 65.50% | 41.67% | 25.00% | 200.80% | 175.50% |

¹ Relative to full learning, including practice,
fit, search and grading. The scheduled jump
from 500k to 1M substantially overshot. The
smaller fixed budgets are closer to equal cost.
The first price-only budget to cover both
medians used 101.76% CPU and 100.20% elapsed.
Compared with 105k prices, the full learner
ranged from 0.27% less elapsed to 1.02% more
across rotations. At 100k the price learner
already tied on solves at 98.92% CPU and
97.41% elapsed, with 21.33% wrong.

* With the 10% reserve and final fit for all,
  full learning led fixed 1M by 1.33 points
  [−1.02, 3.64] and reduced mistakes by 4.83
  [2.17, 7.47]. Against fixed 500k these were
  1.17 [−1.20, 3.51] and 3.83 [1.23, 6.39].
  Longer fixed search can change the answer
  and increase the chance of a wrong submission.
* Learning just the prices led fixed 1M by
  1.33 [−0.81, 3.57] and reduced mistakes by
  3.50 [1.04, 6.02]. Against fixed 500k these
  were 1.17 [−0.95, 3.37] and 2.50 [0.17, 4.89].
  All intervals are 95% paired by source,
  conditional on the studied policies.
* Reproduced the previous full learner exactly.
  All rotations agreed and regrading passed.
  Keep the established longer-budget comparisons
  separate. The locked test stayed closed.
  Registration `ba2782d1`, `d28gq-frozen.json`,
  `d28gq-results.json`, `d28gq-pairs.json`,
  `launch/d28gqgrid.py`, `launch/d28gqpairs.py`.
  2026-12-29 Pacific.

## Before looking for the missing term in a sum

A method that fits two computed features misses
expressions like **x + 2y − z** when none of
their sums appear in search. Try guessing one
term from the values that the learned solver
found cheaply. Its coefficient can remain
unknown. With that term fixed, finding the
other two takes the same kind of matching as
[the two-column fit](#before-matching-two-columns-by-their-unexplained-variation).

* For each guessed column remove the span of
  the constant, the target and the guess from
  every other column. In exact integer arithmetic
  use independent rows to eliminate one coordinate
  at a time. Match proportional nonzero remainders
  by their signed primitive direction. Fit only
  full rank triples with nonzero contributions
  from all three features. Reject fewer than
  five distinct observed triples. Compare to
  exhaustive solution on synthetic charts before
  truncation. Keep the cheapest eight distinct
  directions per bucket after removing the constant
  and guess. Scalar broadcast and list features
  compete separately as in the pair fit.
* On the previous training charts after the
  two-column fit with the twice-price limit,
  keep all existing answers. Use the eight
  cheapest distinct feature directions as guesses.
  Compare reading raw inputs, one cheapest guess,
  four, and eight random directions (seed 0).
  Keep the solver's cost for every feature.
  Add the previous operation and parameter fees
  for both sums, coefficients, offset, denominator
  and mapping over lists. Prefer the cheapest fit.
  Compare the previous twice-price ceiling with
  2.5 times, three times, no ceiling and requiring
  integer coefficients. Primary is 2.5 times
  the highest column price. Verify shown cases,
  freeze proposals, then independently regrade.
* Predict that more terms increase overfitting.
  To pay for a live version require at least
  0.25 points over the earlier fit on excluded
  training sources with 10% indexed reserve,
  a positive gain on 4+ and at least as many
  added successes as errors. Also report ordinary
  search on excluded and training tune.
  Require a gain over raw and random for credit
  to choosing a term by learned prices. These
  controls share the learned chart. If no rule
  passes but perfect selection among retained
  proposals adds half a point with the reserve,
  consider learning to choose among them. No
  dev or locked test. Prefix `d28hb` in the same
  directory. 2026-12-29 Pacific.

## A third feature mostly adds wrong answers

![Additional correct and wrong submissions from three features](../reports/learning-value-20261221/guessing-one-term.png)

**Keep the two-feature limit.** On excluded
sources with 10% reserved for indexed search,
solves rose from 76.86% to 76.91% and 4+
from 63.62% to 63.76%. The primary solve
gain was 0.05 points [0.00, 0.15] with
0.24 points more wrong. Raw arguments as
guesses gave the same rates as one, four or
eight cheapest guesses. Random guesses added
nothing. No evidence for credit to the price
order over using an input.

* With the reserve, additional correct and wrong
  shares were 0.00% and 0.05% with the twice-price
  ceiling, 0.19% and 0.73% at triple, 0.05%
  and 0.19% requiring integer coefficients at
  the primary price. Unrestricted price gave
  77.20% solved, a gain of 0.34 [0.10, 0.66]
  points alongside 2.00 points more wrong.
  Even perfect choice among retained proposals
  offered 0.44 points, including 0.10 from lists.
  No live comparison or selector.
* On ordinary excluded search the primary rule
  added 0.05 points and 0.29 more wrong. On
  training tune it made no change. Even without
  a price ceiling, all retained additions failed
  on tune.
* Checked exact matching against exhaustive
  determinant solutions before truncation.
  Replayed signed coefficients, list and scalar
  arguments and offsets. Kept up to eight proposals
  per method, verified all shown examples,
  froze and then independently graded. Reproduced
  every baseline rate. This comparison uses the
  earlier frozen charts and omits the bill for
  matching. No dev or locked test. Registration
  `b492d998`. See `d28hb-frozen.json`,
  `d28hb-checked.json`, `d28hb-results.json`,
  `launch/d28hbgrid.py`, `launch/d28hbfit.py`,
  `launch/d28hbscore.py`. 2026-12-29 Pacific.

## Before learning a cycle from sparse answers

A [cycle in the changes](traced-programming-state-transitions.md#learning-a-cycle-in-how-the-updates-change)
extrapolates from a small dense grid. Can
search reuse this idea with only the sparse
examples in the original synthesis problem?
If a change repeats every p steps, the answer
is a function of the remainder plus a fixed
gain per complete cycle. Differences between
two observed inputs with the same remainder
give the gain even when very far apart.

* Start with the same archived training
  columns from ordinary, indexed reserve and
  tune after retaining all ordinary answers
  and the accepted single and pair formulas
  with the twice-price rule. Score the same
  excluded sources and tune. Never use grades
  to select a proposal. No dev or test.
* For each varying scalar column or aligned
  flat list, fit periods from two through
  sixteen and a shared integer gain. Require
  observations of every remainder, two
  distinct inputs per remainder, and agreement
  on every row. Try the signed or absolute
  argument, including period one in the
  absolute case. Emit ordinary stack programs.
  Check all shown answers, rank by search
  price plus the cost of operations and the
  signed binary parameters as before. Freeze
  separate choices with only raw inputs,
  signed only, no final price limit and
  within twice the highest retained price.
* Report looser fits requiring just two extra
  distinct inputs beyond the period, and the
  minimally determined fit with one extra.
  Include an optimistic diagnostic with
  perfect choice among the best fits for
  each period and input type. Count all costs
  and all wrong offers in the decision.
  Predict a small opportunity on list answers.
  Require 0.20 points of extra recovery on
  excluded indexed tasks, more correct than
  wrong additions on both excluded archives
  and positive gain on tune before timing.
  Abandon if even the diagnostic offers little.
  Prefix `d28ht`. 2026-12-29 Pacific.

## Sparse examples give little evidence for a cycle

![Gains and mistakes with sparse cycle fits](../reports/learning-value-20261221/sparse-evidence-for-cycles.png)

**Keep the existing formulas.** On indexed
search even the optimistic choice among the
retained proposals adds only 0.10 points.
The strict rule adds 0.05 points [0.00, 0.15],
all from a period of one on magnitudes. This
is an absolute value and a linear fit on an
intermediate list. It gives no evidence for
a longer cycle. Fitting raw inputs alone
recovered nothing.

| Fill remaining blanks | Ordinary | Indexed | Indexed wrong | Tune | Tune wrong |
|---|---:|---:|---:|---:|---:|
| Retain earlier answers | 76.62% | 76.86% | 17.88% | 76.29% | 18.21% |
| Strict with a price limit | 76.67% | 76.91% | 17.88% | 76.29% | 18.56% |
| Strict without the limit | 76.67% | 76.91% | 18.07% | 76.29% | 18.90% |
| Two extra arguments | 76.72% | 76.96% | 19.43% | 76.29% | 19.59% |
| Just determined | 76.77% | 76.96% | 20.41% | 76.29% | 20.96% |

* Every fit required all remainders and
  an integer gain. Strict required at least
  two distinct arguments per remainder. The
  last two rows have no price limit. Even
  the minimal rule within the limit added
  only 0.05 points to indexed search and
  0.34 points of wrong answers.
* All figures keep the earlier training
  comparison and include the whole request
  distribution. Intervals resample by source.
  The sweep tried 205.08% as many periods as
  completed columns on remaining indexed
  questions. A live cost comparison is
  unwarranted at these gains.
* The first smoke test imported a superseded
  list constructor and failed on a synthetic
  check. The corrected run verified both list
  and scalar compilation. Replaying the earlier
  study with its recorded implementation
  reproduced 100.00% of its frozen proposals.
* Registration `8c4946f8`, `d28ht.log`,
  `launch/d28htunits.py`, `launch/d28htfix.py`,
  `launch/d28htscore.py`, `launch/d28htverify.py`,
  `d28ht-prior.json`, `d28ht-frozen.json`,
  `d28ht-checked.json` and `d28ht-results.json`.
  2026-12-29 Pacific.

## Before moving the specialized solver earlier

[Early proposals on training tune](traced-nested-languages.md#stable-early-answers-leave-little-work-to-save)
suggest a potential saving on expensive
requests. A formula fitted from a short search
was rare but often sufficient. Does this
replicate away from tune? This asks when to
invoke a faster specialist during a general
search. The earlier [comparison on answered
questions](#keep-existing-answers-when-a-simple-formula-also-fits)
tested whether to change a final answer.

* Use the previously frozen 10k and 175k
  `d28ui` reference searches with compiled
  loops, early prediction, indexed and affine
  proposals on excluded training sources.
  Regrade. Apply the frozen stopping model
  from each training complement to each 10k
  formula. Simulate adopting it when that model
  accepts and using the full 175k answer
  otherwise. Compare all formulas and only
  single-column formulas, with and without
  the risk check. As a comparison also try
  accepting answers to inferred subquestions
  on the same terms and the union of the routes.
* Give the decision **free access** to the
  early proposal. Substitute its measured search
  cost where accepted and leave others unchanged.
  This is a diagnostic of the opportunity for
  a single search with suspension, not timing
  that implementation. Also report the cost
  of running a fresh short search for everyone.
  Track selected fraction, changes on the same
  requests, attempts, executions and recorded
  search CPU. Pair 95% intervals by source.
* Expect at least 4% of executions saved at
  no net solve loss with the accepted formulas.
  Require that plus 3% of recorded search CPU,
  at most 0.1 points lost at length 4+ and
  at most 0.1 points more wrong before a live
  prototype. Check the same rule on the other
  selections. No dev or locked test. Evidence
  in `checkpoints/learning-value-20261221/`,
  prefix `d28wd`, 2026-12-30 Pacific.

## Early decomposition has more promise than an early formula

![Optimistic savings with suspension and cost with restart](../reports/learning-value-20261221/where-an-early-specialist-could-help.png)

**Test suspending the main search.** On
excluded training sources, accepting any early
answer from an inferred subquestion passed
the screen. So did accepting either type.
The primary early formula rule failed.
Restarting made every alternative more
expensive.

| 10k offer | Accepted | Solve change | 4+ change | Executions | Search CPU with suspension | Search CPU with restart |
|---|---:|---:|---:|---:|---:|---:|
| Formula by risk | 1.17% | −0.05 | −0.14 | −4.58% | −3.87% | +15.12% |
| All formulas | 1.27% | −0.10 | −0.28 | −4.92% | −4.12% | +14.78% |
| Single column | 0.83% | 0.00 | 0.00 | −3.33% | −2.57% | +16.57% |
| Inferred by risk | 0.44% | 0.00 | 0.00 | −1.79% | −2.01% | +17.10% |
| All inferred | 1.66% | +0.19 | +0.28 | −4.51% | −3.79% | +13.73% |
| Either | 2.92% | +0.10 | 0.00 | −9.43% | −7.91% | +8.73% |

* Changes in solve rate in percentage points
  relative to full 175k at 77.20%. The primary
  difference had a 95% paired interval
  [−0.15, 0.00]. All inferred gave [0.00, +0.44]
  and either gave [−0.15, +0.38]. Wrong answers
  fell 0.19 and 0.10 points respectively.
  On the inferred offers alone, 85.29% solved
  early and 73.53% after waiting.
* The inferred route solves a filter or a
  list's length and items. Suspension optimistically
  charges nothing for checking the early route
  on continuations. It assumes the pair of
  searches has a shared prefix, even though the
  backward checkpoints differ. The restart
  calculation charges all of that extra work.
  Neither figure measures a live decision.
* Verified fold exclusions, archive digests,
  attempt limits and all grades. No new
  search, dev or test. Registration `74884512`,
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28ui-frozen.json`, `d28wd-results.json`
and `launch/d28wdgrid.py`.

## Before asking a specialist while the chart is live

Can a general search hand off to a narrower
learner without losing its work? Test this
inside the existing backward checkpoint of
the [public solver](../docs/GUIDE.md#learn-when-to-accept-an-early-answer).
That checkpoint is later than the 10k
diagnostic and sees a different chart.

* At 175k, after the early backward check
  misses or declines, try the indexed
  decomposition with up to 1k attempts taken
  from the existing reserve for that route.
  Use the same prices on the new requests.
  Accept any verified fit to the shown
  examples. On a miss resume the existing
  forward chart, retaining the normal final
  indexed search with its remaining reserve.
  Also try using the entire indexed reserve
  there. A failed check always costs work.
* Primary combines the 1k check with fitting
  a formula on the current forward chart if
  the inferred answer is unavailable. Require
  the normal shown-example replay before
  acceptance. Compare the 1k indexed check
  alone, the formula alone, full indexed
  alone and the original engine with the
  extra checks off. Preserve the old early
  stopping predictor. Use the same frozen
  fits on excluded sources. No other change
  to limits or grading.
* Reproduce the original answers, budgets
  and work with the probe disabled. Verify
  all grades and that subsearch attempts
  are paid. Check the live cost against
  original deployment in fresh processes
  using a warm native build. Record solver
  work and both CPU and elapsed including
  setup and grading. Expect 5% lower CPU
  with no solve loss. Repeat rotating the
  order if CPU savings reach 3% with no
  solve loss, at most 0.1 points lost at
  4+ and at most 0.1 points more wrong,
  or if a solve gain of 0.25 points or
  more costs less than 3% on both clocks.
  For a replicated saving require both
  deployment clocks improve before paying
  for the full job. No dev or locked test.
  Prefix `d28we`, 2026-12-30 Pacific.

## Pausing for a subquestion recovers some answers

![Live deployment of an early specialist](../reports/learning-value-20261221/asking-a-specialist-without-restarting.png)

**The live combined check saved time but lost
solves.** It saved 4.77% CPU and 6.03% elapsed
with −0.05 points [−0.39, +0.29] overall and
−0.42 at length 4+. Asking only the inferred
question at 1k produced +0.24 points [+0.05,
+0.48] with no lost solves. Its unrounded
gain of 0.244 missed the 0.25 threshold for
repetition at higher cost. No variant passed.

| Check | Solved | 4+ | Wrong | Executions | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Public | 77.20% | 64.61% | 18.27% | — | — | — |
| Prototype disabled | 77.20% | 64.61% | 18.27% | 0.00% | +1.17% | −0.65% |
| Inferred 1k | 77.45% | 65.03% | 18.02% | −3.06% | +1.92% | −0.04% |
| Inferred with full reserve | 77.25% | 64.61% | 18.22% | −4.61% | −0.11% | −2.50% |
| Formula | 76.96% | 64.04% | 18.51% | −9.37% | −4.11% | −5.41% |
| Inferred 1k then formula | 77.16% | 64.19% | 18.31% | −11.47% | −4.77% | −6.03% |

* The 1k subquestion returned an early
  answer on 1.17% of requests. On that slice
  it solved 87.50% versus 66.67% for public.
  The formula alone returned on 3.02%, solving
  only 37.10% there versus 45.16%. The new
  checkpoint sees a different set of questions
  from the diagnostic. This suggests different
  stopping criteria for the specialists.
* The disabled prototype reproduced all
  ordinary programs and work. Verified that
  probes and retries together fit the original
  175k budget. Checked original early decisions
  and regraded. Intervals pair sources. The
  deployment cost sums fresh-process runs with
  warm builds across training exclusions and
  includes startup and grading. Single timings
  are noisy. No dev or locked test. Registration
  `376799eb`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`,
see `d28we-frozen.json`, `d28we-results.json`.
In `launch/` see `d28welib.py`, `d28we-pause.cpp`,
`d28weentry.py`, `d28wecell.sh`, `d28wegrid.py`
and `d28wescore.py`.

## Before deciding whether to trust the formula

The costs and success rates of these specialist
answers differ. Can a rule learned to stop on
one kind of answer predict whether a different
specialist deserves to stop search?

* Keep the early 1k subquestion on eligible
  requests. On its failure, or where the question
  is unavailable, try the same formula. Primary
  accepts it only when the [stopping predictor](traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
  would accept its expanded program. It was
  trained on backward answers. No new fit or
  threshold. Keep the full ordinary continuation
  after rejection, including the final formula.
* Compare taking only single-column proposals
  as in the replay, their intersection and union
  with the risk check. Also use a simple
  description length control. Accept if the price
  in twice natural log units is no greater than
  encoding the distinct shown output strings as
  UTF-8 literals at eight bits per byte. This
  proxy ignores order and repeats. Compare to
  the unchanged public search. Verify choices
  against the preceding all-or-none runs,
  contributions to the attempt cap and grades.
* Apply the same live scheduling and exclusions.
  Predict a gain of 0.2 points over accepting
  everything, without losing solves relative to
  public, at least 3% CPU saved and no increase
  in elapsed. Require no loss overall or at 4+
  versus public, at most 0.1 points more wrong,
  and either 3% saved on both clocks or a gain
  of 0.25 points with both clocks within 2%.
  For evidence of transfer require the learned
  rule to improve solves over the unconditional
  rule and match or beat the simple single-column
  rule in solves. Test alternatives under the
  same cost and solve screen, repeating a winner
  in rotated order. This is exploration on
  reused training exclusions. No dev or locked
  test. Prefix `d28wf`, 2026-12-30 Pacific.

## Before repeating the passing live checks

The simpler single-column rule and its
intersection with the stopping predictor
passed the accuracy screen with no lost
solves. The union passed the savings screen.
Repeat all three alongside the public solver,
rotating method order and fold order in
fresh processes. Use three rotations. Compare
median CPU and elapsed for the complete
deployment across folds. Require exact work,
decisions and grades against the initial
runs. Use the same cost criteria on these
medians. Prefer the simpler single-column
rule over the intersection at equal solves
if both pass. Prefer a gain with a positive
lower bound by source over a saving alone.
Before testing on dev account for practice,
training, grading and the build, then compare
to extra search at matched or greater cost.
Prefix `d28wg`, 2026-12-30 Pacific.

## A formula using one computed value passes the training screen

![Early decisions on the excluded training sources](../reports/learning-value-20261221/which-early-formulas-to-trust.png)

**Try the 1k list subquestion, then accept
only a formula using one computed value.**
This reached 77.50% from 77.20%, a gain
of 0.29 points [+0.10, +0.54] with no lost
solves. At 4+ the gain was 0.42 points
[0.00, 0.98]. The learned predictor for
backward answers helped over taking every
formula, but fell short of this simpler rule.
It did not pass the transfer criterion.

| After asking the subquestion | Solved | 4+ | Wrong | Executions | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Public, no subquestion until the end | 77.20% | 64.61% | 18.27% | — | — | — |
| Use the stopping predictor | 77.40% | 64.75% | 18.07% | −7.18% | −2.70% | −3.69% |
| One computed value | **77.50%** | **65.03%** | **17.97%** | −5.42% | −1.08% | −3.00% |
| Require both checks | 77.50% | 65.03% | 17.97% | −4.86% | −0.81% | −2.89% |
| Accept either check | 77.40% | 64.75% | 18.07% | −7.74% | −2.17% | −4.11% |
| Cheaper than literal outputs | 77.16% | 64.19% | 18.31% | −11.47% | −6.70% | −7.81% |

* The chosen rule stopped on an early list
  answer on 1.17% of requests and on a
  formula on 0.78%. It spent 0.21% of
  baseline attempts on the list probe and
  used 7.04% fewer attempts overall. Most
  of the gain was available from the list
  probe alone. The constraint on the formula
  limits how many values the solver can
  combine to interpolate shown answers.
* The predictor alone gained 0.19 points
  [−0.05, +0.48] over public and 0.24 over
  taking every formula. It and the literal
  control missed the screen. Their clock
  readings are single runs. Others use
  medians over rotated orders with warm
  builds, summing fresh deployments and
  grading across folds. Reproduced the
  decisions, work and grades on every repeat.
  Shared practice and training. Intervals
  pair by source. These are repeatedly used
  training exclusions. No dev or locked test.
  Registered in `33ecdabb` and `a1e4af15`,
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`,
see `d28wf-frozen.json`, `d28wf-results.json`,
`d28wg-results.json` and `launch/` scripts
`d28wfentry.py`, `d28wfgrid.py`, `d28wfscore.py`
and `d28wgtime.py`.

## Before offering early completion in the public solver

* Add an opt-in checkpoint after a missed
  or declined early backward answer. Ask
  the existing indexed solver with up to 1k
  attempts from its reserve. Accept a shown
  fit. Otherwise try the formula using one
  completed expression. On a miss, resume
  the saved search. Leave its final formula
  unrestricted. Reduce any later list
  budget by the actual attempts spent.
  Never recurse through the checkpoint.
* Test the callback, continuation, accounting
  and error paths. At 175k on the same
  excluded training sources require exact
  programs, work and grades against the
  private single-column run and unchanged
  baseline behavior with the option off.
  Measure a new search build and repeat
  warm deployment, rotating order. Require
  both median clocks within 2% of public
  with the option off to continue.
* If this passes, compare on reused dev at
  175k against the same learner without
  the option and against 200k without it.
  The latter buys more search than the
  estimated savings. Use the public loop
  compiler in all three. Hold practice at
  100k, fit the same policy and stopping
  rule. Pay for practice, fitting, grading,
  startup and search, also show the cost
  with one shared search build charged per
  job. Rotate order, compare medians. Check
  ordinary answers against the previous run.
  Expect a small positive gain with at most
  0.1 points more wrong. Change the default
  recommendation only with a positive lower
  95% bound on the paired gain against 175k,
  no loss at 4+, no higher median cost on
  either clock and no fewer solves than the
  more expensive control. No other limits
  or locked test. Prefixes `d28wh`, `d28wi`,
  2026-12-30 Pacific.

## Early completion trades away solves on reused dev

![Paired deployment and whole-job comparison](../reports/learning-value-20261221/early-completion-on-traced-dev.png)

**Keep the [combined learner](../docs/GUIDE.md#learn-when-to-accept-an-early-answer)
with `--compile-loops` at 175k and leave
`--early-completion` off.** The public option
reproduced the prototype on excluded training
sources. On reused dev the gain reversed.
The change in solve rate was −0.50 points
[−1.16, 0.00] and −0.67 [−1.77, 0.00] at
length 4+. It lost 0.50% of all requests
and recovered none. Wrong answers increased
by 0.50 points. Buying more attempts instead
at 200k changed some programs but left
every solve decision the same as at 175k.

| Reused dev | Solved | 4+ | Wrong | Executions | Whole CPU | Whole elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Continue to 175k | **67.83%** | **43.67%** | 20.67% | — | — | — |
| Early completion at 175k | 67.33% | 43.00% | 21.17% | −4.35% | −1.98% | −1.25% |
| Continue to 200k | 67.83% | 43.67% | 20.83% | +10.75% | +4.70% | +4.05% |

* The early list answer stopped 1.83% of
  requests and the formula stopped 0.83%.
  Deployment CPU fell 3.53% and elapsed
  fell 3.25%. Job medians include a fresh
  100k practice run, learning and deployment
  with grading, in rotated order with warm
  builds. Charging one search build per
  job with the probe build warm left 1.87%
  and 0.90% savings. On training exclusions
  the public option reached 77.50% versus
  77.20% with deployment savings of 2.73%
  and 2.83%.
* [Search](../experiments/traced_fragments/search.cpp)
  offers a copy of a formula after restoring
  the chart. [The runner](../experiments/traced_fragments/run.py)
  charges nested searches against the list
  reserve and returns to the same chart on
  failure. The option requires offline
  early joins, indexed search and formula
  completion. It changes no default.
* Checked exact submissions, costs in search
  units, early predictions, practice and policy
  fits. Regraded all answers. Reproduced the
  previous ordinary solver and the prototype
  including the work spent on failed probes.
  Intervals pair by source. The full corpus test
  skipped for missing payloads in the worktree.
  Checked train and dev hashes, split membership,
  sizes and disjoint sources separately. A
  launcher syntax error stopped before any dev
  run. Fixed and reran. Locked test closed.
  Registered in `32b16e19`, code `75972d6b`,
  2026-12-30 Pacific.

See `d28wh-build.json`, `d28wh-frozen.json`,
`d28wh-results.json`, `d28wi-full.json` and
`d28wi-results.json` in
`checkpoints/learning-value-20261221/`.
In `launch/` see `d28whgrid.py`, `d28whscore.py`,
`d28wigrid.py` and `d28wiscore.py`.

## Before separating changes in practice and changes in requests

A decision to stop can only help when a
different final prediction would be worse.
Measure how often that comparison survives
a change in what the learner has seen.

* First use only the frozen training exclusions
  and dev comparison above. Compare the rate of
  early exits and the gains and losses per
  request. Give the training bands the same
  weight as in dev. Predict this does not
  reverse the change. Check the range of effects
  across the training folds. Describe errors
  by route without changing any rule based on
  dev. No new dev queries or test.
* On training tune only, run the identical 175k
  comparison, once per excluded-source fit and
  once with all practice. The same tune requests
  are outside every fit. Measure transfer of an
  early exit, its program and the incremental
  correctness of taking it versus continuing.
  Compare agreement on ordinary submissions
  and the share of requests where both solve,
  just one solves, or neither solves when
  practice changes. Verify programs and work
  and group paired intervals by source.
* Expect less than 75% of early exits under
  full practice to submit the same early program
  on average with partial practice. If gains
  change sign or vanish, require a comparison
  on identical requests with multiple fits
  before extrapolating small deployment gains.
  If ordinary submissions also differ in solve
  status on at least 3% of requests on average,
  investigate whether the variation itself can
  teach the learner, starting from the choice
  of functions and their prices. This is a
  transfer diagnostic. All models are prefit.
  Prefix `d28wj`, 2026-12-30 Pacific.

## Different practice on identical requests

![Which effects last when the requests stay fixed](../reports/learning-value-20261221/same-requests-different-practice.png)

**The length mix explains little of the
reversal.** Giving the excluded sources the
dev distribution over reference length bands
reduced the solve gain from 0.29 points to
0.21. Every training fold gained, from 0.15
to 0.44 points. All losses on reused dev
came from early list answers. No change
came from the reduced reserve on a later
retry. This describes what changed. It does
not identify why those answers were wrong.

On identical training tune requests the
ordinary full learner reached 77.32%.
Averaging fits on partial practice gave
75.95%. Early completion left every solve
decision unchanged with every fit. Starting
from an early exit for full practice, a
partial fit exited by the same method 81.48%
of the time and returned the same early
program 66.67% of the time.

| Ordinary search on tune with changed practice | Request share |
|---|---:|
| Both correct | 75.14% |
| Only full practice correct | 2.18% |
| Only partial practice correct | 0.80% |
| Neither correct | 21.88% |

* Ordinary answers agreed exactly including
  abstentions on 79.50% [75.89%, 82.97%].
  Solve status differed on 2.98% [1.64%,
  4.47%], just below the 3% threshold for
  pursuing variation across fits. Use the
  same requests under multiple fits to
  stress-test small gains before moving to
  dev. Agreement on sparse early proposals
  alone says little about incremental accuracy.
* Averaged fits within request before pairing
  source groups. The fits share practice data.
  Checked training separation, work, early
  decisions and independent regrades. Used
  frozen earlier comparisons for excluded
  sources and dev. No new dev or test calls.
  Registered in `868dd96d`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28wj-frozen.json`, `d28wj-results.json`,
`launch/d28wjgrid.py` and `launch/d28wjscore.py`.
