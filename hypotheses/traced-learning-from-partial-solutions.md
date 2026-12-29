# Can the solver learn from close calls on the current problem?

## Before observing partial fits, 2026-12-21 Pacific

Instead of waiting until after a solution, use evidence
available in an unsuccessful prefix of a search. A procedure
that already works on part of the input set may contain
useful calls. If all it did was return a common answer by
chance, boosting it can be harmful. Try measuring how much
better it did than expected from its own search distribution.

[Probe](https://arxiv.org/abs/2010.08663) learns a grammar from
partial solutions. The [credit experiment](traced-operator-credit.md)
rewarded new values regardless of the goal. Try to learn which
feedback predicts the final program on top of the existing
trained policy, using the same operations and no hand-coded
closeness for any particular type. Unlike the
[selector](traced-behavioural-evidence.md), change which
programs get tried before the first answer. No invented
output labels, reference code or grades at deployment.

* First use an eager prefix of 256, 1024 or 4096 forward
  attempts at the prices predicted for this request.
  Submit a full match immediately. For the rest, measure
  how often proposals containing an operation match a subset
  of the desired examples. Track distinct operations in
  the program and the final operation separately, including
  complete constant columns. Also measure matches against
  shifted answers as a control for outputs that are easy
  to hit. Record cheapest witnesses for different matched
  subsets. Never use the grading pairs to compute these
  features.
* Check whether the prefix helps predict the words of a
  verified solution. Use only the mining archive of the
  [corrected model](traced-counterexample-teacher.md). On
  tune, use the corresponding program targets when the
  ordinary continuation found a verified solution. Any
  target without an ordinary expression tree needs separate
  treatment and does not enter this diagnostic. Measure
  paired change in log loss relative to the starting model.
  Compare a common logit bonus for any calls in the best
  partial fits with a contrast against the shifted targets
  and a shared learned linear correction. Try bounded
  discounts of 1, 2 or 4 cost units or attenuate the fitted
  correction by half. Avoid re-learning the popularity of
  the most frequently attempted operations. Compare to just
  learning from visitation and word prices, including
  controls that ignore which answers matched. Keep the
  dictionary fixed. Use the original starting prices in
  any control for which the prefix supplies no evidence.
* Test promising rules at 10k and 50k total attempts on
  tune. The prefix comes out of the same budget. Include
  repricing, restarts, prefix work and verification in the
  timed cells. Use the unchanged delayed execution and
  10% joins for the remainder. Compare the original,
  the identical restart at original prices and updates
  using partial credit. Check full solves and longer
  problems separately. Include the cost of the prefix
  even when a restart repeats work. Where a simpler rule
  is cheaper, give it 25%, 50%, then 100% extra work as
  needed to cover CPU and elapsed. Keep process, native
  binary and clock controls the same. Recheck close or
  noisy timing comparisons in both orders.
* Predict a reduction in log loss for the real signal.
  Stop the supervised variant if it cannot outperform
  the price and visitation baseline on tune. Regardless
  of proxy quality run at least the unsupervised rules.
  For advancement require at least a point above the
  covered ordinary and restart controls on one budget
  with a positive change at 4+ steps, no more than
  half a point lost at the other cap, or 15% lower
  CPU and elapsed with no solve loss. Attribute a gain to
  partial solves only if it beats ignoring the matches.
  Verify any gain on excluded training groups with
  disjoint fits and a paired source interval before
  planning a dev comparison. Do not fit on tune, dev or
  test. Keep raw evidence, provenance and pilot sources
  in `checkpoints/learning-value-20261221/`.

A broader reason to try this is that a system which can
extract feedback from its own unsuccessful exploration
can adapt even on the first encounter with a new task.
It cannot assume that every partial agreement is progress.

## The best partial fits carry information

On tune, restrict the diagnostic to verified 50k paths
missed by the prefix. Compare mean per-program word log
loss, normalizing by operation count. Prices use the same
integer rounding and clipping as deployment before
converting them to probabilities. The real and rotated
versions both count the first cheapest program for each
subset of shown pairs it matches. Prefer operations that
occur in a witness for any of the largest matched subsets.
The contrast omits operations also preferred by the
rotated control. The fitted rules use a shared logit
correction with L2 penalty 16, fitted only on mining
paths still missing after the prefix. The existing price
learner saw these mining paths, so this residual may not
transfer to a new distribution of misses.

| Change in log loss | 256 | 1024 | 4096 |
|---|---:|---:|---:|
| Visitation and price fit, half strength | +1.62% | +0.75% | +1.00% |
| Also match histograms, half strength | +0.91% | −0.56% | −1.70% |
| Also rotated histograms, half strength | +0.83% | −0.79% | −1.66% |
| Largest subset, two price units | −2.18% | −2.17% | −4.11% |
| Largest subset, four units | −2.55% | −2.03% | −5.80% |
| Rotated subset, four units | +1.71% | +1.83% | +3.25% |
| Contrast, four units | −1.94% | −1.47% | −5.32% |

**The untrained rule is strongest here.** At 4096 the
diagnostic still includes 18.60% of verified tune paths.
It does not tell us how often adaptation will change the
first answer. Try the ordinary and shifted best partial
fits with the matched discount, the contrast, and the
half-strength fitted predictor and visitation control.
At 256 and 4096 take the four-unit discount, at 1024 use
two units. Keep both ordinary and same-prefix restart
controls. The supervised fit at 256 loses to the starting
model, so drop it there.

See `launch/{local-src/,local.py,partial-signal.sh,lc-prep.py,lc-fit.py}`,
`lc-prefix.npz`, `lc-prep.log` and `lc-fit.json`.

## More predictive information can leave too little search

Traced tune, with the prefix charged inside the budget.
The word discount is four price units for 256 and 4096
attempts and two units for 1024. The fitted corrections use
half strength. The columns marked 4+ include longer tasks only.

| Rule | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% |
| Restart at 256 | 71.48% | 59.29% | 73.88% | 64.60% |
| Best at 256 | 72.16% | 60.18% | 74.57% | 65.49% |
| Contrast at 256 | 72.51% | 61.06% | 74.57% | 65.49% |
| Contrast at 1024 | 71.48% | 59.29% | 74.23% | 64.60% |
| Contrast at 4096 | 71.13% | 59.29% | 73.54% | 63.72% |
| Fitted at 4096 | 69.76% | 55.75% | 73.54% | 63.72% |

The strongest change in the diagnostic came from longer
prefixes. Their effect on full search was neutral or negative.
The strongest solve result comes from very early feedback.

Reordering and repeating the comparison, the contrast at
256 has median overheads of 12.75% CPU and 21.87% elapsed
at 10k, 4.28% CPU and 10.55% elapsed at 50k. The original
policy at 25% more attempts gives 71.82% and 74.57%.
This already cuts the advantage below a point. Extend to
the remaining cost controls before interpreting speed.
The final 50k restart timing in the reverse order was
interrupted, with no memory kill in the unit log.
Preserved the partial output, reran it under the same
cap and counted only the completed run. The replicated
paths, grades and charges agree with the original cells.
Independent replay agrees throughout.

See `launch/{local-tune,repeat-local,finish-local}.sh`,
`launch/{lc-check,lc-rotcheck}.py`, `lc{10,50}-proof.json`,
`lr-proof.json`, `interrupted-lr-3-50_256restart/` and
`audit-{lc10,lc50,lr}.json`.

### Completing the cost controls

The first clear covering runs in the longer block give
15k vs 10k and 75k vs 50k. Repeating with the contrast as
a common timing reference, ordinary search uses 23.25%
more CPU and 17.26% more elapsed at 15k than at 10k.
The contrast uses 7.16% and 14.78% more. The original and
restart both score 72.16% at 15k and 74.57% at 75k.
At double the original budgets these become 72.85% and
75.26%. No promotion. The contrast gains at most 0.35 points
at covered cost and at 50k it loses 0.88 points on 4+ to
the 75k control. Replay checks passed for every cell.
See `launch/cover-local.sh`, `audit-lx.json`, `lx-proof.json`.
The CPU cost measured at equal attempts also argues for
ways to use partial results without a restart.

## Before changing priorities without restarting

A [false shortcut](traced-learning-orders.md#random-validation-confuses-counting-with-presence)
can match most examples just because they are
common. A program predicting a hard example might
be more informative than one matching several
easy ones. Try estimating which examples **the
current search** finds hard. Can the solver
learn from its partial successes without losing
the work that produced them?

* Use the [one-pass practice policy](traced-selective-verification.md)
  at 100k from `d28ax0-pcg`. On training tune
  only, keep its functions, cached calls, type
  delays, lazy columns and 10% backward allowance.
  Once, at the next cost boundary after at least
  256 forward attempts, inspect the computed
  columns already kept by the solver. No eager
  work or restart. For each subset of questions
  answered correctly, keep the first cheapest
  fragment that answers exactly that subset.
* Score a subset by summing the negative log
  fraction of columns matching each of its
  answers. Add one to numerator and denominator.
  Credit all operations in its witness tree if
  the subset is tied for best positive score.
  Make the same calculation after cyclically
  shifting the desired outputs, including a
  separate estimate of frequency. Favor only
  operations credited on the real goal but
  absent from the shifted winners. Compare
  against using the number of matches as the
  score, dropping the contrast, and favoring
  the shifted winners alone. Also try a later
  update at 4096 for both contrasted methods.
* Bring favored applications forward by up to
  four price units. Keep the initial price of
  every computed or pending result. Require a
  minimum operation price of three, and ensure
  that no new consumer could need an operand
  before it is available under the original
  delays. On changing the price, try every
  newly due combination, once and in order.
  Keep the original backward priorities. Check
  disabled parity with stock, promotion with
  a small independent enumeration, charges and
  independent grading. Every job pays for its
  own adaptation.
* Expect a larger effect early. Test 10k and
  100k attempts. Require at least half a point
  higher mean solve rate over the two budgets
  with no loss overall or at 4+ on either, or
  at least 5% CPU and elapsed savings on a
  deployment without a solve loss at either
  cap. Prefer early surprise, early cardinality,
  then the corresponding late rules, then
  uncontrasted surprise. Require a gain over
  shifted-only before attributing it to the
  answers, and compare to cardinality before
  crediting surprise. If promising, rotate
  timings, extend the cheaper control to cover
  both clocks and test refits on excluded
  sources including all practice and fitting.
  No dev or locked test. Prefix `d28dg`,
  2026-12-29 Pacific.

## In-place feedback changes few answers

[Comparison](../reports/learning-value-20261221/partial-success-feedback.png).
**Keep the initial priorities.** Crediting rare
matches ties credit for the number of matches.
At 100k the rare-match update brings operations
forward on 21.99% of requests but changes the
returned program on only 1.03%. It saves 2.01%
of attempts on shared successes. The overall
solve rate ties and the 4+ score falls.

| Update on training tune | 10k | 4+ | 100k | 4+ | Wrong at 100k |
|---|---:|---:|---:|---:|---:|
| Original | 71.82% | 61.06% | 74.91% | 67.26% | 17.87% |
| Rare matches | 72.16% | 61.06% | 74.91% | 66.37% | 17.87% |
| Count | 72.16% | 61.06% | 74.91% | 66.37% | 17.87% |
| Rare, no contrast | 72.16% | 61.06% | 74.91% | 66.37% | 17.87% |
| Shifted only | 71.82% | 61.06% | 74.91% | 67.26% | 17.87% |
| Later, rare | 71.82% | 61.06% | 74.23% | 65.49% | 18.90% |
| Later, count | 71.82% | 61.06% | 74.57% | 66.37% | 18.56% |

* The rare-match policy cost 5.11% more CPU
  and 1.61% more elapsed at 10k. At 100k it
  saved 2.28% and 1.18%. One timing per arm.
  None reached the screen. Disabled reproduced
  the original programs, counts and grades.
  Independently graded every cell. Checked
  enumeration of newly due price combinations
  against an independent calculation.
* The first synthetic check omitted the required
  join reserve. The next assumed that an aligned
  winner could not also be a winner after shifting.
  Checked the promotion without the contrast, then
  verified both cases separately. On the ambiguous
  example the contrast correctly cancels the credit.
* See `d28dg-results.json`, `d28dgverify-results.json`,
  `d28dg.log`, `d28dgfix.log`, `d28dgsched.log`,
  `audit-d28dg10000.json`, `audit-d28dg100000.json`
  and `launch/d28dgdriver.py`, `launch/d28dgadapt.hpp`,
  `launch/d28dglive.py`, `launch/d28dggrid.py`,
  `launch/d28dgsched.py`, `launch/d28dgverify.py`.
  2026-12-29 Pacific.

## Before repairing the inside of a partial answer

Take a partially successful program as a starting
point. Ask for a replacement for one of its
subtrees. **An internal value that agrees on
the successes can change the failures without
breaking the successes.** For example, if summing
an input list almost works, look for a different
list with identical contents where the sum
already worked. Compare to changing the list
while preserving only its sum.

This borrows the idea of changing a subtree
according to its behavior from [semantic
backpropagation](https://www.cmap.polytechnique.fr/~nikolaus.hansen/proceedings/2013/GECCO/proceedings/p941.pdf).
Here proposals and replacements come from the
current search. They need no inverse to be known.
The [earlier substitution experiment](traced-alternative-fragments.md)
started from a complete solution and required
agreement everywhere. [Branching](traced-combining-partial-solutions.md)
synthesized a conditional. Here fix the internal
computation on a failed request and use the
surrounding program unchanged.

* Use the unchanged policy and the same 10k and
  100k tune comparison. Work only on questions
  **unanswered** by the ordinary solver. Verify
  parity on every request. Use the columns already
  completed, including those kept during backward
  search. Do not complete the unused proposals
  for this test. Select up to 128 partial answers,
  ordered by decreasing number of matching examples
  then lower price and earlier arrival. Require
  at least one match and a proper subtree.
* For each internal position below the root,
  including leaves, try substituting a known
  expression of the same value type. Replace
  a single occurrence. Require a change of
  value on every failed example. That condition
  is necessary by determinism. Separately try
  requiring equal values on every success
  (sufficient for preservation of successful
  values under ordinary execution), and allowing
  the outer computation to cancel the change.
  Check the full context on the visible examples.
  Keep up to 64 distinct solutions per mode and
  task with the lowest expression price, breaking
  ties deterministically. Also try the same
  replacement search in the cheapest contexts
  without selecting for partial success.
* Keep the original answers. Freeze proposed
  repairs before grading. Report the gain of the
  first proposal and any proposed repair, plus
  new errors and 4+ results. Check shown examples
  and grades by independent replay. No extra
  oracle at deployment. This diagnostic can exceed
  the original work budget. Report extra work,
  candidate truncation and execution failures.
  Require at least one point of possible gain
  overall or two points on 4+ at either cap with
  at least half a point from first choice to try
  a budgeted version. Compare the two preservation
  rules and the cheaper context baseline before
  crediting the information. No dev or locked
  test. Prefix `d28dh`, 2026-12-29 Pacific.

## The chart already contains useful repairs

[Repair potential](../reports/learning-value-20261221/fixing-partial-answers.png).
**Try a limited version.** Starting from the
programs with the most correct outputs and
accepting the cheapest visible repair gained
2.06 points overall and 3.54 points on longer
tasks at 10k. Requiring unchanged internal
values gave up some of the gain but introduced
no new errors in this comparison.

| Solve on tune | 10k | 4+ | Extra wrong | 100k | 4+ | Extra wrong |
|---|---:|---:|---:|---:|---:|---:|
| Original | 71.82% | 61.06% | — | 74.91% | 67.26% | — |
| Cheapest contexts, strict | 72.51% | 62.83% | 0.00% | 75.60% | 68.14% | 0.00% |
| Cheapest contexts, flexible | 72.51% | 62.83% | 0.34% | 75.60% | 68.14% | 0.00% |
| Partial match, strict | 73.20% | 63.72% | 0.00% | 75.60% | 68.14% | 0.00% |
| Partial match, flexible | 73.88% | 64.60% | 1.37% | 75.95% | 69.03% | 0.34% |
| Perfect choice across repairs | 73.88% | 64.60% | 0.00% | 76.29% | 69.03% | 0.00% |

* The original search left 12.37% and 7.22%
  without an answer. A proper partial match was
  available on 94.44% and 100.00% of those.
  Strict requires equal intermediate values on
  successes. Flexible allows any change the
  remaining program cancels. On partial matches
  the strict filter kept 11.60% of typed possible
  moves at 10k and 2.12% at 100k. Flexible kept
  88.79% and 93.53%.
* Across all variants together this added
  122.33% and 228.83% to the original VM execution
  count. The alternatives share a memo. Of the
  enclosing calls tried, 3.52% and 2.40% failed
  to give a value. All original submissions and
  work charges outside repair matched. No proposed
  solution list was truncated. Independently
  replayed all original submissions and every
  new candidate from the frozen record. No
  visible mismatches. The results are conditional
  on this one training policy and evaluation set.
* See `d28dh-frozen.json`, `d28dh-results.json`,
  `d28dh.log`, `d28dhaudit.log`, `launch/d28dhgrid.py`,
  `launch/d28dhnative.hpp`, `launch/d28dhdriver.py`
  and `launch/d28dhaudit.py`. 2026-12-29 Pacific.

## Before limiting repairs during search

How much of that opportunity is within reach
at comparable cost? Keep every original answer.
On an unanswered request only, allow a further
25% of the original attempt limit. Count one
attempt for testing a candidate replacement
in its surrounding program after the equality
checks. Charge all filtering in CPU and elapsed.
Use the same first 128 partial programs. Stop
on the first full fit. Rank partial programs
by number of correct answers, then by price.
Visit holes nearest to the root first within
each branch. Try the available replacements in
order of discovery. Count actual executions
including all failures. Keep all VM limits.

* Test the strict and flexible versions. Add
  a version trying strict first for half the
  extra allowance then using flexible on the
  remaining candidates. Keep scanning bounded
  by 32 times the original attempt limit.
  Where available, test an example the parent
  got wrong first. Verify all complete programs.
  Use the same controls from cheapest contexts
  and disabled. Reproduce disabled parity and
  verify that every original answer remains
  unchanged. Record errors on grade and 4+.
* Also let original search run longer by 25%
  and 50%, and double if necessary to cover the
  extra CPU and elapsed before attributing an
  advantage. Use the original 10k and 100k tune
  settings. Check each solution independently.
  Screen on a gain of at least half a point
  over the 25% extension at either limit
  without a loss on 4+ there, or reaching or
  exceeding its solve rate and saving 5% on
  both deployment clocks. Prefer strict, then
  the combination, then flexible if several
  pass. Inspect cheaper contexts before
  crediting the partial matches. A survivor
  needs a repeated cost comparison and fresh
  source exclusions before any dev comparison.
  No locked test. Prefix `d28di`,
  2026-12-29 Pacific.

## Strict repair wins the short tune screen

[Budgeted comparison](../reports/learning-value-20261221/limited-repair.png).
**Take strict repair at 10k to excluded sources.**
It gains 0.69 points over the 25% extension
and 1.77 points on longer tasks, at 6.44% less
CPU and 1.19% less elapsed. Earlier partial
success helps here. Giving the same allowance
to the cheapest contexts alone changed no answers.
At 100k ordinary extension did better.

| On training tune | 10k | 4+ | Wrong | 100k | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Original | 71.82% | 61.06% | 15.81% | 74.91% | 67.26% | 17.87% |
| Ordinary +25% | 72.16% | 61.06% | 15.81% | 75.60% | 69.03% | 17.53% |
| Ordinary +50% | 72.51% | 61.06% | 16.84% | 75.60% | 69.03% | 17.53% |
| Strict | 72.85% | 62.83% | 15.81% | 75.26% | 68.14% | 18.21% |
| Flexible | 72.16% | 61.95% | 16.49% | 74.91% | 67.26% | 18.56% |
| Strict then flexible | 72.51% | 62.83% | 16.15% | 74.91% | 67.26% | 18.21% |

Strict added 7.29% attempts and 1.59% executions
at 10k, 6.16% and 1.10% at 100k. Both versions
of cheapest contexts matched original grades.
Single warm timings. Every original answer
survived, disabled reproduced every decision and
work count, independent checks agreed. See
`d28di-results.json`, `d28di.log`,
`audit-d28di10000.json`, `audit-d28di100000.json`,
`launch/d28digrid.py`, `launch/d28didriver.py`,
`launch/d28dinative.hpp` and `launch/d28dilive.py`.
2026-12-29 Pacific.

## Before testing strict repair on excluded program sources

Freeze the short comparison. Does retaining
successful intermediate values still help
when practice never saw the requests' sources?

* Use the earlier source folds and their own
  [100k practice fits](traced-fitting-search-prices.md)
  from `d28aw`. Each arm pays for the same
  archived practice run and fit per fold and
  rotation. Repeat warm live deployment in
  fresh processes, rotating order within each
  fold. Charge all replays and ordinary grading
  within search. Independent audit outside cost.
* Compare strict at 10k with ordinary 10k,
  +10%, +25%, +50% and double until covering
  both median whole-job clocks. Include strict
  repairs starting from the cheapest programs.
  Also compare spending the extra work **only**
  on the unanswered questions by rerunning
  the original solver at the 25% higher limit.
  Give this control optimistic credit for
  reusing the previous search. Count actual
  fresh reruns separately in an analysis, with
  no claim of live savings from the estimate.
  Freeze the cost decision before computing
  differences. Check repeat parity, every old
  answer, budget accounting and independent
  grades.
* Primary is strict against the first uniform
  extension covering both clocks. Report at
  least the 25% comparison as well. Require
  at least half a point gained overall with
  a positive lower 95% paired bound by source
  and no loss at 4+ or against cheap contexts.
  Check errors and all rotations. If this
  misses, inspect how candidate selection and
  the scan limit affect missed opportunities
  before any more trials. No dev or locked
  test. Prefix `d28dj`, 2026-12-29 Pacific.

## Repair transfers to excluded sources within a narrow cost margin

[Source comparison](../reports/learning-value-20261221/repair-on-new-sources.png).
**Strict repair raised solves by 0.58 points
[0.05, 1.15] against the first extension covering
both median clocks.** The gain at 4+ was 1.26
[0.14, 2.43]. Errors also rose by 0.39 points
[0.05, 0.76]. Confirm the implementation and
cost margin before testing on dev.

| Training source excluded | Solve | 4+ | Wrong | Job CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Ordinary 10k | 70.87% | 53.65% | 15.64% | — | — |
| Ordinary +10% | 71.12% | 53.93% | 15.78% | +0.13% | −0.16% |
| Ordinary +25% | 71.55% | 54.63% | 15.88% | +0.91% | +0.72% |
| Ordinary +50% | 72.19% | 55.34% | 16.22% | +1.98% | +1.17% |
| Cheap contexts | 71.16% | 54.21% | 15.64% | −0.21% | −0.27% |
| Strict repair | 72.14% | 55.90% | 16.27% | +0.88% | +0.65% |

* At +25% the repair policy used only 0.03%
  less CPU and 0.07% less elapsed. In deployment
  alone these were 0.58% and 0.23%. In one
  rotation repair took 0.06% **more** whole-job
  elapsed. With +50% ordinary search covered
  both clocks in every rotation. The solve
  difference there was −0.05 points [−0.68, 0.59].
  Intervals are paired by generating program.
  Differences use unrounded rates.
* Trying the +25% extension only on unanswered
  requests scored 71.55% overall and 54.49%
  at 4+. It found 15.38% of strict repair's
  new successes. Fresh retries would add 50.40%
  to summed search CPU and 50.61% to summed
  search durations. Crediting full reuse of
  the original search reduces the estimates
  to 10.55% and 10.92%. These use recorded
  per-request costs, excluding grading, with
  no claim of measured batch speed.
* Among unsuccessful strict repairs that began
  scanning, 63.27% reached the attempt limit
  and 3.98% reached the scan limit. On tune
  at 10k, strict retained 75.00% of the
  earlier diagnostic's possible strict gains.
  Flexible retained only 16.67% of its own.
* Used each archived training run and fit
  for all methods in that fold and rotation.
  Frozen costs before comparisons. All decisions
  repeated and every grade and budget check passed.
  See `d28dj-frozen.json`, `d28dj-results.json`,
  `d28dj-diag.json`, `d28dj.log`,
  `launch/d28djgrid.py` and `launch/d28djdiag.py`.
  2026-12-29 Pacific.

## Before checking the runnable version

Implement strict repair as an option that sets
aside 20% of the supplied budget for repairs.
The other 80% includes the usual backward reserve.
At 12.5k total this reproduces the previous 10k
solver with 25% allowed afterward. Charge at most
32 scans per ordinary attempt in aggregate. Test
filters, substitutions on either side, bounds,
empty repairs and preservation of early answers.
Keep ordinary search as the default.

Repeat on the same excluded sources and archived
practice jobs. Use the unchanged trained rules.
Compare the public option with ordinary 10k,
11k, 12.5k, 15k and extend until covering both
median clocks. Alternate positions, verify parity
of programs, work, grades and repair limits.
Require a positive paired solve difference with
a positive lower 95% bound at the first covering
budget and no loss at 4+ for a frozen dev test.
Report the comparison at equal attempt limits
independently. Keep the same amount of practice
throughout. No locked test. Prefix `d28dk`,
2026-12-29 Pacific.

## The repair command reproduces the source comparison

[Public repair check](../reports/learning-value-20261221/public-repair.png).
The [runnable option](../docs/GUIDE.md#repair-a-partial-answer-inside-the-same-attempt-limit)
matched all prototype decisions, grades, attempts
and scans. It passed the criterion for a frozen
test on previously used dev.

At equal 12.5k limits on excluded sources, repair
solved **72.14% vs 71.55%**, a gain of 0.58 points
[0.05, 1.15]. At 4+ it solved 55.90% vs 54.63%.
Wrong answers rose from 15.88% to 16.27%. The
same sources and models were used in both checks,
so the repeat adds timing evidence only.

* The equal limit was again the first extension
  covering both median clocks. Repair saved 0.44%
  CPU and 0.31% elapsed for a whole job including
  practice. For deployment alone these were 2.19%
  and 1.10%. Elapsed went up by 0.02% in one
  rotation. At 15k ordinary search scored 72.19%.
* Attempts include successful and unsuccessful
  substitutions after the screen. All scanning,
  evaluation and ordinary grading are on the
  clocks. Every answer from ordinary 10k was
  preserved. Fresh workers, warm builds.
* See `launch/d28dkgrid.py`, `d28dk-frozen.json`,
  `d28dk-results.json` and `d28dk.log`.
  2026-12-29 Pacific.

## Before testing short repair on traced dev

Will a local change to a partial answer still
beat extra search on traced dev? Freeze the
runnable settings. Use the existing full 100k
practice and PCG fits from [the optimizer
comparison](traced-fitting-search-prices.md),
with the identical archived cost of practice
and fitting per rotation for each method. Pay
for one warm deployment in fresh workers with
grading, alternating order.

Run repair at 12.5k total, ordinary at 10k, 11k,
12.5k, 15k and 17.5k, then 20k and double if
needed. Freeze the first ordinary extension
covering both median whole-job clocks before
reading solve differences. Report it and equal
attempts, deployment costs, every rotation, errors
and 4+. Check all grades, budgets, old answers
and repeated decisions.

Predict a small gain with more wrong answers.
To recommend it on short jobs require at least
0.50 points more solved with a positive lower
95% paired bound by source, no loss at 4+ and
at most 1.00 point more wrong against the first
covering extension. Also require no solve loss
at equal attempt limits. No further selection
on dev. Leave the 100k and 400k recommendations
alone. No locked test. Prefix `d28dl`.
2026-12-29 Pacific.

## The solve gain on dev is uncertain

![Short repair comparison on dev](../reports/learning-value-20261221/dev-repair.png)

**Keep repair optional.** At the same 12.5k
attempt limit, repair solved 61.17% vs 60.67%.
The difference was +0.50 points [−0.34, 1.39].
It missed the lower bound required for a
recommendation. At 4+ the difference was +1.00
[−0.35, 2.59]. Wrong answers rose by 0.67
[0.00, 1.53]. Paired by generating program.
The 100k and 400k defaults stay unchanged.

| Traced dev | Solve | 4+ | Wrong | Change in job CPU | Change in elapsed |
|---|---:|---:|---:|---:|---:|
| Ordinary 10k | 60.17% | 33.33% | 14.50% | — | — |
| Ordinary 11k | 60.50% | 33.67% | 14.50% | +0.14% | +0.13% |
| Ordinary 12.5k | 60.67% | 34.00% | 14.67% | +1.11% | +1.28% |
| Ordinary 15k | 61.00% | 34.33% | 14.83% | +1.95% | +1.83% |
| Ordinary 17.5k | 61.17% | 34.67% | 15.33% | +3.20% | +2.82% |
| Repair 12.5k | 61.17% | 35.00% | 15.33% | +0.38% | +0.53% |

The first extension covering both median clocks
was 12.5k. Repair saved 0.72% CPU and 0.74%
elapsed including learning. The savings in
successive orders were 0.18%, 0.99%, 1.11% CPU
and 0.06%, 1.04%, 0.74% elapsed. Deployment
alone saved 5.27% and 5.95%. Against ordinary 10k
the solve gain was 1.00 point [0.32, 1.87]
at higher cost. Ordinary 17.5k matched solves
and errors with 2.74% CPU and 2.23% elapsed
saved by repair. That comparison is descriptive.

All decisions repeated. Every earlier submission
at 10k survived. Grades and limits checked. Warm
builds, common archived practice and fits, one
deployment on reused dev. No test access.
See `launch/d28dlgrid.py`, `d28dl-frozen.json`,
`d28dl-results.json`, `d28dl.log` and
`audit-d28dl0-deploy.json`. 2026-12-29 Pacific.

## Before learning from each failed edit

The strict screen discards many available
replacements. Flexible repair can reach more
solutions but spends almost all its budget
early. Can it learn which alternatives will
fail from the ones it already tried?

For a fixed occurrence in a fixed expression,
all replacements giving the same value on an
example give the same final value there. Learn
an exclusion on the first failure. Example and
value together are enough to reject many other
replacements. Discard all such exclusions on
moving the hole. This adapts [equivalence modulo
conflict](https://arxiv.org/abs/1711.08029)
to actual observations of a black box. The
original memo already avoids repeating a VM
call on exactly the same arguments.

* Keep the 10k and 100k tune comparison and
  the same extra 25% reserve, 32× scan cap,
  partial answers and search order. Compare
  strict and flexible with no exclusions,
  the latest failure alone, and a bounded
  table of exclusions. Include strict then
  flexible with a table. All work stays on
  both deployment clocks. After filtering,
  one attempt per surviving substitution.
  Also count exclusions as attempts in a
  separate paired control to verify parity.
  Check that all earlier successes survive,
  every limit holds and all grades replay.
* Measure excluded share, tested alternatives,
  VM calls, correctness at 4+, wrong answers
  and total time. Compare to ordinary +25%,
  +50% and double until cost is covered.
  Advance if the bounded table beats both
  the corresponding no-exclusion policy and
  the first covering ordinary extension by
  at least 0.50 solve points with no 4+ loss.
  Alternatively match or beat both in solve
  and 4+ with 5% savings on both clocks.
  Favor flexible then strict then combined if
  several advance. Use only a single timing
  for this screen. Any advance needs repeated
  timing on excluded sources. No dev or locked
  test. Prefix `d28dm`, 2026-12-29 Pacific.

## Many edits repeat a failure but few repeat costly work

![Learning exclusions](../reports/learning-value-20261221/remembering-failed-edits.png)

**Stop here.** Exclusions recover attempts, but
the transition memo already recovers most of
the underlying execution cost. The new attempts
pay for new computations. Flexible at 100k
reached 244.32% more positions than before and
solved the same fraction. Whole deployment cost
rose by 7.58% CPU and 6.07% elapsed.

| Tune policy | Excluded at 10k | Solve at 10k | Excluded at 100k | Solve at 100k |
|---|---:|---:|---:|---:|
| Ordinary +25% | — | 72.16% | — | 75.60% |
| Ordinary +50% | — | 72.51% | — | 75.60% |
| Strict | — | 72.85% | — | 75.26% |
| Last failure | 10.55% | 72.85% | 11.05% | 75.26% |
| Table, strict | 50.01% | 72.85% | 62.20% | 75.26% |
| Flexible | — | 72.16% | — | 74.91% |
| Last failure | 8.10% | 72.16% | 8.84% | 74.91% |
| Table, flexible | 65.29% | 72.16% | 72.75% | 74.91% |
| Strict then flexible | — | 72.51% | — | 74.91% |
| Table, both | 59.31% | 72.85% | 69.48% | 75.26% |

The combined search gained 0.34 points at each
limit with extra errors of 1.03 and 0.34 points.
It tied strict. At 10k, ordinary +25% covered
both clocks of every table policy. At 100k the
first covering extension was +25% for strict
and +50% otherwise. With a table, strict tested
11.47% and 40.25% fewer replacements but only
saved 2.24% CPU and 1.06% elapsed at 10k.
At 100k CPU rose by 0.37% and elapsed fell
by 0.53%. Single warm timings. The clock used
for decisions is monotonic. The separate wall
clock in the time log jumped during the 125k
control.

Counting filtered repeats against the same
attempt limit preserved every choice and
reduced 100k flexible replays by 59.00%. Extra
VM executions changed from 3.99% to 3.97%
relative to ordinary search. Bounded storage
checks full identities and forgets by position.
All no-memory decisions matched the first
limited experiment. Every grade and search limit
checked. See `d28dm-results.json`, `d28dm.log`,
`d28dm100000-125.monotonic.json`,
`launch/d28dmgrid.py`, `launch/d28dmdriver.py`,
`launch/d28dmnative.hpp`, `launch/d28dmlive.py`
and `launch/d28dmcell.sh`. 2026-12-29 Pacific.
