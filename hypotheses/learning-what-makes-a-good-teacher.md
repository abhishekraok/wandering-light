# Which part of a more successful teacher can make its students worse?

## Before separating the effects of changes in practice

In a [training comparison](learning-to-correct-action-memory.md#before-changing-how-the-solver-finds-practice-programs)
a teacher learned during practice, found
more correct answers, and trained a weaker
student on tune. A search run supplies
several kinds of supervision. Even when
successful requests and the programs shown
to the student are identical, a change to
the vocabulary or to training examples for
early stopping can change the next search.

* Follow the [comparison of requests and
  answers](search-learning-across-machines.md#a-bias-in-which-requests-get-solved-can-survive-retraining).
  Use the frozen ordinary and checked runs
  from the practice study. Compare all
  combinations of four decisions. Choose
  the source of the successful requests.
  Choose whose path to use for requests
  both teachers solved. For a unique success
  use the only available successful path.
  Separately choose the source of the
  learned library and the source of the
  fitted early stopping predictor. These
  last two come unchanged from the respective
  full practice histories. Recompress selected
  paths in the chosen vocabulary before
  fitting prices. Keep the original order.
* Repeat for the other teachers from the
  same study, each against ordinary. No
  new practice or labels. Reproduce both
  endpoint models and the 175k training
  tune searches. Check all recompressed
  trajectories by expanding them. Regrade
  every answer after submission. Drop no
  stratum of tune. Preserve the compiler
  and every other deployment setting.
* Attribute the endpoint change in solves
  by switching one decision at a time from
  ordinary to the alternative, averaging
  over all switch orders. Compute the same
  contributions for wrong answers and work.
  Sum to the observed change for every
  request. Resample whole tune sources
  together across all choices. Also report
  changed paths and library overlap. Use
  the other teachers to check direction,
  since they use the same population.
* Predict a negative effect of changing the
  library in the primary comparison, larger
  than changing the path for common lessons.
  Pursue an alternative if any component
  loses at least half a point with a paired
  95% upper bound below zero, or if it loses
  at least half a point on average and has
  the same sign in at least 80% of teacher
  comparisons. These contrasts explain a
  particular set of tune results. Check any
  remedy without training on the scoring
  sources. No timing, dev or locked test.
  Prefix `d28vv`, 2026-12-30 Pacific.

## Before separating ordering from the choice of functions

Changing the library lost solves in every
comparison on tune. The change can affect
the sequence of tied attempts, which functions
are available, and even the prices of the
ordinary operations. A new function can
change prices even when the solver never
ends up using it. Compression changes the
training targets for all the action logits.

* Use every frozen pair of prices and libraries
  in the preceding intervention. Pair entries
  across lists by exact learned tree and
  argument types. Pair the remaining slots
  according to their respective original ranks.
  There is no claim that paired replacements
  compute related functions.
* Evaluate three binary switches. Choose the
  ordering of paired slots in the search menu.
  Choose the implementation of each replacement
  and take its own fitted price along. Choose
  which model sets the prices of **all common
  operations**, including primitives. Keep
  integer prices unchanged when combining them
  and apply the same choice to indexed subqueries.
  Preserve all existing stopping and deployment
  settings at 175k. Replay the original endpoints.
* Average the marginal contribution of each
  switch over its possible positions among
  those three. To reproduce the previous
  library effect, then average over the
  original switch positions of the library
  relative to lesson choice, path and
  stopping rule. Check that the parts add
  to that effect per problem. Check each
  endpoint's prices, answers and grades.
  Resample tune sources together across all
  teacher comparisons. Treat the averages as
  diagnostics on these frozen runs.
* Expect changing the prices of common
  functions to account for over half the
  mean solve loss attributed to the library.
  If it costs at least 0.35 points on average
  with a negative sign in at least 80% of
  comparisons, test learning prices without
  rewriting all the action labels. If the
  replacements alone account for as much,
  investigate which functions are worth
  keeping. If the order has an effect of
  that size, test ordering by evidence.
  No timing, dev or locked test.
  Prefix `d28vw`, 2026-12-30 Pacific.

## Changing the library has the most consistent cost

![How each practice change affected tune solves](../reports/learning-value-20261221/what-a-better-teacher-changed.png)

**A library swap lost solves for every teacher.**
Across the alternatives it accounted for −0.70
points [−1.53, −0.04] of the mean −1.44
[−3.04, 0.07] on training tune. The contribution
at 4+ was −0.69 [−1.57, −0.03]. In the primary
comparison alone the changed requests accounted
for a larger share and no single contribution
was decisive.

| Teacher vs ordinary | Lessons | Common paths | Library | Stopping | Overall | Functions retained |
|---|---:|---:|---:|---:|---:|---:|
| Update on verified answers | −0.97 | −0.11 | −0.46 | −0.17 | −1.72 | 82.29% |
| Update on all submissions | +0.14 | −0.49 | −1.35 | −0.03 | −1.72 | 80.21% |
| Count verified calls | −0.09 | +0.43 | −0.54 | −0.14 | −0.34 | 84.38% |
| Reverse on wrong answers | −0.80 | +0.06 | −0.80 | −0.52 | −2.06 | 81.25% |
| Also reverse on early rejections | −0.37 | −0.26 | −0.37 | −0.37 | −1.37 | 84.38% |
| Mean change in points | −0.42 | −0.07 | −0.70 | −0.25 | −1.44 | — |

* Contributions are changes in solve rate
  in percentage points. They add to the
  total before rounding. The reported mean
  compares the same tune requests and
  ordinary teacher in every row. Intervals
  pair generating sources across the full
  set of interventions. Mean library minus
  common path contribution was −0.63 points
  [−1.45, 0.05].
* Verified updates changed the action path
  for 10.25% of common successes. The
  intersection of successful requests was
  93.44% of the union. The updated teacher
  alone solved 2.68% of all practice requests,
  the ordinary teacher alone 2.09%. The
  mean library change increased wrong answers
  by 0.72 points and executions by 1.85%
  relative to ordinary deployment.
* Recovered the saved endpoint weights,
  submissions, costs and grades. The first
  trajectory check assumed literal argument
  order. The compressor canonicalizes
  commutative arguments. Compared expanded
  expression trees using that convention.
  The first summary tried to divide integer
  arrays in place. Repeated it in floating
  point on the same submissions. No timing,
  dev or locked test. Registration
  `70a8b816`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28vv-choices.pkl`, `d28vv-frozen.json`
and `d28vv-results.json`. Under `launch/`
see `d28vvdeploy.py` and `d28vvcheck.py`.

## Changing the price of old actions explains most of the loss

![How a library swap can change search without a call](../reports/learning-value-20261221/when-a-new-function-changes-old-prices.png)

**Test keeping the evidence for a computation
even when a new function can replace it.** In
the mean library effect on training tune, 73.17%
of the net loss came from changing the prices
of shared operations. This direction held for
every teacher. The uncertainty is large and the
longer programs give a different answer.

| Intervention | Solve change | At length 4+ | Wrong change | Executions |
|---|---:|---:|---:|---:|
| Reorder slots | 0.00 | 0.00 | 0.00 | −0.01% |
| Replace functions with their fitted prices | −0.19 | −0.49 | +0.11 | +1.19% |
| Change prices of shared operations | −0.52 | −0.21 | +0.61 | +0.67% |
| Total library effect | −0.70 | −0.69 | +0.72 | +1.85% |

* Changes in percentage points except executions,
  which use ordinary search as the denominator.
  Nested averages reproduce the earlier library
  contribution per problem, before rounding.
  Paired 95% intervals by source were [−1.32, +0.11]
  for changing shared prices and [−0.44, 0.00]
  for replacement. At length 4+ the corresponding
  intervals were [−0.81, +0.22] and [−1.13, 0.00].
  These comparisons share an ordinary teacher.
* In a follow-up split by submitted paths, −0.50
  points of the shared-price effect came from
  switches where neither answer used a replacement.
  The corresponding contribution to the replacement
  effect was −0.01. Indexed answers hide the calls
  in their subqueries. Set those pairs aside as a
  separate category, with zero net contribution.
  An unused action can still cost search and affect
  an early stopping decision. The split describes
  outcomes after intervening.
* Recovered the original endpoint records, checked
  requested prices including subqueries, replayed
  stopping decisions and regraded the frozen answers.
  No timing, dev or locked test. Registration
  `a2e7203d`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28vw-frozen.json`, `d28vw-results.json` and
`d28vw-{checked,all,count,negative,both}-choices.pkl`.
See `launch/d28vwgrid.py` and `launch/d28vwscore.py`.
