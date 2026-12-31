# Can a learner discard examples and remember what changing its mind would cost?

## Before saving the response to each possible edit

The [learner for Python functions](learning-shared-functions-from-tests.md)
predicts the effect of an edit by running
competing implementations inside a program.
Usually it keeps the whole program and its
tests in case other parts later change.
Can it consolidate the experience into a
table with one signed number per alternative?

This is related to [elastic weight consolidation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/)
and [synaptic intelligence](https://proceedings.mlr.press/v70/zenke17a.html).
Here the learner can directly test the effect
of a discrete change. Two equally distant
substitutions can have opposite consequences.
There need be no preference for the current
choice if the old results did not depend on it.

* After each batch, for each name and
  implementation, add the change in tests
  passed by switching to it while holding
  other names fixed at the last assignment.
  Recalculate for that assignment if necessary.
  Discard all the tests and their inputs.
  When trying a change later, add the stored
  score of the proposed function less the
  stored score of the current function. This
  difference is exact for a single unresolved
  name. It can be stale when other names
  change. Do not assume votes are independent.
* Use the [multi-call discovery streams](learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them)
  with full and unreliable examples. Use the
  original typed menus. Split into consecutive
  eighths, then repeat in reverse batch order
  and with a seeded shuffle (seed from the lesson draw, fold
  and 329721). Keep discovery
  separate from other roots and targets.
  Average over lesson draws and orders by
  target before pairing by root.
* Start each update from the current choices.
  Compare storing only those choices, also
  storing one penalty for changing each choice
  equal to its nonnegative lead over the
  runner up, and
  storing every edit score. As controls, keep
  all tests and update exactly from those same
  choices, or refit the full prefix from scratch.
  Cap each update at eight passes, keep the
  original order on ties between improvements
  and stop on repeats. Check the last refit
  against the earlier learner. Count actual
  executions including refusals and any last
  refresh. Try sharing the unchanged evidence
  within a batch in every method.
* Freeze every prefix before grading. Measure
  whole-program recovery and execution on new
  calls, both at the end and averaged over
  prefixes. Check whether the learner loses
  earlier successes on new calls. Compare the
  state size of a signed table with serialized
  tests and distinguish a fixed menu from
  open-ended growth.
* Expect the edit scores to finish within two
  points of refitting and improve on carrying
  choices alone, with at least 50% fewer calls
  than repeated refits. Require both panels,
  also at most two points lost on average.
  A specific gain over remembering one margin
  needs a positive 95% paired lower bound on
  either panel and no more than a point lost
  on the other. Transfer promising results
  to learning from programs on the stack. No
  dev or locked test. Prefix `d28tl` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## A margin beats the full table on unreliable tests

![Recovery with and without old examples](../reports/learning-value-20261221/remembering-the-cost-of-an-edit.png)

**Keep the lead over the runner-up first.**
With unreliable multi-call lessons, keeping
that one number per name recovered 69.84% of
complete programs. A signed score for every
edit recovered 69.00%, down 0.84 points
[−1.46, −0.23]. Either one improved on
57.93% when keeping only the choices. Neither
came within two points of refitting at 73.38%.

| Memory between batches | Unreliable final | Mean | Correct execution | Calls | Bytes | Clean final |
|---|---:|---:|---:|---:|---:|---:|
| Choices | 57.93% | 46.34% | 58.80% | 15.04% | 2.44% | 96.01% |
| Lead per name | **69.84%** | **53.30%** | **70.79%** | 12.50% | 3.21% | 96.03% |
| All edit scores | 69.00% | 51.26% | 69.94% | 12.03% | 10.70% | 96.03% |
| Update stored tests | 72.42% | 54.79% | 73.52% | 16.04% | 100% | 96.38% |
| Refit stored tests | 73.38% | 54.62% | 74.55% | 100% | 100% | 96.38% |

* Only the last column uses clean lessons.
  Mean averages over prefixes. On unreliable
  tests the table identified 11.07 points
  [9.95, 12.21] more programs than choices alone
  but fell 4.38 [3.48, 5.31] short of refitting.
  Even its strongest order finished at 71.53%.
  Storing all edit scores reduced the fraction
  of programs once identified and subsequently
  lost to 2.81% from 5.12% for one lead and
  17.53% for choices alone. Retaining early
  agreements alone is a poor objective.
* Clean lessons left little to recover beyond
  choices. Storing leads used 2.48% of bytes
  and 12.54% of calls vs refitting there. The
  signed table used 8.61% and 12.54%.
* Calls count actual executions across the
  stream including refusals and refreshing
  before discarding. Bytes compare serialized
  end states with the same fixed menu omitted.
  The full memory controls count only the
  source tests and choices, excluding transient
  caches for updating. These are identification
  results on new input roots, with wiring
  inside the Python tests. No claim about
  search speed or solving from scratch.
* Verified final refits against the previous
  experiment, including applications. Averaged
  orders and lesson draws per request, then
  paired 95% intervals by input root.
  Registered in `899980ef`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28tl-frozen.json`, `d28tl-results.json`,
`d28tl.log`, `d28tlscore.log`,
`launch/d28tlcore.py`, `launch/d28tlgrid.py`
and `launch/d28tlscore.py`.

## Before saving the tests likely to change their evidence

The lead alone leaves about three points
behind updating every old test. Can the
learner recognize tests where a different
assignment for another name would invalidate
its evidence? This borrows the concern about
interference from [continual learning with
replay](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html).
Here the decision is which tests to store.

* Keep space for one batch, set at the first
  update. Use the same lessons, draws and
  orders. At each update include all retained
  tests and the new batch. After fitting,
  remember the lead from the discarded tests
  only, including previous leads. Discarding
  an old example makes its contribution to
  the lead permanent. This approximation can
  overprotect an early guess. Never add the
  current scores from retained examples to
  memory as well. Carry no caches across
  updates. Record the chosen examples and
  measure bytes including priority keys.
* For each name with alternatives estimate
  uncertainty as one over one plus its
  nonnegative lead. A test that can read
  two uncertain names may most need revisiting.
  Score it by the sum over distinct unordered
  pairs of dependencies of the product of
  uncertainties. Count names seen under
  proposed substitutions too. Also try
  requiring the test to distinguish at least
  one substitution now. Use a fixed independent
  random priority per example to break ties
  (seeded by draw, fold, order and 14813).
  Reconsider everyone still in memory.
* Compare to the highest random priorities
  regardless of changes, saving the first
  batch, saving the last batch and the prior
  no-replay and full-memory learners. Check a
  variant that stores the strongest discarded
  alternative and its margin even if it differs
  from the current function. Test this without
  replay and with the uncertainty rule. Avoid
  depending on the known stream length.
* Expect replay with uncertain pairs to
  improve on the lead alone on unreliable
  lessons with a positive paired lower 95%
  bound. For the selection policy itself
  require the same over uniform replay and
  the strongest time control. Aim for a final
  and average loss of at most two points
  against refits on both panels, below 25%
  of the final bytes, using at most 35% of
  refit calls. Prefer the simplest qualifying
  procedure without clear separation. Check
  order sensitivity. No claim about wall time.
  Prefix `d28to`, 2026-12-30 Pacific.
