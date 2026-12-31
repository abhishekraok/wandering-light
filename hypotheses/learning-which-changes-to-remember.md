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

## Replaying tests of uncertain functions improves recovery

![When to keep an example and how much of the stream to remember](../reports/learning-value-20261221/choose-tests-with-uncertain-functions.png)

**Keep tests involving several uncertain
functions, even when changing one function
alone cannot help yet.** On unreliable Python
tests the learner identified every function
in 71.99% of unseen programs. It beat a random
memory by 2.17 points [1.41, 2.94] and
keeping the most recent tests by 1.43
[0.79, 2.09]. Against remembering the lead
alone it gained 2.14 [1.41, 2.88].

* Give each function a weight of one over
  one plus its lead in tests passed over the
  runner-up. For a test, sum products of
  weights across pairs of names it can call.
  Reconsider the top batch each time new
  tests arrive. When dropping a test, add its
  evidence to the margin for each name and
  discard its inputs. Keep contributions of
  the replayed tests separate.
* Limiting replay to tests where a substitution
  changed success **now** recovered 69.88%,
  a loss of 2.10 [1.49, 2.72]. Carrying
  the best choice supported by discarded tests
  separately also worked at 72.19%. Its gain
  of 0.20 [−0.03, 0.43] does not justify the
  extra state. With the simpler rule, final
  recovery varied from 71.29% to 72.70%
  across orders. On clean data it matched
  refitting at 96.38%.
* Replaying uncertain pairs averaged 55.52%
  over prefixes vs 54.62% refitting and
  54.79% updating every old test. Final
  recovery fell 1.39 points [0.58, 2.20]
  below refitting at 73.38%, and 0.43
  [−0.09, 0.94] below updating at 72.42%.
  Correct execution on other roots was
  73.02% with uncertain pairs.
* Relative to refitting, the learner used
  18.54% of serialized bytes and 24.65% of
  applications on unreliable tests. It used
  18.74% and 22.62% on clean tests. Updating
  all stored tests with cached votes across
  batches required only 16.04% and 12.72% of
  the applications respectively. Replay saves
  memory at a real computational cost compared
  with that procedure.
* Reconstructed the random reservoir and
  both time controls. The no-replay control
  reproduced every previous choice and work
  count. Paired 95% intervals over roots,
  averaging over draws and orders first.
  This comparison reuses the discovery tasks.
  It leaves open whether test length alone or
  the frequency of each name explains the gain.
  Registered in `cefa6906`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28to-frozen.json`, `d28to-results.json`,
`d28to.log`, `d28toscore.log`,
`launch/d28tocore.py`, `launch/d28togrid.py`
and `launch/d28toscore.py`.

## Before giving credit to the uncertainty calculation

A long test has more pairs of names.
An uncertain name may just have appeared
rarely. Determine whether to simplify
the replay rule. Use the exact procedure
above on the unreliable panel and the
same streams with new draws. Replicate
on seeds 941298 through 941300 from the
same task pool. The goals and held-out
roots stay fixed. Only the observed and
checked coordinates change.

* Rerun the pair rule, no replay, recent,
  random, all tests kept with affected
  updates and refitting. Compare summing
  one per pair, summing the pair products
  with named margins randomly reassigned
  within the menu type and with uncertainty
  given by inverse one plus cumulative
  observations of a name. Count an
  observation once per lesson containing
  the name. Every name has a known type.
* Distinguish multiplicity from interaction.
  Try the average pair product among
  tests with at least two names, the single
  largest product, and sum and maximum
  uncertainty over names. Keep assigning zero
  uncertainty to a name with no alternatives,
  except in the pure count of pairs.
  Shuffle leads with a separate generator
  using 14814 in place of 14813.
* Report the same scores and order checks.
  Expect at least one point on final recovery
  over counting pairs, shuffled leads and
  recent tests with positive paired lower
  bounds on the new draws. Demand a positive
  lower bound over the best single-name rule
  and inverse frequency before attributing the
  gain to pairwise uncertainty itself. Prefer a
  simple rule within half a point on average
  and at the end on both panels of draws.
  Repeat and audit the original rule exactly.
  Training discovery only. Prefix `d28tq`,
  2026-12-30 Pacific.

## Replay gains repeat but the credit for uncertainty does not

![Recovery on both observation draws and the final contrast on the new one](../reports/learning-value-20261221/which-uncertainty-matters-for-replay.png)

**There is a gain over random replay.
The need for a separate uncertainty
estimate per function remains unclear.**
On new draws the pair rule recovered 72.24%
of complete programs vs 70.86% with random
replay, 71.48% with recent examples and
71.49% counting pairs. Its smallest lead
over these was 0.75 points [0.29, 1.22].
That misses the one-point prediction.

* Reassigning the leads at random among
  names with the same signature recovered
  72.23%. The gain over this control fell
  from 0.70 [0.20, 1.19] on the original
  draws to **0.01 [−0.51, 0.56]**. Only
  replay priorities were shuffled. The
  margin for discarded evidence stayed
  attached to its own name.
* Summing weights for individual names
  gave 72.20% and using the maximum 71.46%.
  Pair products gained 0.04 [−0.31, 0.38]
  over summing weights and 0.35 [−0.03,
  0.72] over inverse frequency. Summing
  weights trailed by 0.55 points at the end
  and 0.59 on average on the original draws.
  Taking only the strongest pair trailed by
  0.74 [0.44, 1.03] on new draws. Keep both
  sums in the next comparison.
* Across orders the pair rule finished at
  71.77% to 72.54% on new draws. It used
  24.39% of refitting calls and 18.59% of
  saved bytes. It recovered 56.45% on
  average over prefixes. Updating every
  old test gave 56.84% on average and
  73.62% finally at 15.72% of refitting
  calls. Refitting reached 73.74%.
* This is fresh observation noise on the
  same roots and targets. Rechecked the
  search and withheld coordinates, source
  exclusions, repeated work and choices.
  The original replay runs reproduced.
  Paired 95% intervals by root. Registered
  in `00d2c32b`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tq-teacher.json`, `d28tq-frozen.json`,
`d28tq-results.json`, `d28tq.log`,
`d28tqgrid.log`, `d28tqscore.log` and
under `launch/` see `d28tqteach.py`,
`d28tqcore.py`, `d28tqgrid.py` and
`d28tqscore.py`.

## Before transferring the memory rule to stack programs

Can the same memory handle tree-shaped
programs with larger menus? It is enough to
estimate **differences** in the success of
alternative functions. If an old test no
longer passes because of a separate edit,
it can give the wrong incentive to change a
function now. Track this first by how well
the learner identifies functions at each
prefix of a stream.

* Start with the [single-pair training
  observations](learning-from-unreliable-callers.md#repeated-corrections-can-replace-the-initial-search).
  Include the erroneous submissions.
  Use multi-operation lessons first and
  also include all callers. No evaluation
  grades, original names or held-out
  training sources available to the learner.
  Keep the typed interfaces. No mark for
  using each operation exactly once.
* Split into eighths, use forward, reverse
  and seeded shuffled order as above. Use
  all original draws from the archived
  anonymous lessons. Try the same choices,
  margin and signed table methods. Compare
  to keeping all tests with affected updates
  and to a fresh fit after each batch.
  Count all bounded calls, including the
  refresh before discarding tests. For a
  test of one shared name, the set of
  passing alternatives stays valid across
  changes. Reuse that set without testing
  it again while the test remains live.
  Measure serialized evidence size and
  compare to refitting just at the end too.
* Add the same one-batch replay of uncertain
  pairs and the sum of single uncertainties.
  Use all names in the supplied tree as
  dependencies. Compare with random, most
  recent, counting pairs and shuffling the
  leads within argument signature. Keep
  the leads for discarded tests only. Reuse
  the random tie and shuffle rules above.
  Measure final serialized bytes and calls
  across all updates. A temporary live cache
  is outside the comparison of saved states.
* On excluded sources report the fraction of
  complete programs recovered, paired by
  generating source after averaging orders
  and draws. Unseen names are errors. Verify
  the last refit against the earlier one.
  Check the computational tradeoff with a
  learner that keeps and updates old tests.
* Seek a positive gain over choices alone
  with the lower paired 95% bound above
  zero, no more than two points behind
  refitting in the final and average
  predictions, at least 50% fewer calls
  than repeated refits and at most 25%
  of the bytes on the all-caller panel.
  Require at most three points lost with
  multi-call lessons alone. Prefer the
  margin if within half a point of a more
  expensive qualifying approach. Require
  a positive lower bound over random and
  recent replay for a claim about selection.
  Take a qualifying procedure to a solving
  study that reports what else must be
  kept to learn the search policy.
  Training only. Prefix `d28tm`,
  2026-12-30 Pacific.

## On stack programs replaying tests of individual functions matches keeping all tests

![Recovery and evidence retained on anonymous stack programs](../reports/learning-value-20261221/remembering-which-stack-tests-to-keep.png)

**Keep a lead per function and one batch of
tests.** Rank tests by the sum, over distinct
names, of one divided by one plus the lead.
On all lessons this recovered 95.46% of
whole programs on excluded sources and
86.18% averaged over the stream. Keeping
all tests and updating affected ones also
gave 95.46% and 86.18%. Refitting at each
update gave 95.37% and 86.03%. These are
recovered identities. They do not measure
success at solving new tasks.

* At the end the gain was 4.09 points
  [3.61, 4.60] over remembering only choices,
  0.87 [0.58, 1.21] over keeping only leads,
  0.69 [0.44, 0.97] over random replay and
  0.53 [0.29, 0.79] over replaying the most
  recent tests. Summing pair products gave
  95.02%, just 0.09 [−0.14, 0.31] above
  recent tests. The shuffled lead control
  used pair products too. It does not isolate
  lead assignment for the individual sum.
* With multi-operation lessons alone the
  individual sum recovered 94.58%, up 0.51
  [0.29, 0.75] over random and 0.45
  [0.23, 0.68] over recent. Refitting got
  94.25%. Keeping the leads alone recovered
  93.27%. On all lessons leads alone were
  within a point of refitting, on average
  and at the end. They qualify but missed
  the half-point preference over replay.
* On all lessons, replay used 17.49% of
  final serialized evidence and 24.39% of
  calls vs repeated refits. **If storage is
  cheap, updating old tests uses fewer
  calls** at 13.30%. Replay cost 13.38% more
  calls than a single fit at the end. Leads
  alone used 1.63% of evidence and 58.98%
  of even that single fit's calls. The byte
  comparison excludes temporary storage,
  the search policy and its fitting data.
* Audited submissions, masked wiring, desired
  pairs, fold exclusions, retained indices
  and the final refits against the previous
  study. Paired 95% intervals by generating
  source after averaging draws and orders.
  Training only. Registered in `9e14e26e`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tm-frozen.json`, `d28tm-results.json`,
`d28tm.log`, `d28tmscore.log` and under
`launch/` see `d28tmgrid.py` and
`d28tmscore.py`.

## Before using replay to teach a solver

Keeping a difficult test can help decide
which operation a name represents. It can
also bias estimates of how often to use it.
My prediction is that it pays to **separate
the examples for the two decisions**.

* Take the frozen all-lesson assignments
  above. For a control with access to all
  original training pairs, use the choices,
  leads, uniform replay, individual sum and
  final refit. Use only the same single pair
  per submitted program. Learn up to 96
  reusable functions and fit the same PCG
  prices at penalty 16. This control requires
  the original lessons again even if the
  assignment learner discarded them.
* For a learner with limited memory use
  only the retained batch for both functions
  and prices, with either uniform or
  individual-sum replay. Also try fitting
  from the uniform reservoir with the sum
  learner's assignments or leads alone.
  The uniform reservoir uses the very
  same independent random keys as before.
  Report combined serialized evidence
  including any extra reservoir, counting
  only one copy of shared records.
* Keep the original observation draws and
  stream orders. Use the stream's arrival
  order to fit on retained lessons and
  original order for the full-data control.
  Freeze before grading. Compare with the
  earlier ordinary and verified learners
  and fixed search on excluded training
  sources at 100k attempts. Average across
  draws and orders before pairing by source.
  Also check a shorter 10k deployment,
  wrong answers, long programs and actual
  work. This screen holds deployment caps
  fixed. It does not compare total time.
* Look for the sum with all lessons within
  half a point of the final refit. Require
  the lower paired 95% bound above zero for
  a solve gain over remembering choices.
  For limited memory seek at least 75% of
  the full refit's solve gain over fixed
  search with at most 35% of saved bytes.
  Require a positive lower bound over using
  the sum-selected batch for pricing to
  claim a benefit from independent sampling.
  If the smaller sample loses too much, try
  storing the information needed for credit
  assignment separately from the inputs.
  Training only. Prefix `d28tr`, 2026-12-30
  Pacific.

## Before reproducing replay through the public learner

The sum of individual uncertainty gave the
best stack recovery under the saved evidence
limit. Check the same rule in the public
Python learner with one optional replay
budget. Without replay keep just the leads.
Use fixed menus from the supplied interfaces.
Do not guess unseen names for grading.

* Repeat all original and fresh unreliable
  multi-call streams, with the same draws,
  orders, splits and random keys for ties.
  Compare prefixes against the earlier
  Python implementation. Check functions,
  leads, stopping, calls including any last
  refresh and which tests survived.
  Require the same choices and work for
  the lead rule. For replay check the same
  too, and examine any effects of floating
  point ties. The public sum must work for
  names that cannot be sorted together.
  Report any discrepancies.
* Unit test control flow that reads a name
  only after a proposed change, simultaneous
  changes at the pass limit, transient
  evidence and removal of replay votes.
  This is a reproduction and code check.
  No new accuracy claim, dev or locked
  test. Prefix `d28ts`, 2026-12-30 Pacific.

## The public Python learner reproduces the stored choices and work

![Public replay on both discovery streams](../reports/learning-value-20261221/online-python-function-learner.png)

[FunctionLearner](../experiments/function_tests.py)
matched **100%** of previous prefix records
for choices, leads, retained tests, uncached
applications, passes and stability. This held
for leads alone and for replay by the sum
of individual uncertainties. The public
implementation sums accurately without
sorting the names. No tie changed the result.

* The earlier multi-call recovery with replay
  was 71.44% vs 69.84% on the original inputs
  and 72.20% vs 70.19% on fresh observations.
  Paired gains by root were 1.59 points
  [0.94, 2.27] and 2.01 [1.29, 2.73].
  The figure reuses the same trajectories
  and the same tasks.
* The public method gets fixed menus from
  the interfaces. Unseen names retain their
  default choice and are left unknown for
  scoring. The [guide](../docs/GUIDE.md#learn-functions-from-noisy-python-tests)
  includes a conditional example. The larger
  reproduction covers unary chains only.
  Code and registration `b1caf8e0`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ts-frozen.json`, `d28ts-results.json`,
`d28tq-results.json`, `d28ts.log` and
`launch/d28tsgrid.py`.

## A good memory for testing is a poor sample for teaching search

![What the solver learns from the retained tests](../reports/learning-value-20261221/which-demonstrations-teach-search.png)

**Keeping only the most uncertain tests for
both jobs erased the solve gain.** The
learner solved 69.78% at 100k, vs 69.80%
for fixed search. Keep the same guesses at
function meanings and give it a uniform
sample instead to learn the library and
prices. That reached 71.16%, up 1.38 points
[0.42, 2.33]. The corresponding 10k gain
was 2.29 [1.33, 3.27].

* With the whole archive available for
  teaching search, selective replay reached
  **74.79%** vs refitting at 74.78%, up
  0.01 [−0.09, 0.10]. It beat keeping just
  choices by 0.38 [0.19, 0.57] overall and
  0.87 [0.43, 1.33] at four or more steps.
  **Keeping only the leads** also solved
  74.79%, gaining 0.38 [0.21, 0.56] over
  choices. The extra function recovery from
  replay did not buy more solves. The
  verified learner with named programs
  and the original shown pairs got 75.74%.
* With a uniform sample for both jobs the
  solver reached 71.19%, retaining only
  27.90% of the full refit's gain. The
  target was 75%. These learners received
  12.51% of the original lessons to build
  their library and prices. The uniform
  sample recovered 4.05% of the full
  library, the hard sample 7.06%. This
  comparison changes both the library and
  its training data. It cannot identify
  which contributes more to the loss.
* Hard replay for both decisions used 17.49%
  of the final evidence bytes but required
  35.35% more deployment attempts than the
  refit. The extra uniform sample brought
  saved evidence to 29.60% and the excess
  attempts to 23.44%. Count the replay
  record plus the serialized extra examples
  with their keys, excluding overlaps. All
  full-data fits need the original archive
  again, shown as 100% regardless of extra
  state. The deployed policy, temporary fit
  storage and the experimental audit logs
  are outside these percentages.
* Checked fold exclusions, masked calls,
  sample selection, archived controls and
  independently reconstructed selected
  fits. Regraded every frozen program. The
  evaluation uses training sources excluded
  from learning. Paired 95% intervals by
  source after averaging orders and draws.
  Deployment caps match. No claim about
  total time. Registered in `0b62a596`,
  2026-12-30 Pacific.

Next try [learning the policy before binding
the functions](learning-a-plan-before-its-functions.md).

See `checkpoints/learning-value-20261221/`
for `d28tr-models.json`, `d28tr-frozen.json`,
`d28tr-results.json`, `d28tr.log`,
`d28trscore.log` and under `launch/` see
`d28trrun.py`, `d28trfit.py`, `d28trgrid.py`
and `d28trscore.py`.
