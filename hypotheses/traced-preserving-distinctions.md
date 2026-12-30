# Can search teach us when it is worth losing information?

## Before checking conflicting observations, 2026-12-26 Pacific

If the outputs on two examples differ but a fragment
produces the same intermediate on them, **no unary
function** of that intermediate can answer the
question. This follows from determinism alone. For
a binary call the same argument works if both inputs
agree across the pair. The call can still be useful
if a later step supplies the missing distinction.
Learn which operations have been useful that way.

* This uses an asymmetric relation between values
  and goals, motivated by [oriented metrics](https://arxiv.org/abs/2511.02491).
  Represent a column by the pairs with **different
  desired outputs** but equal computed values. A
  proposed binary call has a conflict if the masks
  intersect. Consider `x + x` where x has lost
  a necessary distinction. The operation cannot
  finish the program. If a second column y distinguishes
  those inputs, `x + y` can still work. Check all
  pairs before marking it as clear. This is different
  from [delaying by type](traced-learning-completion-costs.md)
  or [suppressing a pair of operators](traced-expression-grammar.md).
* Reproduce the [ungraded practice](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  trajectory at 25k, order zero on training. Record
  forward proposals, conflicting proposals and uses
  of conflicting calls on the actual submitted trees.
  Include earlier mistakes, reads as operands and
  learned rules at joins. Forbid a conflicting forward
  call of an original operator when no submitted path
  ever used that operator with conflicting operands.
  Always allow constant production, reads and inverse
  checks. Keep all new operations, since their names
  vary between updates. Make every change before
  executing the call. No changes to prices or examples.
* Report the share of nonconstant work with conflicts,
  and the opportunity to skip proposals. Replay the
  practice decisions, definitions and weights. Hold
  the learner fixed on tune. Compare original, off,
  all conflicts forbidden, all base conflicts forbidden,
  the learned exception list, a within-signature
  permutation and the same size exception list chosen
  by ordinary call frequency per signature. Charge
  calls actually tried. Check no skipped call could
  solve directly. A ban can also remove an operand
  needed for a future join. Include a study with
  conflicting proposals charged against the limit if
  the main variant gains efficiency.
* Screen at 10k and 100k with the same learned
  inverse menu, lifting, 10% reverse share, lazy
  evaluation and caching. Predict a larger benefit
  late. Advance on a mean solve gain of half a point
  or no loss with at least 10% savings on both
  deployment clocks at 100k. Require no average loss
  on 4+ and improvement over blindly banning all
  base conflicts before attributing an advantage to
  the learning rule. Repeat with all training orders,
  charge input preparation, discovery, learning the
  exceptions during practice, deployment and grading.
  Give cheaper controls extra attempts to cover both
  clocks. Require a positive lower paired 95% bound
  on excluded training sources for any solve claim.
  No dev or locked test. Evidence prefix `pdi` under
  `checkpoints/learning-value-20261221/`.

## Conflicting operands are common and sometimes useful

**No gain on tune.** During practice, 44.77% of
nonconstant proposals could not finish the program
because their operands had lost a required distinction.
Yet 10.66% of submitted programs contained such a call.
Learning exceptions from those uses allowed conflicting
inputs for 22.99% of the original nonconstant operations.

| Policy | 10k | 4+ | 100k | 4+ | Skipped at 100k |
|---|---:|---:|---:|---:|---:|
| Unchanged | 67.70% | 51.33% | 72.16% | 61.95% | 0.00% |
| Learn exceptions | 67.35% | 50.44% | 71.82% | 61.06% | 6.15% |
| Ban all original conflicts | 67.35% | 50.44% | 71.82% | 61.06% | 19.87% |
| Frequency exceptions | 67.35% | 50.44% | 71.82% | 61.06% | 5.46% |
| Random exceptions | 67.35% | 51.33% | 71.82% | 61.06% | 12.18% |
| Also ban conflicts on new functions | 67.01% | 51.33% | 71.13% | 61.06% | 26.04% |

* The skipped share is of all forward proposals in
  the corresponding search. The solver can spend the
  released attempts elsewhere. At 100k the learned
  filter still cost 3.11% more deployment CPU and
  3.60% more elapsed. It left wrong answers unchanged
  at 20.96%. Stop before the charged-skip test.
* On unfiltered tune searches the conflicting share
  of nonconstant proposals fell from 41.30% to 35.18%
  with more search. The share of submissions using
  at least one was 9.88% and 9.23%. A filter that is
  sound for answers can discard useful intermediates.
* Checked 25k practice history and weights, disabled
  and profiled parity, proposal accounting and grades.
  Repeated the ordinary 10k control after compilation
  in a private build directory. Same decisions and work.
  On warm clocks 12.5k covered the learned filter and
  reached 68.38%. Evidence in `launch/partsearch.py`,
  `launch/partition-src/`, `launch/partgrid.py`,
  `necessary-observations.log`, `pdi-results.json`,
  `launch/lcwarm.py` and `lc-pdi-warm.json`.
  2026-12-26 Pacific.

## Before delaying a call with a conflict

The earlier run skipped calls and lost useful
intermediates. What if the search could keep
every one available? Use a fact about the
proposed operands. A deterministic operation
has the same answer on two equal inputs.
When all its arguments agree on two examples
and their goal values differ, the call cannot
finish the problem. This applies even with an
unfamiliar instruction set. Count the attempt
as usual. Ask when the first example actually
needs to be run.

* Instrument ordinary 100k training tune,
  with the one-pass library, learned prices,
  type delays, cached calls, refined ordinary
  joins and the usual 10% reserve. Repeat with
  the fixed learner before practice. Also check
  learned prices at 25k. Verify that the new
  observer leaves answers, work and grades
  unchanged. No tuning or learning from these
  measurements on dev.
* Consider the first visit to each proposed
  operand tuple, before evaluating anything.
  Count conflicts from the complete input
  columns. Try a single witness pair, any
  witness, and adding the earlier learned
  [result-kind prediction](traced-delaying-families-of-calls.md).
  Keep the latter separate since it can
  be wrong. Compare to an oracle identifying
  every call that cannot match the first
  goal result.
* Charge a postponed proposal in full once
  forward promotion could consume it or
  backward search starts. Check how much
  remains without that blanket backward charge
  when the number of actual probes and their
  required distinctions are known. Inspect
  cache misses and fuel as well as attempts.
  A saved first miss may have to be paid later
  on another call. Account for repeated keys.
* I expect conflicts on at least 20% of the
  proposals. Try a timed schedule if postponing
  them alone until any backward lookup could
  avoid 5% of VM executions or 10% of fuel.
  If only the finer measure clears this threshold,
  investigate an index. Otherwise check where
  the lost opportunity went. No dev or locked
  test. Prefix `d28kp` in the main checkout's
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A conflict delays many attempts and few executions

![Work that could wait after an argument loses information](../reports/learning-value-20261221/lost-distinctions-and-execution.png)

**Do not build the conflict index.** At
100k with the learned policy, 32.79% of
forward proposals had lost a distinction
between the examples they needed to solve.
Only 3.68% of actual executions were first
calls exclusive to these proposals. With
subsequent demands, the estimate falls to
2.33% of executions and 2.99% of fuel.

| Lost distinctions | Proposals | After promotion | Any join | By actual queries | Fuel by queries |
|---|---:|---:|---:|---:|---:|
| Learned at 100k | 32.79% | 3.15% | 1.27% | 2.33% | 2.99% |
| Learned at 25k | 36.08% | 4.66% | 1.97% | 3.47% | 3.91% |
| Fixed at 100k | 46.55% | 7.37% | 3.83% | 4.40% | 5.89% |

* After the proposal column the next three
  percentages are shares of all VM executions
  that could be avoided. We charged a proposal
  if its layer could be promoted. For backward
  search either charge all candidates or count
  layers visited for the left operand and
  requested complements with every required
  equality. With one pair only, the latter
  estimate was 0.98% at 100k after learning.
* Tracked the outer execution cache by word
  and argument IDs. Charged a miss if any
  visit needed it. Nested work charged in
  fuel can already be cached by the interpreter.
  The observer preserved every decision,
  grade and logical work counter. Training
  tune only. No scheduling or timing claim.
* With an oracle for mismatching the first
  result, the finer estimate rises to 14.67%
  of executions. The previous prediction of
  an incompatible [result kind](traced-delaying-families-of-calls.md)
  reached 3.63%, or 5.24% combined with
  conflicts. It can be wrong. With fixed
  search the kind prediction alone could
  avoid **10.64% of executions and 15.05%
  of fuel**. This uses information from
  verified practice, unavailable before that
  practice. Try learning from probes alone
  for [the first search](traced-delaying-families-of-calls.md#before-learning-what-to-delay-before-practice).
* Registration `accc9a0d`. See
  `d28kp-results.json`, `launch/d28kpgrid.py`,
  `launch/d28kpcreate.py`, `launch/d28kpsurvey.hpp`,
  `launch/d28kpprime.py`, `launch/d28kpentry.py`,
  `launch/d28kpcell.sh`, `d28kpbuild.log`
  and `d28kp.log`. 2026-12-29 Pacific.

## Before using conflicts where an argument cannot be added later

Revisit the first observation on the typed discovery
stream. Every call acts item by item. There is no
second operand to restore a lost distinction. If
two equal values still need different answers, the
whole subtree is useless. This is also an important
control for [delays based on remembered mismatches](learning-when-a-call-cannot-finish.md).
A remembered call may help by avoiding destinations
a cheap structural test can already recognize.

* Repeat the typed prefix experiment at 256 calls,
  order zero on the original target stream. Use
  ordinary learned action prices, forward and with
  learned inverses. Keep the initial 12.5% of requests
  identical to locate the value of each change on
  later searches. Use final grading equality on the
  desired items. Detect collisions of current items
  only for exact integers, booleans, strings and
  bytes. Avoid inferring indistinguishability from
  the relaxed keys for other types.
* On the first encounter with each state, omit its
  descendants if it has collapsed a required pair.
  Test this alone, remembered delays alone, and both.
  Also use earlier executions to predict a collapse
  **before** running the call. Skip if both old
  responses to a conflicting pair are known and
  equal. Use the same frozen observations as the
  delay method. Check every skipped call separately
  with the original executor, keeping audit calls
  outside the search and invisible to learning.
  Check at least one signed zero, a repeated input
  with equal and unequal goals, and the unfiltered
  programs and execution limits. Regrade every
  submitted program. No time claim yet.
* Predict that omitting descendants helps over the
  ordinary queue and that prior evidence still buys
  more solutions after that check. For timing require
  at least +0.50 solve points with a positive paired
  lower 95% bound by input root over the ordinary
  learner and a positive change on 4+. Before
  crediting learned evidence require at least +0.50
  with positive lower bound over the structural
  check alone. Prefer the simpler rule in a tie.
  No stack, dev or test. Evidence under
  `checkpoints/learning-value-20261221/`,
  prefix `d28qn`. 2026-12-30 Pacific.

## A lost distinction rules out the remaining branch

![Testing conflicts on a machine without second operands](../reports/learning-value-20261221/a-lost-distinction-stops-a-branch.png)

**Use the structural check as a control.**
With learned inverses, checking a state after
execution alone gained 3.24 points [2.45, 4.10].
Predicting a collapse from earlier executions
added 0.96 [0.53, 1.44] over that. Including
delays too added 1.12 [0.43, 1.81] over the
structural check. These comparisons use one
ordering and count calls. Prediction time is
still unpaid.

| Check at 256 calls | Forward | 4+ | With inverses | 4+ |
|---|---:|---:|---:|---:|
| None | 36.01% | 4.79% | 39.89% | 11.25% |
| Delay only | 39.36% | 7.98% | 41.54% | 12.26% |
| After execution | 39.41% | 8.40% | 43.14% | 15.11% |
| After and delay | 41.60% | 11.42% | 43.72% | 15.03% |
| Before and after | 40.00% | 9.32% | 44.10% | **16.20%** |
| Before, after and delay | **42.45%** | **12.26%** | **44.26%** | 15.79% |

* With inverses, earlier observations prevented
  11.53% of later forward attempts under the two
  checks alone. Every shadow execution confirmed
  a conflict. On the original stack problem a
  second argument can restore lost information.
  Do not apply this pruning to an arbitrary stack
  fragment. It works here because all remaining
  operations are deterministic itemwise maps.
* All arms included the same initial batch. The
  ordinary and delay arms matched prior programs
  and calls, including backward proposals. Checks
  on signed zero, repeated items, protected
  argument types, and all returned paths passed.
  The first run failed because of a local name
  collision. Renamed the flag and started over.
  Registered in `4cf2827f`. See `d28qn-frozen.json`,
  `d28qn-undofrozen.json`, `d28qn-results.json`,
  `launch/d28qncore.py`, `launch/d28qngrid.py`,
  `launch/d28qnfcore.py`, `launch/d28qnfix.py`,
  `launch/d28qnscore.py` and
  `launch/plot-a-lost-distinction-stops-a-branch.py`.
  2026-12-30 Pacific.

## Before paying to predict a lost distinction

* Time the public typed solver at 256 calls. For all
  new variants also move preparation of the goal key
  outside the search loop and compare item types
  before constructing the candidate answer key.
  Preserve the separate search keys for signed zero.
  Give the same change to the ordinary solver as
  a control. Use the first 12.5% for observation or
  the ordinary search as before. Include all training,
  search, reading and replay in fresh processes.
* Compare rejecting a conflict after execution alone,
  adding the check before execution, adding the
  mismatch delay, and using all checks. Test a
  collision before constructing a full state key.
  Reuse earlier answers only on exact simple items.
  Delay looking at the table until a state becomes
  due. Reconstruct all reference programs and call
  counts, including submissions, the initial observations
  and learned updates. No time credit for any method
  that changes these decisions.
* Begin with order zero in forward search and with
  learned inverses. Choose ordinary and structural
  controls at the first limit covering both clocks
  of each candidate. Start at 256, add calls in
  increments of 6.25% of the original up to 150%,
  then test 200% and keep doubling if necessary.
  If a control costs more at 256, keep 256. Freeze
  costs before new grades.
* Expect the simple post-execution test to help
  over optimized ordinary search. Expect at least
  one method using earlier observations to help
  further in forward search. For each deployment
  repeat structural checking on both streams in
  orders 0, 1, 2 at +0.50 points with positive
  paired 95% lower bound and positive 4+ change
  over optimized ordinary at covered cost. Repeat
  the least complex memory method that also passes
  the same requirements over structural alone,
  preferring the collision check, then delay, then
  both. Require the same results on both streams
  after the repeats. No stack or test. Prefix
  `d28qo`. 2026-12-30 Pacific.

## Both search directions benefit from rejecting lost distinctions

![Solve rates and costs including learning](../reports/learning-value-20261221/when-equal-items-must-differ.png)

**Stop expanding an itemwise chain when it merges
values that must end differently.** With learned
inverses, this saved 7.16% CPU and 4.97% elapsed
on the original destinations, with still larger
savings on changed destinations. It also solved
more. In forward search alone it paid to remember
the earlier calls that rule out one last step.
[Delay those calls](learning-when-a-call-cannot-finish.md#waiting-to-look-up-a-state-saves-time-in-forward-search)
since they can still make useful intermediates.

| Targets | Method | Comparison | Solve | Difference in points, paired 95% | 4+ vs comparison |
|---|---|---:|---:|---:|---:|
| Original | Inverses, stop | 39.38% | **42.59%** | +3.21 [2.61, 3.83] | 14.47% vs 10.97% |
| Changed | Inverses, stop | 38.76% | **42.34%** | +3.58 [2.91, 4.27] | 14.09% vs 10.47% |
| Original | Forward, stop | 35.00% | 38.40% | +3.40 [2.80, 4.02] | 7.39% vs 4.34% |
| Changed | Forward, stop | 34.02% | 37.25% | +3.23 [2.62, 3.87] | 6.42% vs 3.35% |
| Original | Forward, stop and delay | 39.88% | 41.28% | +1.40 [0.89, 1.93] | 10.75% vs 8.96% |
| Changed | Forward, stop and delay | 39.10% | 40.71% | +1.61 [1.08, 2.15] | 9.97% vs 8.17% |

* Stop compares to optimized ordinary at 256.
  Adding delay at 256 compares to stopping alone
  at 304, the first limit covering both median
  clocks. The margins on elapsed for delay were
  only 0.81% and 1.05%. Each effect was positive
  in each order. The streams share starting inputs.
  Each method starts learning from scratch and pays
  for reading requests, observing the first 12.5%,
  fitting, using the model and verifying submissions.
  Intervals resample starting inputs.
* Preparing the goal once and comparing types first
  saved 20.61% to 26.42% CPU and 17.60% to 21.58%
  elapsed across deployments without changing a
  single path or call count. No credit for these
  savings in the comparisons above.
* In the initial order, predicting a merge before
  execution lost to stopping alone at higher limits,
  40.00% vs 40.80% forward and 44.10% vs 45.80%
  with inverses. Adding delay to prediction reached
  42.45% vs 41.54% and 44.26% vs 46.54%. Just
  stopping and delaying was simpler and passed the
  forward screen at 41.60% vs 40.11%. With inverses
  it lost at 43.72% vs 44.63%. No repeat there.
* The replay audit reproduced the earlier pilot's
  paths and charges and rebuilt each fit. A stack
  program can read another operand. This proof
  only applies where no later step can restore
  lost distinctions. Registered in `a784cb49`.
  See `d28qo-frozen.json`, `d28qo-results.json`,
  `d28qorep-frozen.json`, `d28qorep-results.json`,
  `launch/d28qocore.py`, `launch/d28qoentry.py`,
  `launch/d28qogrid.py`, `launch/d28qoscore.py`,
  `launch/d28qorepgrid.py`, `launch/d28qorepscore.py`
  and `launch/plot-when-equal-items-must-differ.py`.
  2026-12-30 Pacific.

## Before using the reusable typed solver

* Recheck the qualifying methods through the public
  Python interface. Compare the old solver, preparing
  the goal once, rejecting merged values, and in
  forward search also delaying calls from item
  observations. Use the same typed streams, orders
  and total cost accounting. Verify the same paths,
  charges and updated weights against the pilot at
  256, including every practice batch. Verify all
  answers independently after freezing costs.
* Expect at least 10% savings on both clocks from
  preparing the goal once with identical solutions.
  Apply the previous comparisons, control limits
  and decision rule to each additional method.
  Keep the simplest method that survives the cost
  comparison in each direction. No stack or test
  claim. Prefix `d28qp`. 2026-12-30 Pacific.

## The public solver preserves every search decision

![Solve rate and savings with typed search](../reports/learning-value-20261221/stopping-a-unary-search.png)

**Use [pruning with learned inverses](../docs/GUIDE.md#keep-the-differences-the-answer-needs).**
The [public solver](../experiments/typed_prices.py)
matched the pilot on 100% of programs, charges,
inverse proposals and learned updates at 256.
The paired differences and intervals for the
comparisons in the preceding table are unchanged.
Independent replay also passed.

| Targets | Change | Solve | CPU saved | Elapsed saved |
|---|---|---:|---:|---:|
| Original | Inverses, prune | 39.38% → **42.59%** | 7.76% | 7.37% |
| Changed | Inverses, prune | 38.76% → **42.34%** | 4.58% | 1.22% |
| Original | Forward, prune | 35.00% → 38.40% | 10.57% | 5.86% |
| Changed | Forward, prune | 34.02% → 37.25% | 10.72% | 7.86% |
| Original | Forward, also delay | 39.88% → 41.28% | 3.34% | 0.21% |
| Changed | Forward, also delay | 39.10% → 40.71% | 2.94% | 1.75% |

* Pruning compares to the optimized solver at
  256. The optimization alone saved 21.40% to
  23.90% CPU and 18.07% to 21.64% elapsed
  without changing decisions. The public code
  looks up a required answer for each value in
  one pass instead of comparing every pair.
* [Delay](../experiments/typed_evidence.py)
  compares to pruning at 304. Treat elapsed as
  close. Relative to optimized forward search
  at 256 it took **3.61% more** elapsed on the
  original and 0.44% more on changed targets.
  Giving ordinary search 272 covered both clocks
  in both streams and reached 35.50% and 34.61%.
  The first 12.5% paid to collect responses and
  later requests used a frozen table. The overall
  cost includes fitting, use and verification.
* Unit tests cover unsuccessful practice, price
  ties, reopening, signed zero and exhaustive
  search on a small finite machine. No new
  independent inputs, stack evaluation or test.
  Registered in `2281b514`, code in `76f36f3f`.
  See `d28qp-frozen.json`, `d28qp-results.json`,
  `launch/d28qporiginal.py`, `launch/d28qpentry.py`,
  `launch/d28qpgrid.py`, `launch/d28qpscore.py`
  and `launch/plot-stopping-a-unary-search.py`.
  2026-12-30 Pacific.
