# Can one final result teach several decisions?

## Before removing the answer between two calls

A programmer can leave choices to a learner.
If a transformation is followed by a test,
neither choice alone determines whether the
result is right. Assigning credit independently
can reward incompatible combinations. Learn
from all combinations that succeed using only
the final result and the external inputs to
the fragment. This draws on [probabilistic
logic programming with learned
choices](https://arxiv.org/abs/1805.10872)
and [learning from unnamed operations](traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order).

* Reuse the verified fixed-price practice of
  that study. Hide operation names. Partition
  each computation in postorder, pairing each
  unpaired parent with its first unpaired
  non-read child when available. Keep remaining
  operations as singletons. Show the kind of
  each argument, wiring, external operands and
  final output of each group. Hide the result
  on the internal edge. No grade, reference
  or named action in a learner record. Keep
  full visible task features as before.
* Enumerate every well-typed choice for
  each site. For pairs, evaluate the child
  and pass the result to its parent. Keep
  exactly the assignments giving the requested
  result over the observations. Compare one
  seeded example per task and all shown pairs.
  Check that the original actions occur in
  the matches independently. Keep any unmatched
  site in coverage. Compare a sample to an
  independent exhaustive enumerator.
* Initially divide a vote among joint
  assignments uniformly. Reweight by the
  product of learned action frequencies, with
  one pseudo-count per action, for three
  updates. Fit the ordinary PCG predictor on
  the resulting expected counts. Compare
  dividing independently over the surviving
  actions at each site with identical updates,
  no updates, choosing a single solution by a
  shared random action order, and conditioning
  the updates on the full request. Use typed
  candidates alone and known action names as
  controls. Check that the marginals sum to
  one vote per inferred site.
* On training sources excluded from all
  fitting, measure action log loss on the
  original verified paths. Report retained
  improvement over the named frequency prior
  relative to the named conditional model,
  source-paired differences and prediction
  quality at coupled choices separately.
  Also check how often independently picking
  the preferred choices produces an impossible
  pair on the demonstrations.
* Expect at least 85% retention with full
  examples and 65% with one. Look for a
  reduction of at least 0.5% in action loss
  on coupled choices versus independent
  credit. Advance the cheapest informative
  setting to new tasks with no demonstrations
  if it meets its retention target. Count all
  teaching and inference costs in any efficiency
  claim. No dev or locked test. Seed 894191,
  prefix `d28id`. 2026-12-29 Pacific.

## A hidden value still lets an answer teach two choices

![Joint credit through a missing value](../reports/learning-value-20261221/credit-through-a-hidden-value.png)

**Joint credit retained 84.28% [81.65%,
86.97%] of the named learner's improvement
with one example and 98.22% [97.24%, 99.20%]
with all shown examples.** The improvement is
the reduction in action log loss over using
the named frequencies. It measures predictions
on excluded training sources, before search.

| How a demonstration votes | One example | All examples | Coupled, one example | Impossible pair, one example |
|---|---:|---:|---:|---:|
| Pick the first valid assignment in random order | 29.59% | 92.84% | −26.95% | 0.00% |
| Divide uniformly over assignments | 63.68% | 95.02% | 39.90% | 18.66% |
| Reweight sites separately | 79.87% | 97.82% | 64.85% | 36.81% |
| Reweight assignments jointly | 84.28% | 98.22% | 75.03% | 9.14% |
| Jointly with context | 79.93% | 94.85% | 65.55% | 4.59% |

* **What the learner does.** For each possible
  assignment of operations to the connected
  sites, run the resulting program. Give every
  successful assignment weight proportional
  to the product of its operations' frequencies.
  Divide by total successful weight. Each
  operation receives its share summed across
  assignments. Update frequencies from those
  votes with smoothing, then repeat. Fit the
  usual policy to the final votes. The
  context variant uses the fitted predictor
  during the updates too.
* An example makes choices coupled if
  individually feasible actions can be
  combined into an infeasible pair. Of all
  steps, 77.71% were paired. With one example,
  57.51% of pairs were coupled. With all
  examples, 9.33% were. Respectively 16.95%
  and 70.61% of pairs had a unique solution.
  The last column measures how often taking
  the most credited action at each site
  independently would fail the demonstration.
  Even joint training can do this. Decoding a
  whole valid assignment avoids it by design.
* With one example, joint frequency updates
  lowered loss by 1.37% [1.09%, 1.67%] over
  separate updates. On coupled choices the
  reduction was 2.16% [1.74%, 2.60%]. With all
  examples, the changes were 0.13% [−0.01%,
  0.28%] and 2.37% [1.43%, 3.45%]. Operand
  types alone lost 73.40% of the reference
  improvement relative to using the named
  frequencies alone.
* Compared the native matcher with separate
  probe calls for every observed wiring and
  signature combination on a sampled instance.
  The original assignment was in the matches
  100% of the time. Checked the derivative of
  the log probability of an accepted assignment
  by finite differences. All anonymous fits
  used the same shown task features, without
  the teacher key. Groups have observed
  boundaries and wiring. Costs and transfer
  to synthesis remain to be measured.
* Registration `1a3ef6f7`. See `d28id-anonymous.json`,
  `d28id-matches.json`, `d28id-replay.json`,
  `d28id-fit.json`, `d28id-results.json`,
  `launch/d28idteach.py`, `launch/d28idmatch.py`,
  `launch/d28idpair.cpp`, `launch/d28idcredit.py`,
  `launch/d28idlearn.py` and `launch/d28idscore.py`.
  2026-12-29 Pacific.

## Before solving new tasks from paired demonstrations

* Apply the frozen anonymous models directly.
  Restore only the public vocabulary names
  in their metadata. Use the same 10k and
  100k public searches on excluded sources
  as in [the operation boundary study](traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order).
  Same ordinary lifted vocabulary, 10% joins,
  lazy calls and price schedule. No inventions,
  trace or extra evidence for the new requests.
  Reproduce the fixed and fully named controls.
* Compare joint frequency updates, separate
  frequency updates and taking the first valid
  assignment at random, for both amounts of
  evidence. Also check equal assignment votes
  with one example. Use all requests for solve
  and wrong rates. Independently regrade.
  Measure retention of the solve gain between
  fixed prices and fully named learning. Also
  pair differences by source for requests with
  at least four generating steps.
* Expect the one-example learner to recover
  half the gain at 100k, and the full learner
  to recover 85%. Expect joint updates to beat
  first choice under sparse evidence. Require
  a positive lower 95% bound against separate
  updates and at least half a point gained on
  average to claim a solve benefit of coupling.
  To pursue a cheaper implementation require
  one retention target and gains over fixed
  prices at both budgets. These are frozen
  deployment comparisons. Include practice
  and teaching before any cost claim. No dev
  or test. Seed 894191, `d28ie`. 2026-12-29 Pacific.

## Most of the solve gain survives hiding the middle value

![Transferring credit from coupled demonstrations to new tasks](../reports/learning-value-20261221/synthesis-from-paired-demonstrations.png)

**Joint updates retained 65.56% of the gain
from seeing operation names with one example
and 91.11% with all examples at 100k.**
Learning the frequencies helped on sparse
demonstrations. The solve gain from knowing
which combinations worked together remains
uncertain.

| Teaching signal | Solved 10k | Solved 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Fixed prices | 60.20% | 69.80% | 51.83% | 18.36% |
| One, first feasible pair in random order | 63.61% | 70.24% | 51.69% | 21.19% |
| One, equal assignment weights | 65.56% | 70.53% | 52.95% | 21.72% |
| One, separate updates | 67.22% | 72.38% | 55.48% | 19.87% |
| One, joint updates | 67.80% | 72.67% | 55.76% | 19.87% |
| All, first feasible pair in random order | 70.04% | 74.23% | 58.57% | 18.51% |
| All, separate updates | 69.41% | 73.75% | 57.87% | 19.14% |
| All, joint updates | 69.80% | 73.79% | 58.15% | 19.24% |
| Names | 70.24% | 74.18% | 58.57% | 18.85% |

* With one example, joint updates beat first
  choice by 4.19 points [2.83, 5.59] at 10k
  and 2.44 [1.24, 3.64] at 100k. The corresponding
  changes against separate updates were 0.58
  [0.00, 1.20] and 0.29 [−0.29, 0.89]. The
  mean falls short of 0.50 points. With all
  examples, the first choice was competitive
  even with seeing names. No evidence that
  it improves over names.
* All policies used the same primitive menu
  and search budgets on excluded training
  sources. Verified the frozen weights after
  pairing them with the public vocabulary,
  reproduced the original fixed and named
  submissions and checked all grades. This
  is a transfer test. It leaves open how much
  search the costs of observing and teaching
  could have bought.
* Registration `52eaeda0`. See `d28ie-frozen.json`,
  `d28ie-results.json` and `launch/d28iegrid.py`.
  2026-12-29 Pacific.

## Before hiding every internal value

For two choices the learner can try every
assignment. For a whole computation the
number of assignments grows as the product
of the menu sizes. Share work by packing
together all assignments that produce the
same observations at the same site. Record
what could have produced each value. Keep
only paths to the required final result.

* Use the same verified practice and source
  exclusions. Preserve the tree of operation
  signatures and reads of original inputs.
  Strip all operation names, literal values
  and internal results. Show either one seeded
  external example or all of them. As in the
  pair study, use the original shown question
  to condition prices. Match with bounded
  calls, without an oracle for any intermediate.
  Keep intermediates of the required kind,
  including constant and repeated values.
* Merge equal output vectors within each
  site. For the root, only complete matches
  survive. Give each question up to 100k
  distinct applications to operand vectors,
  trying all operations of the required
  signature. Abort inference at this limit.
  Report coverage separately. Use no votes
  for incomplete questions. Count a failed
  application. Check exact enumerations of
  small trees and replay the original choices
  on completed questions. The compatibility
  model uses the bounded per-call semantics,
  not an assertion about final program fuel.
* Sum the probability of compatible assignments
  and propagate credit to choices by
  [differentiating through those sums and
  products](https://aclanthology.org/W16-5901/).
  Check against explicit probabilities,
  independent enumeration and finite
  differences. Compare equal assignments,
  independent selection from the feasible
  actions at each site and three frequency
  updates. Keep known names as a control
  with the same missing data, plus the
  original full named learner and frequencies.
* Predict at least 80% completed questions
  and 70% retention of the action log loss
  improvement with all examples. Seek 50%
  with one. Test on the entire excluded
  distribution and the longer programs
  separately. Expect at least 1% lower loss
  on actions in multi-operation programs
  from joint updates versus separate updates
  with one example. Check whether sharing
  avoids at least half the nominal search
  space of completed multi-operation trees
  using the product of menu sizes only as
  a scale reference. A live solver must also
  beat guessing, and must pay all practice
  and teaching costs to claim efficiency.
  Seed 894191, prefix `d28if`. No dev or
  locked test. 2026-12-29 Pacific.

## Most of the prediction gain survives hiding every intermediate value

![Action prediction learned from whole programs without internal observations](../reports/learning-value-20261221/learning-from-a-wiring-diagram.png)

**The learner kept 93.22% [91.04%, 95.24%]
of the improvement from operation names
using all external examples.** With a single
example it kept 74.40% [71.06%, 77.86%].
These are predictions of operations on new
requests. The teacher supplied a typed tree
of choices, including which inputs it reads.
The student never saw operation names,
literal choices or internal values.

| Share of improvement over named frequencies | One | All | One, 4+ | All, 4+ |
|---|---:|---:|---:|---:|
| Uniform over valid programs | 51.74% | 90.42% | 34.59% | 87.01% |
| Update independently at each site | 67.49% | 92.76% | 49.68% | 90.76% |
| Update jointly | 74.40% | 93.22% | 62.11% | 90.90% |
| Names for completed questions only | 96.92% | 95.17% | 97.14% | 94.32% |

* For one example on multi-operation trees,
  joint updates cut action loss by 2.01%
  [1.64%, 2.39%] versus separate updates.
  The change with all examples was a reduction
  of 0.10% [−0.08%, 0.30%]. With one example
  87.96% of completed multi-operation trees
  allowed different assignments. With all
  examples 36.67% did.
* A value keeps a list of operations and
  operand values that could have produced it.
  Sum the weights of those alternatives. A
  parent's vote splits proportionally across
  them. Each alternative passes its share
  to its operands. This computes the expected
  operation counts without listing complete
  programs.
* Inference finished on 96.72% of questions
  with one example and 92.88% with all.
  Coverage of operation sites was 92.35%
  and 84.61% respectively. Incomplete
  questions supplied no votes. Every verified
  question in an excluded group was scored.
  Compared with the nominal product of menu
  sizes, applications fell below half on
  75.11% and 60.87% of completed multi-operation
  trees. Total applications were 0.0023% and
  0.0900% of that product summed across those
  trees. This comparison includes early
  failures and type checks. An efficient
  enumerator can also skip work, and no CPU
  advantage follows from these ratios.
* All completed forests admitted the original
  assignments. Reproduced the previous
  singleton and pair sets, checked sums and
  marginal votes by explicit enumeration of
  small forests, checked directional derivatives
  across the whole set, and reproduced the
  earlier named prediction loss.
* Registration `cfeec4ea`. See `d28if-anonymous.json`,
  `d28if-forests.json`, `d28if-fit.json`,
  `d28if-checked.json`, `d28if-results.json`,
  `launch/d28ifgrid.py`, `launch/d28ifteach.py`,
  `launch/d28ifmatch.py`, `launch/d28iftree.cpp`,
  `launch/d28ifcredit.py`, `launch/d28iflearn.py`,
  `launch/d28ifverify.py` and `launch/d28ifscore.py`.
  2026-12-29 Pacific.

## Before intersecting possible programs one example at a time

Why pay for all rows while building a
calculation the first answer will reject?
Use an earlier answer as a constraint on
what to try next. This is related to
[refining the shown examples](traced-refining-examples.md).
The difference here is that a value retains
all ways it was produced, even when the
computations agree completely on the first
rows.

* Begin with one external example. Prune
  every derivation that cannot contribute
  to the final answer. For each surviving
  value, separately compute its possible
  values on the remaining examples. Allow
  only the productions and child states that
  led to the original value. Never collapse
  distinct earlier outcomes. Compare adding
  all remaining rows at once to adding
  one at a time with pruning after each.
* Use the exact same wired questions, order,
  VM and total 100k application budget. Charge
  all passes including the initial graph. Run
  direct all-example inference again in the
  same instrumented implementation. Compare
  coverage, total applications and individual
  VM executions including incomplete questions.
  Check every completed overlap for identical
  accepted assignments by canonical graph,
  and compare with the previous outcome.
  Count any displaced completions separately.
* Measure CPU and monotonic elapsed for
  extracting the surviving graph, using fresh
  processes and warm builds. Repeat a close
  or promising timing in rotated orders.
  Exclude common earlier practice and later
  fitting. Seek 25% fewer executions, 15%
  savings on both clocks and at least 95%
  coverage. Check whether the improvement
  reaches longer computations. Carry the
  best qualifying method into a fresh
  fit and solver, with all relevant costs
  charged in a separate test. No dev or
  test. Seed 894191, prefix `d28ig`.
  2026-12-29 Pacific.

## Each example makes the next cheaper to check

![Completion and cost of recovering compatible programs using staged inference](../reports/learning-value-20261221/refining-coupled-choices.png)

**Adding one example at a time cut CPU by 33.63%
and elapsed by 33.67%.** Completion rose
from 92.88% to 96.65% under the
same cumulative application limit. On the
completed overlaps, 100% of the sets of
compatible programs agreed.

| Method | Complete | Longer | Sites covered | Applications saved | Executions saved | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| All examples at once | 92.88% | 81.25% | 84.61% | 0.00% | 0.00% | 0.00% | 0.00% |
| One, then the rest | 96.37% | 90.44% | 91.57% | 35.73% | 50.40% | 30.92% | 30.98% |
| One at a time | 96.65% | 91.18% | 92.21% | 37.34% | 53.74% | 33.63% | 33.67% |

* Longer means at least three hidden
  choices. Applications count a call on
  a vector of arguments. Executions count
  the individual examples that call runs
  on, including failures. Count all passes
  and unfinished questions.
* Each surviving value groups programs
  that agree on the examples so far. New
  observations can split a group. Keeping
  each old group separate preserves all
  constraints. A dead group can never
  contribute to a full match, so it needs
  no further work.
* Of all questions, the single-step schedule
  completed an additional 3.77% and gave
  up 0.00% compared with direct inference.
  The two-stage method added 3.49% and
  gave up 0.00%. Checked every overlap
  by canonicalizing the full graph of
  operations and children, including overlaps
  outside direct coverage. Checked each
  original path. Direct inference reproduced
  the previous graph and counters exactly.
* Timings are medians over rotations in
  isolated processes for inference alone.
  Savings on CPU ranged from 33.60%
  to 33.90% for one example at a time.
  No claim here about learning or solving
  cost. Registration `315bff8f`.
  See `d28ig-results.json`, `launch/d28igstage.cpp`,
  `launch/d28igcell.py`, `launch/d28iggrid.py`
  and `launch/d28igscore.py`. 2026-12-29 Pacific.

## Before learning to solve from entire anonymous programs

Does the staged method actually teach a
search order? Compare full inference to
stopping early on expensive demonstrations.
A cheaper observation might suffice if
most useful choices recur in easy examples.

* Use the same audited 100k fixed practice
  outside each source group, the typed tree
  with all operation names and intermediate
  values erased, and all external examples.
  Permute them independently for each
  exclusion with seed 894191 and the group
  index. Run the best qualifying staged
  method at the original cap and 1% of it.
  Give incomplete questions no votes. Check
  the new assignments against the earlier
  results wherever both completed.
* Use three joint frequency updates, then
  fit the same conditional prices. Keep
  the primitive menu fixed. Do a fresh
  deployment at 10k and 100k with the two
  learners, the earlier named model and
  fixed prices. No hints on the new requests.
  Audit submissions. Estimate the change
  paired by source and report errors and 4+
  separately. At 100k predict at least 80%
  retention of the named gain for the full
  method and 60% for the cheap version.
* Include practice, emitting the observations,
  matching, fitting, search and grading.
  Report the new costs against known names
  and the earlier teacher that supplied
  internal observations. Use separate
  processes with warm builds. Timings are
  directional. Ask whether 10k can beat
  fixed 100k after amortizing the one-time
  training over equally sized deployments.
  A crossover needs a solve gain and lower
  per-deployment costs on both clocks.
  No claim at equal compute without repeating
  a promising contrast and testing more
  search at the boundary. No dev or locked
  test. Prefix `d28ih`. 2026-12-29 Pacific.

## Almost the whole solve gain survives hiding the computation

![Search after seeing only the wires and the examples](../reports/learning-value-20261221/anonymous-tree-to-search.png)

**The solver kept 97.78% of the 100k gain
from seeing names.** Recovering the choices
cost more than learning directly. Cutting
the matching budget to 1% kept just 24.44%
of the gain. The demonstration still tells
the learner the types, the order of calls,
and which inputs each call uses.

| Evidence in practice | Solved 10k | Solved 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Fixed prices | 60.20% | 69.80% | 51.83% | 18.36% |
| Anonymous, 1% cap | 64.73% | 70.87% | 51.69% | 20.12% |
| Anonymous, full cap | 69.51% | 74.09% | 58.43% | 19.09% |
| Named | 70.24% | 74.18% | 58.57% | 18.85% |

* Full inference gained 4.29 percentage
  points [2.87, 5.70] over fixed at 100k
  and 6.60 [4.10, 9.17] on 4+. Changes against
  names were −0.10 [−0.76, 0.55] at 100k
  and −0.73 [−1.35, −0.14] at 10k. The change
  from fixed 100k to the anonymous learner
  at 10k was −0.29 points [−1.62, 1.01].
  Amortizing training cannot close that gap.
* Counting practice, writing sketches,
  matching, fitting and solving with ordinary
  grading, the full method took 44.95% more
  CPU and 42.15% more elapsed at 100k than
  learning with names. The cheap version
  took 12.35% more on both. Against the
  [earlier teacher with intermediate values](traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order)
  the full version took 29.53% more CPU
  and 9.97% less elapsed. The new matcher
  runs in parallel. These are single timings
  with some shared or earlier stages.
  Keep the named solver for deployment.
* The full cap covered 96.96% of demonstrations
  and 92.68% of sites. The small cap covered
  56.91% and 40.41%. Rebuilt the graphs
  and the fits, checked the original paths
  and operation sets wherever the earlier
  example order completed, reproduced both
  controls and regraded all answers. The
  student used no names or grading examples.
  The practice solver used verification to
  decide which programs to demonstrate.
* Registration `c6e2d45b`. See `d28ih-fit.json`,
  `d28ih-bills.json`, `d28ih-results.json`,
  `launch/d28ihteach.py`, `launch/d28ihlearn.py`,
  `launch/d28ihgrid.py` and `launch/d28ihscore.py`.
  2026-12-29 Pacific.
