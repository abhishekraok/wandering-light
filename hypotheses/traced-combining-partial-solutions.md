# Do two incomplete answers teach a conditional program?

## Before collecting partial programs, 2026-12-21 Pacific

The [partial credit pilot](traced-learning-from-partial-solutions.md)
found a useful early signal, though repricing with a restart
failed to beat simply searching longer. Try a different use of
the work. At failure, find predicates that divide the examples
into questions the solver has **already answered**. Each answer
only needs to solve its own side. This takes the divide and
conquer idea from [Alur, Radhakrishna and Udupa](https://arjunradhakrishna.github.io/publications/tacas2017.pdf)
and applies it to the executions a learned solver retains for
other purposes.

* At a genuine attempt limit or exhaustion, look at expressions
  already computed on all the shown examples. Index by mask of
  examples matched. Treat a column of zeros and ones giving
  both outputs as a possible predicate. Find the cheapest
  expression matching at least the true examples, and similarly
  the false examples. Keep cheapest representatives of masks.
  Combine them with the machine's conditional operation.
  A predicate and its complement only need one representative.
  Consider up to 32 partitions by price. The actual stack program
  must pass forward replay. Charge extraction, ranking and
  verification. Reserve a final attempt for making a proposal
  even though no new word execution constructs the answer.
  Include an unchanged control at the full budget. This does
  not alter earlier answers, including earlier incorrect fits.
* Evaluate capacity first. Compare at 10k and 50k on traced
  tune, holding the corrected policy, learned vocabulary,
  delayed forward computation and 10% joins fixed. Measure
  the gain from the cheapest completion and the upper bound
  if an oracle chose among the retained partitions. Measure
  how many completed programs still fail to generalize.
  Only use held-out answer labels for scoring after the
  search has returned. Keep tune and development outside
  all training, including any task feature fit.
* Expect many accidental agreements on the small examples.
  Fit a regularized logistic preference only if the oracle
  adds a point at either budget or 1.5 points on 4+. Train
  on mining groups, predicting independent correctness from
  the costs, expression shapes, support and redundancy of
  the branches. Compare cheapest, most balanced, learned,
  and a shuffled-label fit. No task IDs, reference metadata
  or reference solutions. Verify whether the learned order
  helps and compare to the original policy with 25%, 50%,
  then 100% more work if necessary to cover CPU and elapsed.
  Use warm binaries and repeat close comparisons in alternating
  orders. Count training separately as well as in the system.
* Advance at one point overall over the first covering
  control with no 4+ regression, or a gain of at least
  two points at 4+ without an overall loss at one cap
  and at most half a point lost at the other. Require
  independent confirmation on excluded training groups
  with a positive paired interval before making any claims
  and a separate registration before any dev run. A
  gain over first fit alone measures composition. To
  attribute it to learned selection, require superiority to
  simple choice among the exact same proposals as well.

Evidence under `checkpoints/learning-value-20261221/` in
the main checkout. The locked test stays untouched.

## The missing program is absent even with perfect selection

| Traced tune | Original | Cheapest conditional as fallback | Oracle over partitions | Oracle at 4+ |
|---|---:|---:|---:|---:|
| 10k | 71.48% | 71.48% | 71.48% | 59.29% |
| 50k | 73.88% | 73.88% | 73.88% | 64.60% |

The chart supplies a conditional matching all shown answers
for 3.09% of problems at 10k and 2.75% at 50k. **0.00% of
these completions generalize**, even with an oracle choosing
among the retained partitions. The corresponding 4+ rates
equal the original ones. No ranking experiment or further
timing controls. The evidence applies to these partitions
and their cheapest representatives. Restricting predicates
to already computed binary columns and requiring both
branches to run everywhere can exclude useful programs.

For each cell, search used one fewer attempt to leave
room for the conditional. Its program ran through the
ordinary VM on all visible inputs before submission. The
oracle was calculated after grading, in a separate process.
Job CPU and elapsed changed by +10.96% and +5.19% at 10k,
−2.46% and −6.81% at 50k. Single timings only. The audit
reproduced every grade and extraction reported no truncation.
Evidence in `launch/{branch-src/,branches.py,branch.py,branchcheck.py,branch-tune.sh}`,
`br{10,50}-proof.json` and `audit-br{10,50}.json`.

## Before teaching a rule only where a default fails

An unused alternative in a
[conditional program](https://arxiv.org/abs/1505.05868)
need not even be defined on a request. Likewise
the [predicate](https://www.cis.upenn.edu/~alur/Tacas17.pdf)
does not need a label when either answer works.
Can the solver create easier training examples
for itself by removing these obligations?
The previous chart experiment tried to combine
existing solutions. Here feed the parts to the
trained solver as new questions. Begin where
[each element supplies an example](traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources).

* Use the same verified one-pass policy, 100k
  practice, all excluded training sources and
  tune separately. No dev or test. Require
  nonempty evidence of both choices on the
  shown pairs. For list output start with an
  aligned, same-length list as a default. Also
  try a constant zero, one or the current index
  as the default with a learned length. For
  scalar results use identity on any input or
  zero or one. No hand labels for a predicate.
  Restrict the answers to integers, retaining
  all input arguments.
* Teach the exception program on just the places
  where this default disagrees. First learn
  a gate for this exact set of changes. As an
  alternative, remove constraints for locations
  where the exception works equally well. The
  code for the unchosen expression may fail.
  Also try merely recognizing a true value
  (nonzero) or a false value (zero) as fixed
  predicates after projecting an ordinary
  integer expression to a bit when possible.
  Keep the same policy, 10% joins and up to
  10k and 100k attempts per question. Check
  ordinary indexed search, the same questions
  with fixed function prices and with the
  full solver. Think of the larger budgets
  as an opportunity test. No speed claim.
* Generate without knowledge of any correctness
  label. Search all distinct examples when
  possible. With more than 16, spread across
  them and check every shown example on replay.
  For each proposal actually emit a conditional
  stack program, executing only the chosen
  branch, inside a map if needed. Keep visible
  fits frozen before grading. Order proposals
  by total subprogram cost, preferring input
  defaults and the strict gate on ties. Compare
  using the first fit on unanswered questions
  and perfect choice including earlier errors.
  Show how much remains beyond the union of
  ordinary and independently indexed search,
  and what comes from relaxing the condition.
* Expect more help on structured than scalar
  answers. Pursue live timing for an extra
  0.25 points overall on blanks or one point
  on 4+ at either budget on excluded sources.
  If perfect choice adds at least one point
  overall including previous errors, look for a
  preference learnable on training sources.
  No tuning the defaults to task content.
  Evidence prefix `d28ew` under the existing
  checkpoint directory. 2026-12-29 Pacific.
