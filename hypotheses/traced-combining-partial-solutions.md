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
