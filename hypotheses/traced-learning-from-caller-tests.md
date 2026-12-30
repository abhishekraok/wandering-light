# Can the callers locate a change in their shared functions?

## Before asking whole programs to report success or failure

Software can lose a capability when a
shared function changes. Direct probing of
[anonymous operations](traced-identifying-a-changed-machine.md)
assumed access to the individual interfaces.
Here only old **callers** are available as
tests. A result need not change just because
a caller used the changed function. What
does it buy to predict which calls would
actually fail? This adapts [sequential
diagnosis](https://cdn.aaai.org/ojs/7844/7844-13-11372-1-2-20201228.pdf)
to programs found by earlier searches.

* Start with [verified training programs](traced-learning-shared-choices.md)
  from the fixed 100k searches. For each
  exclusion, form a library of tests from
  the other sources. Use only programs containing
  multiple operations, discarding reads from the
  operation count. Take one preselected shown
  input per program. Recheck the old result with
  the native probe and retain only tests whose
  old execution reproduces that result. Account
  for the coverage. The probe has a smaller
  fuel limit than the grader.
* Model a new interface as unchanged or having
  one pair of handles exchanged. Within each
  training fold take the 32 most frequently
  called nonconstant operations with a consistent
  observed result type. Tie by declaration order.
  Include every exchange between these with
  identical argument and result types. The
  old library and this restriction are known
  to the learner. It receives no information
  about which exchange actually happened.
  Weight possible versions equally. Version
  changes are simulated. The callers and inputs
  come from real solutions.
* On the old machine compute the final answer
  predicted by each change. A refusal is a
  failure. Use no intermediate values in test
  selection. Ask the caller only whether its
  final answer is unchanged. Pick the next
  test giving the most even split of surviving
  hypotheses. Compare a fixed order greedily
  separating the most unresolved pairs, a
  random informative order, and balancing on
  whether the caller mentions a changed handle.
  For that last option update using the same
  actual predicted answers as in the main
  learner. Skip tests that give no information
  on the surviving set in every condition.
  Use seed 815331, average over eight tie orders.
  Also compare receiving the full result rather
  than the bit.
* Check active decisions, answer predictions
  and consistency independently. Freeze
  decisions before scoring on excluded callers.
  Resolve a handle only if all surviving
  versions agree. Report identification and
  exact re-linking of complete new programs,
  separately for those using affected operations.
  Compare at twice the ceiling of the log base
  two of the number of versions in binary
  queries and at complete separation. Compare
  median and mean questions, and normalize to
  the information bound for distinguishable
  classes. Include the expense of predicting
  outcomes as a separate diagnostic. No claim
  about total time saved.
* Expect at least 90% exact identification with
  full separation, and recovery of at least
  80% of affected programs at the short budget.
  Require both and at least 20% fewer questions
  than random informative and 10% fewer than
  fixed to test a less restrictive change model.
  To credit forecasting over using call incidence
  require a further 5% saving over that control.
  This measures adaptation of earlier solutions.
  No new synthesis, tune, dev or test. Evidence
  in `checkpoints/learning-value-20261221/`,
  prefix `d28pz`. 2026-12-30 Pacific.

## A good fixed order recovers every changed binding

![Question costs and transfer to unseen callers](../reports/learning-value-20261221/diagnose-with-callers.png)

**Keep the fixed order as a control.** With a
common model predicting how whole programs respond
to an exchange, selecting tests adaptively saved
38.22% of questions over random informative tests,
5.86% over balancing by operations mentioned, and
6.54% over a greedy fixed order. It beat that last
control in every source exclusion but missed the
10% requirement. Stop here for this change model.

| Test choice | Mean cost | Median cost | Identified early | All linked early | Affected linked early |
|---|---:|---:|---:|---:|---:|
| Random informative | 174.36% | 159.64% | 75.22% | 94.53% | 76.35% |
| Greedy fixed order | 115.29% | 115.15% | 100% | 100% | 100% |
| Balance use of handles | 114.45% | 105.53% | 100% | 100% | 100% |
| Balance predicted failures | 107.73% | 98.70% | 100% | 100% | 100% |
| Balance full answers | 55.90% | 43.82% | 100% | 100% | 100% |

Cost measures questions through full separation as
a share of the entropy in bits. Only the **mean**
with binary responses has a lower bound of 100%.
Compute each statistic within an exclusion and tie
order, then average equally. All versions eventually
separated under every policy. Early means twice the
rounded-up binary information bound. The final
column averages the share of affected excluded
programs linked exactly under each change with
affected callers. A tie between versions leaves
every handle involved in any remaining exchange
uncertain. The rates measure agreement of bindings,
not execution on a new input. The model allows
only the specified single exchange or no change.

There is a reason to simulate callers. Among
predictions involving exchanged operations only
87.33% actually failed. Even the fixed order uses
the simulated replies to rank tests and skips
uninformative ones at query time. The initial
replay retained 99.48% of eligible tests. Computing
the predictions required changed executions on
11.41% of the caller by version table and averaged
0.28 CPU seconds and 0.30 elapsed seconds per
exclusion. This excludes planning and checking.
Seeing full answers cut questions by 48.11% against
adaptive binary replies. When nothing changed the
saving was only 0.81%. A successful old answer
reveals little more than the pass bit.

Registered at `2c94d88b`. After freezing decisions,
replayed the tests in batches with exchanged
definitions in the library and checked each choice
and branch by counting separable pairs. Evidence in
`checkpoints/learning-value-20261221/` includes
`d28pz-frozen.json`, `d28pz-0-plans.json` and its
peers, `d28pz-results.json`, `launch/d28pzgrid.py`,
`launch/d28pzdecision.py` and `launch/d28pzscore.py`.
Training only. 2026-12-30 Pacific.
