# Can a solver learn when to refer back to a value?

## Before teaching the search to reuse an operand

Suppose a program computes y from x and
then combines y with x. An expression tree
pays for finding x twice. A program with a
local variable pays for one definition and
a reference. The difference can grow with
the complexity of x. The [existing
library](../experiments/traced_fragments/library.py)
can capture one recurring expression with
tied arguments. Can the **wiring** transfer
even if both x and the function producing
y are new? [CrossBeam](https://arxiv.org/abs/2203.10452)
learns to combine earlier values. Here give
search a few local references, and learn
where to try them from its own answers.

* Use the same excluded training sources,
  combined learner and budgets as [the
  penalty comparison](traced-learning-a-basis.md#before-learning-a-penalty-from-repeatable-updates).
  From verified primitive and recoded trees
  record each binary operation ever given
  the same expression twice, or an expression
  and one of its direct arguments. Include
  reads as evidence. Keep the roles separate.
  Pool orientations on commutative calls.
  No grades or patterns from the scoring
  sources enter the decision.
* Try an extra forward call when its operation
  and wiring have been observed. The larger
  operand pays its normal price, the reused
  one costs 3. Use only computed values with
  ordinary price above 3 as references. Keep
  the normal schedule too, charging for
  duplicate calls. Check for matching types.
  Store the resulting program at the earlier
  price and expand references for grading.
  The first representative of an effect still
  wins. The final inverse query uses ordinary
  addition at the root. The score of every
  ordinary forward expression stays available
  unless earlier work or an equivalent value
  displaces it.
* Check the schedule against ordinary search
  with the extension disabled. Independently
  recover the costs of returned trees. Compare
  every possible local reference, only repeated
  operands, only direct arguments, and shuffling
  the learned masks across compatible operations
  (seed 0). Try also a flat reference cost of
  6 and an observation table excluding reads.
  Freeze before grading. Count how often a
  returned program really used a reference,
  attempts, executions, solves, 4+ and wrong
  answers. Separate new correct programs using
  the discount from side effects of changing
  the order.
* A useful local variable may be rare under
  the old search precisely because the old
  search penalizes it. Test live even with
  little evidence from the old programs.
  Expect the greatest benefit at 4+. Continue
  to whole-job timing for at least 0.50 points
  more solves with positive paired 95% lower
  bound by source and a gain at 4+, allowing
  at most 0.25 lost elsewhere. Also consider
  10% fewer executions with no solve loss.
  Require beating the shuffle and compare
  with unconditional reuse before crediting
  the learned rule. This studies discovery,
  not the speed of executing the final program.
  No tune, dev or test. Prefix `d28ry` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Reusing a value reaches familiar answers

![When search could refer to an earlier value](../reports/learning-value-20261221/reusing-an-intermediate-value.png)

**Keep ordinary search.** The learned rule
added no correct answers at any limit.
The solve rates use excluded requests. The change was
−0.10 points [−0.25, 0.00] at each limit,
with 95% intervals paired by source.

| Learned references | 10k | 50k | 200k |
|---|---:|---:|---:|
| Solves | 71.94% | 75.01% | 77.20% |
| Ordinary solves | 72.04% | 75.11% | 77.30% |
| 4+ solves | 53.37% | 59.41% | 64.89% |
| Ordinary 4+ | 53.51% | 59.41% | 64.89% |
| Wrong | 16.07% | 17.92% | 18.31% |
| Extra proposals as share of attempts | 2.91% | 4.01% | 4.86% |
| Executions vs ordinary | 100.37% | 99.35% | 100.62% |
| Submitted with a reference | 0.68% | 1.22% | 1.36% |
| Submitted with one after shuffling | 0.19% | 0.39% | 0.34% |

* Including reads during learning extended
  coverage from 2.18% to 22.35% of binary
  operations at 20k practice and from 2.19%
  to 27.50% at 100k, averaging folds.
  Although the learned rule appeared in more
  submissions, it also spent more proposals
  than the shuffle. There is no demonstrated
  efficiency gain.
* At 200k offering every local reference used
  12.64% of attempts and appeared in answers
  to 2.29% of requests. Only
  0.05% of requests gained a correct answer
  this way. Overall solves fell by 0.19 points.
  This leaves open more distant sharing, such
  as two different functions of the same value.
  Look first for a workload where that pattern
  accounts for substantial search.
* Reproduced ordinary proposals, attempts
  and executions. Recomputed tree prices for
  the direct and indexed subsearches, counting
  references inside the final program even if
  packaged by the indexed or affine solver.
  Regraded every frozen submission. No tune,
  dev or test. Registration `5e72b430`. See
  `d28ry-frozen.json`, `d28ry-results.json`,
  `launch/d28rycore.py`, `launch/d28rygrid.py`,
  `launch/d28ryscore.py` and
  `launch/plot-reusing-an-intermediate-value.py`.
  2026-12-30 Pacific.
