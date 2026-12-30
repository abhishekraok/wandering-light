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
