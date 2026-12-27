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
