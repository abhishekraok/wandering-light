# How much of a program must a learner understand to reuse it?

## Before restricting the form of new functions

Registered 2026-12-26 Pacific. [Learning functions after
practice](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
buys 1.22 points at the same experience. Could the solver
just turn each answer into a function? Is it enough to
notice that two operations occur together? This is related
to [Re-pair for trees](https://arxiv.org/abs/1007.5406).
Here we count adjacent operations once per submitted
program. We do no recursive grammar rewriting. Unlike
the [earlier pair experiment](traced-fragment-search.md#do-pairs-of-operations-transfer-as-reusable-words)
the solver will learn when to use each shortcut, with
no externally tested training labels.

Use the same excluded training sources, visible-only
25k practice, equal initial costs, learned backward rules,
ridge updates and doubling schedule. Make the inventions
callable only at deployment. This fixes the experience.
Compare the following extraction rules.

* **Answers**. Replace references to the original inputs
  with arguments, respecting repeated references. Keep the
  rest of the entire answer.
* **Subtrees**. Do this for each intermediate result too.
* **Local**. Keep just a parent and one child operation.
  Replace all outgoing branches by arguments, tying
  together identical branches of the same type. Include
  a single operation on the same argument twice. Each
  node and each edge offers at most one candidate.
* **Full**. The existing search over [patterns with
  holes](../experiments/traced_fragments/library.py).
  **Prices**. No new actions at all.

Keep the same arity, size, bounded counting table,
estimated savings and price rule in every library.
Do not pad a short menu. Check the restricted rules
against filtering the original enumeration at each
example. Check trajectories, updates and baseline
models against the earlier comparison. Report the
share of candidate events, peak counter storage,
exported definitions shared with full and use in
solutions. Distinguish numeric state from total memory.

**Prediction.** Local captures at least 75% of the
gain over prices. Whole answers retain less than half.
The primary measurement is a 100k deployment after
independent fresh practice by each rule. Sum across
folds and use the median across the same presentation
orders. Include projection, discovery, training, search
and grading. When a restricted learner costs more,
also give prices and full 10%, 25%, 50%, 100% then
doubling extra search until both CPU and elapsed are
covered. Report effects at equal caps too. Rotate
launches. Use paired 95% intervals by generating source,
keeping all orders together. Compare gains and losses
on 4+ and wrong answers as well as overall solves.

Prefer a simpler rule if its gain over prices remains
positive at the lower bound and its lower bound against
full is above −0.50 points at covered costs. Require
at least 25% fewer candidate events with no more than
5% extra total time on either clock at equal attempts.
Distinguish a point estimate retaining 75% from a
positive lower bound on the difference from that target.
These are mechanistic checks on training sources.
No dev selection. No locked test. Evidence prefix
`twig` in `checkpoints/learning-value-20261221/`.
