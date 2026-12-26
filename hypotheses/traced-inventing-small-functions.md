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

## What makes a function worth learning?

Registered 2026-12-26 Pacific. A function can chain
operations, choose an argument once for all future calls,
or use the same argument in different places. For example
`x + x` is one operation but the caller has to produce
only one value. This might help explain why [unary chains
proved disappointing](search-learning-across-machines.md#invented-functions-cost-more-opportunities-on-typed-lists).
The [earlier sharing test](traced-sharing-within-programs.md)
discounted individual calculations after functions had
already absorbed many repeated terms. In inspecting
an early fold of the replay audit I saw examples of
doubling an intermediate, halving a sum and filtering
before summing. This follow-up is exploratory.

* Take the full [delayed libraries](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  from each fold and order. Divide definitions into three
  disjoint groups. Assign a pattern with any repeated
  argument to **reuse**. Of the rest, assign any pattern
  containing a nullary operation to **fixed**. This
  includes constructing constants, such as binding the
  divisor in `x / 2`. The rest are **composition**,
  including any ordinary chain. Here these names describe
  the inside of one learned definition, independent of
  how it is later used.
* Evaluate all combinations of these groups on the
  excluded sources at 100k. Do not replace removed
  functions. Recreate the prices from the same sufficient
  statistics on exactly the available menu. Check that
  all functions and no functions reproduce the original
  two estimates and searches on identical experience.
  Check each returned program independently. Report
  deployment CPU and elapsed across rotated launches.
  This is an explanation of the existing result at
  equal limits. It does not estimate the savings from
  training a restricted learner.
* Compute each group's [Shapley contribution](https://arxiv.org/abs/1705.07874),
  its incremental solve gain averaged over all possible
  orders for turning on the groups. Check the sum,
  the gain in isolation, the loss when removed last,
  and the share of definitions and successful calls.
  Combine presentation orders within each request.
  Bootstrap 95% intervals by generating source.
* Expect **reuse plus fixed** to contribute more
  than half the gain. Require a positive lower bound
  on the excess over half before concluding this
  contribution dominates. Report each contribution
  separately. Groups can differ in size, demand and
  applicability, so this cannot establish intrinsic
  merit or explain a cross-machine difference by
  itself. No tuning or dev. Prefix `bind` in the same
  evidence directory.
