# Can search learn how much language a problem needs?

## Before charging once to use a more expressive language

**A surprising operation may be a poor
default but an excellent clue that the
program needs more such operations.** In
ordinary search the penalty for an unlikely
action accumulates each time. With a hard
cut the program may disappear entirely.
Try learning a preferred language for each
request and paying once to step outside it.
An expression that needs that step can
still grow at its ordinary rate.

[Padhi et al.](https://arxiv.org/abs/1905.07457)
motivate searching nested grammars as a way
to address overfitting. Here the grammars
come from the solver's verified practice.
Compare [fixed pruning](traced-conditional-library.md)
and [mixtures](traced-joint-actions.md).
This is a test of a particular approximation,
with no completeness claim.

* Start from [verified exits during practice](traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves).
  Freeze the PCG policy and its learned calls
  from full 100k practice. On training tune
  prefer the calls whose rounded conditional
  price is at most the rounded price of
  a uniform choice from the menu. Keep input
  reads in the smaller language. A forward
  expression pays its ordinary sum and four
  units if **any** call is outside. For a
  compound action classify the action as a
  whole. Apply this rule to each forward
  search, including generated questions.
* Keep a single representative of the same
  observed values across both languages.
  Thus a cheaper expression in one language
  can hide a useful representation in the
  other. Retain ordinary backward search using
  the prices of its available operands and
  original costs of final calls. A backward
  answer can pay the fee separately on each
  operand. Keep the 10% indexed reserve and
  final formula. Wait on early answers in
  deployment. Also compare direct search,
  to separate the effect of a new forward
  order from what the extra questions add.
* Compare charging on every outside action
  at four and two units, using unconditional
  prices to choose membership, and a
  permutation of membership with seed 7343.
  Keep conditional base prices throughout.
  Use the public procedure and require
  parity when no fee applies. Check the
  layer of each forward solution from the
  returned actions, rerun a slower reference
  ordering on small searches, verify budgets
  and regrade. Report how often a correct
  or wrong program uses multiple outside
  actions. Report CPU and elapsed including
  the cost of computing membership, excluding
  common practice for this diagnostic.
* Test at 50k and 150k on training tune.
  To advance require at least half a point
  more solved at 150k with the extra questions,
  no loss on 4+, no more than half a point
  extra wrong and no loss above half a point
  in overall solves at 50k. Require a lead
  over both additive controls at 150k to
  credit a shared charge. Require under 10%
  extra search CPU and elapsed or a gain at
  the first ordinary budget covering both
  costs. If this works, then use excluded
  sources and remeter the entire job.
  No dev or locked test. Prefix `d28mh`.
  2026-12-30 Pacific.
