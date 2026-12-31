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

## A shared charge rarely gets shared

![Paying once or at every use of an unfamiliar operation](../reports/learning-value-20261221/paying-once-for-unfamiliar-operations.png)

**Keep the original prices.** The premise of the test
was that enough useful programs require several unlikely
calls. At 150k under ordinary prices, 86.64% of the
menu was outside the preferred set on average. Yet
only **0.93%** of correct direct forward answers used
multiple outside actions. Among incorrect forward
answers the rate was **0.00%**. This measures programs
found under the existing policy. Other programs may
be missing from that distribution.

| Extra questions | 50k solved | 150k solved | 4+ at 150k | Wrong at 150k |
|---|---:|---:|---:|---:|
| Original | 76.29% | 77.32% | 69.03% | 17.87% |
| Pay once | 74.91% | 75.26% | 67.26% | 19.59% |
| Pay each time | 74.91% | 75.26% | 67.26% | 19.59% |
| Half each time | 76.63% | 76.63% | 68.14% | 18.56% |
| Same set for all questions | 76.29% | 77.32% | 69.03% | 17.53% |
| Shuffled membership | 76.63% | 77.32% | 69.03% | 17.87% |

* The shared charge also lost in direct search
  at 150k, 73.54% versus 75.26%. Paying every
  time reached 73.20% and paying half reached
  74.57%. Even a single outside call incurs
  the full charge. The experiment does not isolate the
  roles of tie breaking and retaining one
  representative across languages.
* At 150k with extra questions the shared
  charge cost 0.36% less CPU and 0.30% less
  elapsed than ordinary deployment. Using the
  same set for all requests took 35.76% more CPU
  and 192.41% more elapsed. The sum of recorded
  search CPU stayed close to ordinary. Time
  outside search is included and the reason
  for this outlier is unresolved.
* Verified against a slower scan at 10k, ordinary
  search with no fee at 100k and independent
  grading on repeated searches. Checked costs of
  returned forward paths and attempt limits.
  Training tune only. Stop before excluded sources
  and dev. Registration `7d1f756d`. Evidence under
  `checkpoints/learning-value-20261221/` in
  `d28mh-cells.json`, `d28mh-results.json`,
  `d28mh.log`, `launch/d28mhcreate.py`,
  `launch/d28mhentry.py`, `launch/d28mhcell.sh`
  and `launch/d28mhgrid.py`. 2026-12-30 Pacific.

## Before trying a small language first

A [small selection of learned functions](traced-conditional-library.md#a-quarter-of-the-library-covers-most-successful-paths)
usually covered the calls in a good answer.
Can we give a small language of **all**
operations a head start without giving up
the programs it misses? Unlike the earlier
shared charge, the small language gets an
independent chart. Unlike [switching policies
after a miss](traced-another-policy.md),
the learned prices remain identical.

* Give 10k attempts to the most likely 32
  operations including primitives and learned
  functions together. Input reads are always
  allowed. Freeze the membership for follow-up
  queries. Use the full 96-function fit to
  quote prices throughout. Also try 16 and
  64, a fixed 32 by marginal prior, and the
  full language with the same split. Use
  unrounded scores to break price ties and
  preserve ordinary menu order within a set.
* Primary uses the existing stopping model
  to accept the small proposal. On a rejection
  or miss, allow an independent 165k in the
  full language. Prefer its returned answer,
  retaining a rejected fit if this also misses.
  Compare accepting the small answer whenever
  present, taking the longer search first
  and retrying misses only, and doing both
  then choosing the lower predicted error.
  Existing checks on early joins remain in
  each search. Compare with full 175k.
* On training tune use the ordinary and updated
  practice policies, submitted programs only.
  Replay choices, work, stopping decisions and
  grades from the frozen submissions. Report
  4+ and wrong changes, where gains and losses
  arise and what an oracle choosing between
  proposals could gain. Pair by source.
  Do not score incomplete searches as misses.
* Expect half a solve point over full with
  the primary. Require that on the ordinary
  teacher and in the average across all
  teachers, no mean loss at 4+, at most 0.25
  points more wrong and at most 5% more
  executions. Also advance a tie or better
  on both with the same safeguards and 10%
  fewer executions. Require improvement over
  the full-language split to attribute the
  gain to narrowing. Screen alternatives the
  same way. Confirm at matched total CPU
  and elapsed on excluded training sources
  before dev. No dev or locked test.
  Prefix `d28wb`, 2026-12-30 Pacific.
