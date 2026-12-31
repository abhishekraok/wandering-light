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

## The short search accepts too many mistakes

![The short search saves calls and loses answers](../reports/learning-value-20261221/small-search-before-full-search.png)

**Keep one full search.** The small language
with the frozen stopping model saved 11.97%
of executions, losing 1.72 points [−3.37,
−0.17] on average across teachers. Neither
a gain nor a loss involved an empty submission.
At 4+ it lost 2.21 [−4.51, −0.32]. The policy
solved 75.26% with ordinary practice, against
77.32% for one full search.

| Selection between searches | Mean solve | Wrong | Gained | Lost | Executions |
|---|---:|---:|---:|---:|---:|
| Single 175k | 76.12% | 19.19% | — | — | — |
| Top 32 then full by risk | 74.40% | 20.79% | 0.63% | 2.35% | −11.97% |
| Accept every small hit | 71.53% | 23.65% | 0.80% | 5.38% | −19.44% |
| Try small only on a miss | 76.17% | 19.01% | 0.06% | 0.00% | −1.29% |
| Choose by risk after both | 75.49% | 19.70% | 0.46% | 1.09% | +10.70% |
| Full vocabulary twice by risk | 75.37% | 19.82% | 0.23% | 0.97% | −13.86% |

* Gained and lost are shares of all training
  tune requests relative to a single search.
  The primary tried the second search on 36.43%
  of requests. A perfect selector with access
  to grades could solve 76.92%. The prior-only
  short search gives a higher combined ceiling
  of 77.61%, yet solves only 74.28% with the
  same risk rule. No method passed the screen.
* Saved proposals before grading. Checked the
  vocabulary choices, work and stopping rules,
  recovered reference grades and replayed
  selection on the same requests. Paired by
  generating source. Execution counts omit
  preparation and grading. No timing, dev or
  locked test. Registration `39cb24c2`,
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`,
see `d28wb-frozen.json`, `d28wb-choices.pkl`,
`d28wb-results.json`, `launch/d28wbgrid.py`
and `launch/d28wbscore.py`.

## Before looking for proposals that survive more work

Use the frozen 10k and 165k proposals above.
A forward answer in the full language should
be hard to dislodge. A backward answer could
change with the contents of the chart. Narrowing
even the forward search could hide a cheaper
answer depending on an omitted operation.

* Split the first proposal by direct forward,
  joined, indexed or affine, and whether it
  was accepted by the outer risk rule. Use
  top 32 and the full vocabulary with the
  same budget. Check how often the exact
  program survives and how much work the
  accepted proposals save. Separate changes
  from 165k to 175k. Predict at least 99%
  agreement on direct forward in the full
  language and a lower share with the smaller
  menu. Treat this as an empirical bound.
* Keep the outer risk rule, allowing an early
  return only for a forward answer or for an
  answer already relying solely on an early
  backward exit. Try the union too. If the
  early answer is declined, prefer any 165k
  proposal, then the original. Check that the
  control without restriction reproduces the
  earlier grades and charges. The earlier
  screen for further work still applies.
  This is a follow-up after seeing performance
  of the full policy. No new solve, timing,
  dev or locked test. Prefix `d28wc`,
  2026-12-30 Pacific.

## Stable early answers leave little work to save

![How often a short answer survives](../reports/learning-value-20261221/when-an-early-answer-survives.png)

**Keep the full language.** Direct forward
answers were identical in 100% of cases when
changing from 10k to 165k in the full language.
Starting with the top 32 reduced that to 90.94%.
Early acceptance by risk on these direct answers
then gained 0.29 points [−0.47, +1.23] over
the ordinary single 175k comparison averaged
across teachers but spent 9.11% more executions.
None of the restrictions passed the screen.

| Route at 10k | Share with full | Same program at 165k | Same after starting narrow | Work gap |
|---|---:|---:|---:|---:|
| Forward | 70.45% | 100.00% | 90.94% | −0.08% |
| Early backward | 11.00% | 49.48% | 37.58% | 5.06% |
| Final backward | 5.67% | 44.44% | 8.89% | 6.83% |
| Inferred subquestion | 1.89% | 42.42% | 0.00% | 7.70% |
| Fitted formula | 0.92% | 75.00% | 27.14% | 8.28% |

* Route groups depend on the first search.
  All columns except the narrow comparison
  start with the full vocabulary. Work gap is
  the increase from 10k to 165k within each
  group, divided by all 175k executions. It
  ignores restarts. Shifting from 165k to 175k
  kept the program unchanged on 99.77% of
  requests, counting a repeated miss as unchanged,
  and lost 0.06 points. The full 165k run
  alone saved 4.22% of executions versus 175k.
* The formulas found by the short full search
  all passed, as did the longer proposals there.
  In the smaller language, just 50.00% of
  formulas passed and the accepted formulas
  contributed −0.40 points versus waiting.
  Check the apparent savings from offering
  a formula early on other sources. The small
  share and repeated requests make this a lead
  only. No new search, timing, dev or locked
  test. Verified the original selection and
  regraded the proposals. Registration
  `a4ec07a6`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28wc-results.json` and `launch/d28wcgrid.py`.
