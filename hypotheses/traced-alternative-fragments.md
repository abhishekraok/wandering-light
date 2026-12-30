# What solutions did the chart discard by merging programs?

## Before collecting alternatives, 2026-12-21 Pacific

[Looking beyond the first solution](traced-behavioural-evidence.md)
mostly recovers other ways to reach the final goal. Meanwhile
the search merges intermediate computations if their results
on the shown examples are identical. See the discussion of
observational equivalence in [Probe](https://arxiv.org/abs/2010.08663).
This saves work in further expansion, yet two representatives
can disagree on future inputs.

Retain the first few alternative expressions for a column
**without expanding them**. A chosen expression can then be
substituted into the final answer. Each substitution gives
a candidate that may be absent even from a much longer
enumeration. We can learn about the choice of representative
separately from the decision to expand a search node.

* Use the corrected price model and lifts, 10% joins, delayed
  evaluation and cached calls at 50k on tune and held-out
  mining groups. Each mining policy was trained with the
  evaluation groups excluded. Keep up to eight distinct
  replacements per retained fragment in first-seen order
  within a bounded store. Require equal values on every
  shown example. Report a smaller prefix too. Substitute
  at one non-root node of the solution, including input
  copies, with a limit of 64 alternatives. Retained
  syntax may also be shared across positions. Check
  original search path, work and grade parity. Independently
  grade each candidate including the whole program fuel
  check. Missing or ungraded data are incomplete.
* First test an oracle that always chooses a correct
  candidate if present. Predict at least three percentage
  points potential gain on the pooled mining groups,
  at least two at 4+ and positive on tune. The oracle
  observes grades and is only an upper bound. A limited
  store could make it too pessimistic about the effect of
  merging. Therefore also try replacing a single call with
  any same-arity operation or compatible copy at the same
  position, including the root, subject to the same
  VM constraints. Try the latter separately if merging
  falls short. Use at most 4096 such proposals per fit
  and still keep at most 64 distinct candidates.
* If either screen passes, fit a conservative preference
  using only mining examples. Compare candidate cost,
  edit and operator, input dependency, local context and
  the original solution. Include a task-independent
  choice, first fit and the best earlier comparison as
  controls. Actual deployment must include generation,
  choosing and validation in CPU, elapsed and attempt
  limits. Require a point gain at a covered budget
  with positive change at 4+ and a lead over the simple
  control on tune. Include a cheaper control with up to
  twice the attempts in increments of 25%, 50% and
  100% where necessary. Require independent grouped
  confirmation in fresh folds before a dev comparison.
  No locked test or world eval.

Evidence and exploratory code under
`checkpoints/learning-value-20261221/` in the main checkout.

## Equal columns hide some better programs

Replaying saved alternatives gives little room for a
selector, even one that knew when the original was wrong.
At 50k the program, work and independent grade agree
with ordinary search on 100% of the original paths.
Replacement was possible on 53.29% of held-out mining
problems. On 37.17% a column in the chart ran out of
space for alternatives, the store filled on 0.05% and the
answer limit affected 0.58%. Every retained replacement
fits the visible examples on replay.

| Choice with perfect information | Tune gain | Excluded groups | 4+ on excluded groups | Risk on excluded groups |
|---|---:|---:|---:|---:|
| First replacement per column | +0.34 pp | +1.02 pp | +1.69 pp | 9.45% |
| Up to eight | +0.34 pp | +1.51 pp | +2.67 pp | 19.09% |
| Change any one operation | +1.72 pp | +1.90 pp | +1.69 pp | 6.97% |

Gains are percentage points. Risk is the share where some
replacement would lose a correct answer. The first two rows
use the same value at the replaced node. Changing a single
operation, including the root, may change any value except
the final answer. It failed to match 0.90% of returned
originals on the visible inputs when screening **whole
programs** under a fuel cap intended for individual calls.
All surviving proposals passed separate grading, but the
screen may omit candidates. Repeat that row with a larger
private screening allowance before ruling it out. The first
two rows fall short of the three-point bar.

See `launch/{shadow.py,shadow-src/,shade.py,shadow-sh.sh,editops.py,edits-src/}`,
`sh-oracle.json`, `audit-sh{t,0,1,2}.json`,
`se-oracle.{log,json}` and `se{t,0,1,2}.graded.jsonl`.

## Resolving the screening discrepancy

Increasing the allowable fuel for a whole candidate from
2048 to 65535 in the private screen brings replay agreement
on the originals to **100%**. Agreement on proposed fits
also holds at 100%, with no truncation. The official grader
is unchanged. The correction raises the same-arity ceiling
to **1.95 points** on excluded groups and 1.83 at 4+.
On tune it remains 1.72 points overall, 0.88 at 4+.
Replacement becomes possible on 37.31% of excluded problems.
It remains possible to lose a correct answer on 6.97%.
Other native value and execution bounds still apply.
Neither screen clears the three-point threshold. Drop
the selection experiment. A failed directory setup wrote
no results before the repeat. See
`launch/{alternate-sw.sh,editwide.py,edits-more-src/}`,
`sw-oracle.{log,json}` and `sw{t,0,1,2}.graded.jsonl`.

## Before growing or shrinking a plausible solution

Replacing an operation leaves the shape and
input dependencies of a computation nearly
fixed. A spurious solution can be missing an
operation entirely. Measure how much a local
search around the first plausible solution
can recover before training a judge.

* Start from the [reproduced original](traced-learning-from-possible-answers.md#targeting-exploration-by-the-hypothetical-update-did-not-help)
  at 100k, each deployment on training sources
  excluded from its own practice. Keep every
  request in the denominator. Preserve blanks
  and answers outside the ordinary expression
  language such as special indexed and affine
  answers. Verify expansion against the
  original submitted program.
* At any node including an input or the root,
  insert a unary operation above that node, or
  a binary operation with an extra read of
  any input in either position. Also delete
  a call by keeping one child. Compare with
  swapping a call or read for one with the same
  arity, as above. Deduplicate expanded programs.
  For each family try up to 4096 edits in
  increasing change in predicted price and
  retain the first 64 fits. Check exposure
  after 32 and 256 attempts too. A change in
  price counts every inserted and removed
  action, including reads. No tuning on dev.
* Generate on shown examples alone, using
  the [wider screening allowance](#resolving-the-screening-discrepancy).
  Freeze candidate lists before revealing
  grades. Check that every screened original
  and every retained candidate fits the
  shown examples, then grade independently,
  including fuel. Report the chance of a
  possible repair and of breaking a correct
  answer on all requests, 4+ and by family.
  Neither figure measures actual choice.
* Predict that growth can reach at least
  one additional percentage point beyond
  replacement. Study selection if the union
  can repair at least 3 points with 2 points
  at 4+, or 2 points within 256 attempts per
  family with less than 10% of all requests
  at risk. Otherwise keep the first program
  and document where the limit lies. Prefix
  `d28on`. No dev or locked test.
  2026-12-30 Pacific.
