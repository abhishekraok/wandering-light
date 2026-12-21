# Can search teach the solver to invent values outside its vocabulary?

## 2026-12-20 Pacific, before fitting

The [learned functions](traced-open-search.md) compress expressions
already encountered during successful searches. They preserve
literal values. The chart discards nontrivial constant-valued
intermediates, so an unseen literal may require a long workaround.
Can the learner infer a *new* number from the examples by transferring
how it used familiar numbers?

Treat a constant as a hole in a small program. This follows
[Learning to Infer Program Sketches](https://people.csail.mit.edu/asolar/papers/NyeHTS19.pdf)
and [Synthesising Programs with Non-trivial Constants](https://link.springer.com/article/10.1007/s10817-023-09664-4).
The hypothesis is about transfer to new arguments of existing
functions. No special values chosen from the test or dev problems,
no task-specific macros. The proposals see only the shown stacks.

- Generate possible parameters from relations that hold across
  examples. Use arithmetic differences, ratios, affine maps,
  integer floor intervals and remainders. Compare integer arguments,
  scalar list summaries and output values or lengths. Include
  values at fixed positions of a list. Compile each selected
  number to ordinary mark-28 operations by repeated doubling.
  All proposals and checks run on the solve clock. Charge a
  logical probe per attempted relation over a column. Compare
  at equal time and CPU in addition to remaining attempts.
- Fit a pooled logistic score to predict which numeric literals
  occur in the original verified training searches. Share features
  across literal values, including evidence from the above relations.
  Compare a simple fixed order with the same proposals, and
  optionally a small task-independent vocabulary from mining
  evidence. Compare inserting new constants alone with also using
  the evidence to promote familiar candidates. Give new values
  cost 6 or 10 in the fixed control. Try up to 4 or 12 per problem.
  Test a simpler, fixed alternative adding just the next integers.
- A second option, if missing parameters look useful, is to learn
  from where the expanded search succeeds. Replay the solver on
  mining groups with an enlarged vocabulary. Learn which
  constants are worth keeping and how to price them or their
  parent contexts. Compare to the same search with fixed new
  literal costs. Check if extra solves transfer to new groups.

Start with the existing **delayed** search, extended functions
(`verified96.npz`), lifted operations and 10% joins. Use the
training tune groups at 10k, 50k and a separate 20 ms clock with
50k ceiling. Compare the additional work to a larger cap on the
original solver if needed. Predict at least +1.5 percentage points
on ordinary solve rate at one matched cost without losing at the
other deterministic cap. Inspect which gains truly require new
values and which fit the shown examples spuriously. Require ≥1
additional point or 10% extra savings without a loss to credit
the new learning over simpler proposals. Check the best method
on source groups excluded from fitting or a held-out source
before deciding on dev. Freeze the comparison before any dev
read. No locked test. All artifacts, including pilot code, under
`checkpoints/traced-open-20261220/` in the main checkout.

## First results on tune

**The proposals help a little. Learning how to price them has not
beaten a fixed price convincingly.** A logistic model fits binary
occurrence in a verified program with a separate intercept for
each known literal and features shared across them. Price new
candidates by subtracting twice their shared score from 12, with
the usual rounding and clipping. The strongest signals are exact
scale, remainder and division relationships on integers.

| Variant | 10k | 50k | 20 ms |
|---|---:|---:|---:|
| Original learned library | 70.79% | 72.51% | 68.38% |
| Add the next integers, cost 10 | 71.13% | 73.88% | 68.04% |
| Infer, cost 6 | 71.82% | 73.54% | 69.42% |
| Infer, learned prices | 72.16% | 73.88% | 69.76% |

The table adds at most four literals. The 20 ms values are medians
in alternating orders except the single fixed-extension run.
For the learned proposals, median CPU at that deadline is 1.98 s
vs 1.97 s for the original. The score difference of 1.38 points
falls just short of the prediction. At 50k the same comparison
takes 8.98 vs 9.47 solver CPU s, yielding 63.72% on 4+ steps
in both. The deterministic pilots ran on cores 8–15 alongside
[the cold-start study](traced-fast-bootstrap.md) on cores 0–7,
with substantial timing noise. No precise speed claim.

Gains include quotient and remainder tasks requiring unfamiliar
divisors. The learned prices also make a joint quotient and
remainder cheap enough. Promoting familiar values wins on an
append task and loses on a list aggregation. The fixed extension
helps on compositions involving the next integer but misses the
larger values. All returns regrade consistently. Evidence in
`launch/{lit.py,litverify.py,literal-*.sh,boot-extend.sh}`,
`lit.json`, `lit-*.json`, `audit-lit{caps,ms,rep}.json` in the
campaign directory. No dev evaluation.

### Second screen

The matched gains suggest a missing capability. Try the registered
extended teacher. Also allow a relation **after** taking a difference
between output and input, or removing a common multiplicative
factor from the outputs. These are ways to bind a hole buried in a
composition. Charge each transformation and probe to the same budget.
Try summing or subtracting two input columns first. Include extending
lists by a constant prefix or suffix shared by the shown outputs.
Use only literal values determined by these rules or by verified
training searches. Compare to a similarly sized unconditional
vocabulary of small values and a simple uniform price. Carry over
the earlier gates, including learning vs the fixed proposals. If
the learned score is unhelpful on the extended pool, use a fixed
version for a grouped check only when the proposals themselves
pass. Evaluate the teacher cost separately.

### Extended training search

The second teacher uses the original policy with learned functions,
12 extra integer slots at price 6, common constant list ends, and
100k attempts on the unsolved mining groups. Retain the original
shown examples for features and parameter proposals. Also require
each fit to match a deterministic spread of **training** pairs up
to the executor's limit. The independent grader still checks all
pairs. All training IDs are covered by the grouped mining split.

This solves **58.03% of the remaining mining tasks**, raising total
verified coverage from 68.78% to 86.90%, and the 4+ rate from 46.63%
to 73.74%. Of these new successes, 10.22% use a new integer and
0.54% a proposed list. Previously learned functions occur in
51.34%. Most of the increase needs another explanation. See the
[separate teacher test](traced-counterexample-teacher.md).
Cost is 288.93 CPU s, overlapping the deterministic edge screen
on separate cores. Independent regrade agreement 100%. Evidence
in `launch/{literal-remine.sh,lit2.py,lit3.py,teachlit.py}`,
`newlit.json`, `l2-mining.json`, `audit-l2mining.json` and `teachlit.json`.

### Two-step relations on tune

The richer proposals now pass the tune screen, with gains
concentrated on short tasks. The learned price offers little
extra. The simpler vocabulary from training alone transfers
weakly at the larger budget.

| Variant | 10k | 50k | 4+ at 50k |
|---|---:|---:|---:|
| Existing learned functions | 70.79% | 72.51% | 63.72% |
| Integer proposals, cost 6 | 72.51% | 74.23% | 64.60% |
| Integer and list proposals, cost 6 | 73.20% | 74.91% | 64.60% |
| Same, learned integer cost | 73.54% | 75.26% | 64.60% |
| Reprice from the extended teacher | 73.54% | 75.26% | 64.60% |
| Most frequent new integers only, up to 12 | 70.10% | 74.23% | 65.49% |

The new solves use the number in an integer floor division,
including inside a longer expression, a remainder or a list end.
The ordinary vocabulary control misses several of these. On the
other hand, gains include related problems from the same parent.
At 50k proposal probes use 0.66% of the total attempted work in
the learned variant. Cost 6 needs 8.28 CPU s, learned 8.25 s,
control 11.35 s. Some deterministic cells ran under different
loads on cores 8–15, overlapping the teacher comparison. The raw
numbers do not establish speed. See `launch/literal-compose.sh`,
`l{2,3}-*.json` and `audit-l23.json`. All returns replay correctly.

**Comparison before confirmation.** Repeat the simple price 6
and the learned candidate order and pricing at 20 ms. Try a
uniform price of 3 as an additional untrained control. If the
learner still misses the learning criterion, carry the simplest
fixed rule within half a point of the best fixed rule. To assess
generality, test it and a control with only integer proposals in
the original held-out training folds with the corresponding
learned policies. Compare to the delayed function solver, no
other changes. Check the 10k, 20 ms and 50k budgets with the
original cap on the deadline, solver CPU and wall, and KodCode
transfer. Seek a positive change on the pooled groups at matched
cost. Require an improvement of at least a point or a confidence
interval excluding zero for a separate confirmation on dev.
If it passes, test the combination with efficient search learned
from [execution costs](traced-expression-grammar.md) separately.
Otherwise stop expanding the proposals. No test split.

### Repeated timing and a simpler version

The median solve rate at 20 ms is 67.35% for delayed search with
learned functions, 70.79% for adding inferred constants at a
uniform price of 6, 70.79% at price 3, and 71.13% with learned
prices. At 10k and 50k the two uniform prices match at 73.20%
and 74.91%. With price 6, solve CPU falls from 3.11 to 2.89 s
and 9.40 to 8.03 s respectively. Adding a scoring model
only gets to 73.54% and 75.26% with 2.91 and 8.05 s CPU.
Keep the original price of 6 for the grouped comparison.
Remove the scorer, retain at most four new integers in order
of increasing magnitude, also propose the maximal fixed prefix
and suffix of flat list outputs. Charge all relation probes.
Use the shorter code after matching untimed pilot answers,
attempts and grades. All logged answers regrade correctly.
See `launch/literal-and-students.sh`, `lrep-*.json` and
`audit-litfixed.json`. The evidence so far supports inferring
values, without a specific advantage for learning their prices.

The shorter implementation matches the prototype on 100% of
tune programs, grades and attempted work at 10k and 50k, both
with and without list constants. Independent replay agrees on
100% of returned programs. See `launch/{params-small.sh,proposals.py,propilot.py}`,
`par-*.json` and `audit-param.json`.

### Held-out groups, 2026-12-21 Pacific

| Delayed function learner | 20 ms | 10k | 50k | 4+ steps at 50k |
|---|---:|---:|---:|---:|
| No proposals | 66.73% | 70.19% | 73.55% | 57.30% |
| Integer proposals | 68.05% | 70.92% | 74.18% | 57.30% |
| Integers plus fixed list ends | 68.39% | 71.07% | 74.33% | 57.30% |

Inferred values pass the statistical screen. At 20 ms adding
both kinds yields +1.66 points [0.74, 2.58], with 2.60% more
CPU and 4.13% less wall. At 50k it gives +0.78 [0.14, 1.48],
6.38% less CPU and 5.78% less wall. Paired 95% bootstrap of
generating solutions. Training only on KodCode gives 86.76%
vs 84.51% on other sources at 50k. The change is 0.00 points
on 4+ steps at 50k and only +0.28 on that group at 20 ms across
the held-out folds.

**Set this aside.** Most of the gain is on short tasks. The
learning component did not outperform fixed prices on tune.
The extra integer and list rules would make it harder to tell
what transfers to different search spaces. The follow-up now
prioritizes [learning from verification](traced-counterexample-teacher.md)
and [controlling execution cost](traced-operator-credit.md).
Defer the proposed dev and combined comparisons. No changes to
the solver from this pilot. Independent regrading agrees on 100%
of returns. See `launch/challenge-remaining.sh`, `gp*-*.json`,
`gp-grouped.json` and `audit-gp*.json` under the campaign
directory.
