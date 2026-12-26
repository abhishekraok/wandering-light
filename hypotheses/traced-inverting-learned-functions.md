# Can a learned function bring its own backward rule?

## Before transferring the inverse library, 2026-12-25 Pacific

A [function discovered during training](streaming-function-discovery.md)
is an executable tree of operations. The [solver that learns
to search backwards](traced-learning-without-requests.md)
already knows how to undo some of them. Can a function
acquire that ability **when it is created**, even with
few examples of the composite computation? The idea
of local [witness functions](https://www.microsoft.com/en-us/research/project/prose-framework/tutorial/)
is to turn a desired result into requirements on
arguments. Here the local rules themselves are learned
from experiments on the machine. They can be wrong.

* Start from the frozen corrected student, and separately
  the ungraded learner. Use the base task-free discovery
  run, equal prices and seed zero as before. Examine only
  their learned definitions, using the same independent
  synthetic operand pools. Reproduce the base rule menu
  first. A call site has one or two parameters. Attempt
  to solve for one from the goal and its partner. Include
  the special case of the same argument in both slots.
* Compare **direct** discovery by executing one operation
  from the base vocabulary, allowing the new vocabulary
  too, and **composition**. For composition, walk down
  the expression from its root to the missing input. At
  each step compute the known sibling, when available,
  then use an existing inverse of the parent to predict
  the next operand. A repeated child can use a diagonal
  rule. A projection can ignore an unknown sibling.
  A branch requiring the operand it is trying to recover
  must not inspect its value. Record what it cannot solve.
* Test the empirical 80% rule-validation criterion with
  the same minimum variation as base discovery. Separate
  the data used for fitting and validation. Also check
  newly explored pools with seeds one and two. Report
  unresolved and undefined cases and the fraction of
  rules not testable there. Compare a hybrid with the
  cheaper rules preferred. Keep every base rule and
  validate any proposed forward program on **all** shown
  pairs at search time. Do not treat empirical recovery
  as an identity.
* Measure how often a trained solver might have used
  these additional steps as the root or within the
  expressions of its verified training solutions.
  Use actual executed values to test operand recovery,
  and separately measure coverage by the original
  menu after expanding the function. No target labels
  at inference. If direct or composed rules recover a
  final operand on at least 1% of verified requests, or
  equip at least 10% of new definitions with a rule,
  check whether they help when searching for fresh
  goals. If the relevant coverage is small, investigate
  composing rules directly for **root contexts** learned
  from training solves, with the new call available only
  at the backward step. The operation must not branch
  the ordinary forward search.
* On tune at 10k and 50k use cached delayed search with
  10% join attempts. Test base, direct and structural
  additions and the union, with a disabled parity check
  and type-preserving shuffling. Include discovery,
  alignment, verification and search costs. Require a
  point more solves including positive 4+ at one cap
  with at most half a point lost at the other, or 10%
  less solver CPU with no loss and both whole-job
  clocks improved. Refit on excluded training groups
  and give the cheaper solver 25%, 50%, 100% additional
  work then double to cover both total clocks. Require
  paired improvement by source at covered cost. No
  selection on dev, no locked test.

Evidence and private pilots under
`checkpoints/learning-value-20261221/` in the main checkout.

## Can newly created functions run backward? 2026-12-25 Pacific

**Often, but every observed case was also approachable
one step at a time.** The two training models both
reproduced the exact original inverse menu. Coverage
here means the share of added functions with any
validated backward rule, or the share of eligible
roles (which argument to recover, with which input
types). The last column tests recovery of at least one
argument of a learned outermost call on actual training
solutions. Its denominator is all verified solutions.

| How the rule was found | Learner | Functions | Roles | Final argument |
|---|---|---:|---:|---:|
| One original operation | Corrected | 7.29% | 6.50% | 1.59% |
| One operation including new calls | Corrected | 22.92% | 18.70% | 6.02% |
| Compose | Corrected | 35.42% | 34.15% | 9.09% |
| Union | Corrected | 38.54% | 37.40% | 9.66% |
| One original operation | Ungraded | 4.17% | 2.68% | 0.82% |
| One operation including new calls | Ungraded | 17.71% | 11.41% | 3.34% |
| Compose | Ungraded | 22.92% | 18.79% | 2.52% |
| Union | Ungraded | 27.08% | 24.83% | 4.37% |

The union recovered an argument somewhere in 15.11%
and 7.30% of verified training answers, respectively.
Training used submissions in the ungraded case. Grades
only select its diagnostic subset. All selected programs
replayed both before and after expansion. In **0.00%**
of either set did the union recover a final argument
while the original library failed to recover any
argument at the expanded root. The two arguments need
not be the same value. A new rule can still bypass the
search for several intermediate expressions.

On newly explored operands, 100.00% of the retained
rules were testable and passed the threshold on both
seeds. Repeated input values across pools are possible.
For the union, pooled within each seed, recovery was
100.00% then 99.93% for corrected and 100.00% then 99.91%
for ungraded. All failures were undefined predictions.
Given roles and the base menu, composing took 0.040
and 0.035 CPU seconds against 0.223 and 0.286 for
single operations in the full vocabulary. The complete
diagnostics including validation used 2.27 and 2.44 CPU
seconds on separate cores during another experiment.
Both learners pass the coverage test for live search.
Rotating bodies within the same signature, recovered
position and inverse arguments changes 86.96% and
81.08% of the added bodies.

Evidence in `launch/{compile_inverse.py,invuse.py,icperm.py,invert-new-functions.sh}`,
`ic{v,u}-{summary,uses,direct,full,compose,hybrid,perm,disabled}.json`
and `zdx.json` in the checkpoint directory above.

## A reversible function rarely changed the final program

**Stop on tune.** The new rules fit all the expected
call signatures in both libraries. Every version gave
the same grade on every request. This includes the
typed shuffle. The disabled versions also reproduced
every program, join count and attempt count.

| Training | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Corrected | 71.82% | 59.29% | 74.57% | 65.49% |
| Ungraded | 68.38% | 53.98% | 72.51% | 64.60% |

With the union the total attempts changed on 12.37%
and 7.56% of corrected requests at 10k and 50k.
The corresponding figures are 11.00% and 8.59% with
ungraded training. A final step using an added rule
appeared on 0.69% at both budgets for corrected and
0.34% and 1.03% for ungraded. No returned program
ended by joining on one of the composition-only
menu's new rules. Composing took 5.9% less solver
CPU at 10k for corrected, about the variation of a
disabled repeat. It cost 2.6% more at 50k. No
version saved 10% even before including discovery.
All grades replayed. The synthetic validation measured
what could be recovered if requested. Here the useful
operands were already available or hard to reach in
the search.

See `launch/{ivb-test,iub-test}.sh`,
`{ivb,iub}{10,50}-proof.json`,
`{ivb,iub}{10,50}-*.rows.jsonl`
and the corresponding audits.
