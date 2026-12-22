# Can partial executions teach the solver to work backward?

## Before the pilot, 2026-12-21 Pacific

An operation that fails on a problem may have worked on
one example. That tells us **a pair of argument values
that produces the desired result** there. Many different
programs may produce each of those values. Look for
alternative arguments that still work together on the
first example and generalize to the others.

This uses the feedback available to [Probe](https://arxiv.org/abs/2010.08663)
and [the earlier partial fit experiment](traced-learning-from-partial-solutions.md).
Here the execution record describes the function's
action on particular inputs. Keep the prices unchanged.
Unlike [synthesized inverses](traced-synthesizing-inverses.md)
this needs no off-line inverse training, injectivity,
or access to operator definitions. It also cannot guess
a totally new pair of operand values without more work.

* Use the corrected student, lifts, delayed execution
  and 10% joins with 10k and 50k total attempts. Tests on
  tune only. Record distinct binary applications whose
  result on the first example is the desired value there.
  Keep them even when checking further examples fails.
  At the original join point index available expressions
  by first value. Spend the reserve trying the cheapest
  further combinations consistent with a recorded
  application. Keep the solver's usual VM semantics, early
  failure and policy costs. Charge all materializations,
  guesses, forward checks and indexing time. Require exact
  full-example execution. Log actual work and headroom
  before changing any setting.
* Check the disabled build against the original answers,
  work and charges. Score forward alone and handwritten
  joins, the new method alone, and giving it half or a
  quarter of the reserve before ordinary joins. Include
  a scrambled constraint control preserving types. Test
  a 25% reserve for the new method if exhaustion is
  common and recheck with the same fraction assigned to
  existing controls. Use rotated comparisons, fresh
  processes and independent regrading. Give cheaper
  comparisons 25%, 50%, 100% or 200% more attempts as
  needed to cover job CPU and elapsed.
* Predict at least two points over pure forward search
  at 10k. To carry to excluded groups require at least
  a one-point advantage at a covered budget with a gain
  on 4+ tasks and no more than half a point loss at the
  other budget, or 15% lower CPU and elapsed with at
  least the same score. Compare the generic solver to
  forward and scrambled constraints. Compare the hybrid
  to original handwritten joins. Also report the
  strength of [learning across problems](traced-synthesizing-inverses.md)
  under the same budgets. Require positive intervals
  on held-out training groups before a dev transfer
  study. No tuning on dev, no locked test. The feature
  may pay only on new vocabularies or tasks with more
  repeated values. A negative result here would favor
  learning a rule that generalizes to new operands.

Evidence in the main checkout under
`checkpoints/learning-value-20261221/`, including pilot
code under `launch/`.
