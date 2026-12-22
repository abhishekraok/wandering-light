# Can a solver learn how to search before it sees a problem?

## Before generating values, 2026-12-21 Pacific

[Learning inverse programs](traced-synthesizing-inverses.md)
helps the solver work backward. The discovery method uses
the actual values that occur in earlier questions and
answers. A new machine may have no such history. Can we
obtain useful search behavior just by experimenting with
the operations available to the machine?

Start at the literal operations, which take no arguments.
Call any type-compatible function. Save the new values
and use them in further calls. Use the same solver to
answer questions about those experiences, such as how
to get back to one operand. The idea is related to
[novelty search](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/lehman_ecj11.pdf)
and [learning inverse models through exploration](https://arxiv.org/abs/1301.4862).

* First remove **all training data**. Use the fixed lifted
  vocabulary. Give every non-read action the same price
  (round twice the natural log of vocabulary size). Use
  uniform prices for the reverse discovery search too.
  Do not count type signatures or the stack interpreter
  as learned. Do not read any traced data for this fit.
  No use of names or hardcoded forward solutions.
* Try a pool of unique values of each type. Choose operations
  uniformly with random argument tuples, sampling each
  operation equally in rounds. As a control use a pool
  weighted by encounter frequency. Try favoring the values
  responsible for *more* new discoveries, or a cap on the
  size of retained values, to limit wasted work. Start with
  8 and 32 calls per available operation per round, four
  rounds. Use the original learning code's signature
  grouping, collision check, disjoint pools and 80% rule
  validation, with up to 32 values per pool and 10k attempts
  per problem. Try one extra exploration round only if
  there are not enough teaching pairs. Use seeds 0, 1 and 2
  for a promising outcome, inspecting problems solved as
  well as unseen-argument recovery. Include learning costs
  and charge all exploratory work.
* Measure real cost and accuracy on traced tune at 10k
  and 50k. Save 10% for learned joins, with delayed
  evaluation, memoization and lifted operations throughout.
  Compare to entirely forward, handwritten joins, shuffling
  by signature, verified single-operation inverses and the
  same learner with pools from training questions. Expect
  at least two points over forward, positive change on
  4+ steps and a point over shuffling at a budget, with
  no more than a point lost to learning with data. Check
  forward with 25%, 50% and 100% more attempts, doubling
  further to cover both CPU and elapsed, including the
  one-time cost of discovery. Rotate close comparisons.
  Use held-out training groups, independent regrading and
  paired intervals by source for confirmation. A fit
  independent of the tasks may be reused across groups.
  Report the value of repeated use independently from
  first-use cost.
* Separately, measure whether a solver **with** prior
  experience can use this strategy when new actions are
  added, keeping its current student. Repeat inside the
  excluded training folds if within one point of
  discovery from training questions and answers. Do
  not adapt the discovery method to particular actions.
  No tuning on dev, training on tune or locked test.

Evidence and pilots in `checkpoints/learning-value-20261221/`.
