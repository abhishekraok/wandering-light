# Can search learn where an operation applies while solving one problem?

## Before learning from local executions, 2026-12-25 Pacific

**Try learning from failed calls even if no answer is ever
found.** A call that works on numbers might still fail on
every negative number. A word that behaves like the identity
on short lists might do something useful on longer ones.
These dependencies concern the *values* in a computation.
A [rule about which operations compose](traced-learning-redundant-compositions.md)
sees only their names. [Learning Abstractions for Program
Synthesis](https://web.eecs.umich.edu/~xwangsd/pubs/cav18.pdf)
uses semantics to derive abstract transformers. Here the
system gets observations from executing programs it was
already trying. Treat its inferences as guesses.

* Start a fresh table for each request, including unseen
  words. For each operation, operand slot and coarse input
  class record actual calls on a cache miss. Separate
  negative, zero, unit and larger positive integers. Group
  lists by emptiness, length and nesting. Record failures
  and whether successful results only copied a particular
  operand. No extra probes. A failure is a VM error or
  wrong output arity. Pending, ignored or duplicate results
  are not failures. Track the support threshold as a count
  of executions, not a guarantee of distinct arguments.
* If enough observations in a class all failed, predict
  failure for any proposal whose column includes that class.
  If the evidence for each class in a column supports a copy
  of that operand or failure, predict a redundant result.
  A copy cannot provide a new column. Keep reads, literal
  calls and final joins. Test prediction for failures alone,
  copies alone and both together. Skip a predicted rejection
  before charging an attempt. Charge table work in the clocks.
  Test thresholds 4, 16 and 64. Compare with the original,
  a build with observation only, and disabling the rules.
  Also compare to replacing the classes by a stable hash
  or using only the broad operand type.
* Begin with an observer on tune at 10k and 50k with the
  corrected student, lifts, lazy evaluation, within-search
  caching, 10% ordinary joins. Check all programs, grades,
  attempts and executions against the original. Measure
  potential rejection rate, VM fuel, immediate witnesses
  that contradict a prediction, and how many actually
  retained columns or solutions would have triggered one.
  Pending columns whose fate we never learn are unknown.
  Require 5% of attempts or immediate fuel flagged in an
  observer with at most 1% of actually retained columns
  flagged before running a live variant. Check a small-cap
  and a large-cap observer. Confirm flagging against direct
  synthetic traces, including revoking an inference after
  contrary evidence.
* Predict savings from a small learned domain that the
  learner can infer on an unfamiliar language. Keep a
  variant on tune if it saves 10% solver CPU without a loss
  or gains a point with a positive change on 4+ at a cap
  while losing at most half a point at the other. Test cost
  survivors with the ungraded learner and learned inverse
  rules, and compare to suppressing edges. Rotate timings.
  Include learning in CPU and monotonic elapsed time, give
  the cheaper comparator 25%, 50%, 100% more attempts and
  double until both clocks are covered. Require positive
  paired lower 95% bound by source and better 4+ at no
  greater measured cost on excluded groups before a frozen
  dev proposal. No training on tune or dev. No locked test.

Private pilots and evidence in the main checkout under
`checkpoints/learning-value-20261221/`.
