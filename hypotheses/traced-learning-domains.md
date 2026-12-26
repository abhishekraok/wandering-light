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

## Local rules see too little work

**Stop before filtering.** At the more permissive support
of four, combining failures and copies flags 4.72% of the
attempts at 50k. These consume only 2.67% of immediate
execution fuel. A rule can identify a cheap mistake reliably
and still have little to offer a solver already caching its
own computations. No observer clears the 5% bar.

| Cap | Support | Attempts flagged | Immediate fuel | Retained flagged | Contradictions among flags | Unresolved among flags |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 4 | 3.52% | 1.48% | 0.11% | 1.12% | 17.62% |
| 10k | 16 | 1.37% | 0.22% | 0.01% | 0.23% | 17.77% |
| 50k | 4 | 4.72% | 2.67% | 0.06% | 0.47% | 16.06% |
| 50k | 16 | 2.70% | 0.59% | 0.00% | 0.11% | 18.52% |

At 50k and support four, failures alone flag 4.04% and
copies alone 0.79%. No direct solution triggered the
combined rule. Some retained values did. Unresolved flags
on delayed calls prevent a general accuracy claim.
All observation modes reproduced original search outcomes
and work. See `launch/{domain-observe-guo.sh,localdomains.py,gucheck.py}`,
`guo{10,50}-proof.json`, `audit-guo{10,50}.json` and
`guo-gate.json`.
