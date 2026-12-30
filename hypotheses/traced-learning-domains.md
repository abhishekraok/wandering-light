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

## Before asking which arguments prevent a successful call

The first local table often had to learn the
same lesson from scratch on each request. A
[probe before practice](traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper)
can amortize what the solver learns about a
result. Try learning about arguments this way.
If every call with an empty list fails, one
empty list in a whole column of proposed
arguments could save the cost of trying the
operation on any of them.

[Daikon](https://plse.cs.washington.edu/daikon/)
suggests looking for properties that always hold
on successful trials. [PreCA](https://ijcai.org/proceedings/2022/260)
asks for new examples to learn preconditions
of unfamiliar programs. Here an experiment can
**change just one argument in a successful call**.
For example, a call on an empty list and zero
might fail only because of the zero. Try the
empty list again with a partner that has worked.

* Start with the panel used for learning return
  types. Consider sign, size and magnitude classes
  of numbers, and length and nesting of lists.
  Include larger integers in the experiments.
  Infer a possible reason for failure if no
  successful call exhibits that property in that
  slot. On ambiguous arguments, try exchanging
  one slot at a time with a successful call.
  Revoke the rule on any success. Also try
  random partners with the same probe allowance
  and the original panel alone. Compare failures
  and mistaken exclusions on fresh synthetic
  operands including corners not in the panel.
  No operation names or program text as features.
* Compile the remaining conditions into masks.
  Pool each over the examples of a single
  operand with bitwise OR. Independently check
  whether a proposed call matches either mask
  on its first example alone and on any.
  Tag forward applications in ordinary search
  without suppressing them. Count VM misses
  and fuel attributed to such calls, including
  delayed evaluation. Track disagreements on
  actually observed values, complete retained
  results and winners. A call producing a value
  on one example can still fail on another.
  Unexecuted proposals are outside the evidence.
* Use 100k practice with selective verification
  and probed return types. Also inspect the
  one-pass PCG learner with 96 inventions on
  training tune at 100k. Keep lazy evaluation,
  call caching, type delays and 10% joins.
  Check every decision against the ordinary
  solver. Regrade independently. The measure
  of work is optimistic because another use
  might have to populate the same cache entry.
* Expect changing one argument to reduce false
  exclusions on fresh synthetic calls relative
  to the initial screen. Expect at least 10%
  of actual forward fuel or executions flagged
  in either phase with fewer than 0.1% of
  retained results and no winning call blocked.
  If so test the corresponding rule in live
  search. For a live claim require savings on
  both clocks including discovery, an exit for
  wrong predictions and independent replay on
  excluded sources. No dev or locked test.
  Prefix `d28lv` in the same directory.
  2026-12-30 Pacific.
