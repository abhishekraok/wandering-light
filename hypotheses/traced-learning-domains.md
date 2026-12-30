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

## Additional probes catch fewer valid inputs but still flag answers

![Learning when a call will fail](../reports/learning-value-20261221/learning-when-a-call-will-fail.png)

**Keep the checks out of live search.**
On a fresh synthetic panel, changing one
argument of a successful call reduced the
share of valid calls flagged by mistake
from 0.655% to 0.174%. Random partners did
nearly as well at 0.189%. The revised
conditions still flagged calls inside 0.785%
of the answers during actual practice.

| Probe strategy before practice | Failures caught | Valid calls flagged | Fraction of flags correct |
|---|---:|---:|---:|
| Original panel | 81.628% | 0.655% | 98.438% |
| Additional random partners | 75.989% | 0.189% | 99.510% |
| Change one argument | 75.876% | 0.174% | 99.548% |

* Both extensions used 365.09% of the initial
  probe calls. Including learned functions
  brought this to 421.15%. On that larger
  menu the same synthetic test flagged
  0.403%, 0.116% and 0.106% of successful
  calls respectively. Calls repeated in
  discovery count against that allowance.
* The risk in real programs can go up.
  The initial panel flagged calls in 0.336%
  of practice answers when considering
  every pair. The two extensions flagged
  0.785% each. For example, the maximum of
  a nonempty list is present in that list.
  Trying a large number with arbitrary lists
  can make finding it by `index-of` look
  impossible. Probes could introduce new
  restrictions for previously untested
  magnitudes as well as revoke earlier ones.

| Change one argument | Executions flagged | Fuel flagged | Retained values flagged | Answers affected |
|---|---:|---:|---:|---:|
| Practice, first pair | 2.029% | 1.985% | 0.101% | 0.056% |
| Practice, any pair | 4.411% | 11.523% | 0.555% | 0.785% |
| After learning, first pair | 1.182% | 1.814% | 0.100% | 0.000% |
| After learning, any pair | 2.329% | 6.530% | 0.194% | 0.376% |

* Forward executions count actual misses in
  the call cache. Fuel includes delayed
  evaluations. Answers count recorded
  computation trees with at least one call
  inside them. A flagged tree might still
  have another solution. The estimate ignores
  later calls repopulating the cache. The
  observer suppressed nothing and established
  no clock saving.
* Reproduced ordinary practice at 69.80%
  and training tune at 74.91%, including
  programs and work. The new counters balanced
  and the grades passed independent replay.
  No dev or locked test.
* Registration `5d64609d`. Under
  `checkpoints/learning-value-20261221/` see
  `d28lv-results.json`, `d28lv-practice-panel.json`,
  `d28lv-deploy-panel.json`, `d28lv.log`,
  `launch/d28lvprobe.py`, `launch/d28lvguard.hpp`,
  `launch/d28lvcreate.py`, `launch/d28lventry.py`
  and `launch/d28lvgrid.py`. 2026-12-30 Pacific.

## Before asking the solver itself to refute a rule

**What if actual programs can supply the
examples missing from independent probes?**
Attribution on the frozen practice records
found that every answer newly flagged by
the extra probes used `index-of`. Only that
operation added a restriction. Test general
ways to find such mistakes without an
exception for any operation.

* Learn on the first 10% of the non-tune
  training sources in a seeded permutation
  (seed 910951). Keep a bit per condition
  on each argument position, recording
  whether any successful value had it and
  whether any failure did. Observe actual
  forward calls, including intermediate
  calls in unsuccessful programs. No use
  of whether a program solves the question.
  Evaluate on remaining sources, never using
  their successes for fitting. No tune,
  dev or locked test.
* Compare revoking any restrictions refuted
  on these calls, learning from actual
  failures alone without probes, and allowing
  additional probes only to remove restrictions
  from the initial panel. Include the original
  expanded rule on the same sources. Use the
  same 100k selective practice with probed
  return types. Check for changes in answers,
  attempts, VM work and grades. Count the cost
  of the first requests as free of any saving.
* Expect correcting the expanded rule from
  actual calls to stop flagging winners. Require
  flagged fuel or executions of at least 10%
  of the entire practice job and below 0.1%
  of retained results for a live follow-up.
  A failure would favor using the solver's
  examples for a different decision. Prefix
  `d28mc`. 2026-12-30 Pacific.

## Practice refutes mistakes but leaves little work to avoid

![Retractions and the cost of flagged programs](../reports/learning-value-20261221/retracting-rules-after-practice.png)

**Ordinary practice exposed the false
restrictions.** Use the first 10% of training
sources in a random order to revoke rules
whenever a call succeeds. On the remaining
sources no retained computation or returned
answer used a flagged call. Only **5.47%**
of total forward fuel remained flagged.
Learning from calls during practice alone
gave the same observed safety and covered
5.53% of fuel.

| Flag calls on any example | Proposals | Executions | Fuel | Retained results | Answers |
|---|---:|---:|---:|---:|---:|
| Initial probes | 12.004% | 4.169% | 11.110% | 0.531% | 0.336% |
| Extra probes can only revoke | 11.612% | 3.874% | 9.677% | 0.494% | 0.112% |
| Extra probes can introduce rules | 11.760% | 3.994% | 10.335% | 0.506% | 0.561% |
| Correct the latter from real calls | 10.958% | 2.969% | 5.465% | 0.000% | 0.000% |
| Real calls alone | 10.973% | 2.982% | 5.530% | 0.000% | 0.000% |

* These are percentages of the entire job.
  Allow no saving during initial observation,
  which covered 10.28% of requests. Among
  subsequent requests alone, practice without
  synthetic tests flagged 6.15% of fuel.
  Checking just the first example reduced
  this to 0.86%.
* Count a rule against an argument property
  when real calls failed on that property
  and never succeeded. For the correction
  variant, only remove rules when real calls
  succeed. Both methods saw intermediate
  calls without needing a final answer.
  Verified that observed successes never
  violated the learned restrictions in the
  fitting period. Repeated recording with
  both rules, checked matching call summaries,
  solver decisions and work, and regraded
  independently.
* Stop before using the rules during search.
  Neither reached 10% of fuel or executions.
  This is an observer on a single split,
  with no skipped calls, proof of correctness
  or measured speedup. No tune, dev or locked
  test.
* Registration `0f80fbfb`. Under
  `checkpoints/learning-value-20261221/`
  see `d28mc-results.json`, `d28mc.log`,
  `d28mc-observe-panel.json`, `d28mc-test-panel.json`,
  `launch/d28mcgrid.py`, `launch/d28mccreate.py`,
  `launch/d28mcentry.py` and `launch/d28mcguard.hpp`.
  2026-12-30 Pacific.
