# When does an expensive early search pay for itself?

## Before pooling the search budget

A learner may need an expensive discovery
before any cheap question can teach it.
[Removing type hints and simple lessons](traced-learning-from-call-counts.md#an-expensive-lesson-can-lower-total-work)
gave such a case. A uniform limit on work
left the learner stuck. Increasing the limit
tenfold actually reduced the work consumed
as the learner recovered the meanings of
most calls. Was the benefit mainly that
the learner answered harder questions, or
did those answers remove work from the
remaining search?

### An intervention on what the next search can use

* Keep only multi-call profiles with no
  signatures or wiring. Give each learner a
  pool of 1k applications per eligible
  program in total, including incomplete
  attempts. Search short programs first.
  Keep the same rule for asking about further
  examples on unresolved profiles. Give
  each program a local limit of 10k until
  10% of the pool is spent, then 1k. Keep the
  larger allowance for the last question
  started within that first 10%. Also test
  0%, 1%, 5%, 20% and 100%.
* Repeat with **the same early lessons** but
  withhold the resulting restrictions from
  later searches. Still propagate all the
  completed evidence for final recognition.
  Also run with no access to earlier results
  during any search, always allowing up to
  10k. Verify the book of choices, work and
  accepted answers across the common prefix.
  Keep all strategies within the pool.
* Use the original order within each length
  and repeat after shuffling ties with seeds
  894191 and 894192. Pool exclusions, report
  variation across orders. Verify choices on
  every successful search after freezing. Use
  the same held-out training sources for name
  recovery, with all calls and whole profiles
  scored even when a lesson was skipped. Track
  CPU separately. No dev or locked test.
* Predict that giving the early 10% a larger
  allowance recovers at least 85% of excluded
  calls, with at least ten percentage points
  due to using these answers in later searches.
  Seek lower total application counts than
  uniform 1k. If the learner needs more
  expensive lessons, examine how to choose
  them. Prefix `d28jx`. 2026-12-29 Pacific.

## Early evidence helps by changing later search

![Pay for expensive lessons early](../reports/learning-value-20261221/early-evidence-for-later-search.png)

**The early answers identified only 1.68%
of excluded calls.** Letting those answers
restrict later searches raised final recovery
to 94.46%. Holding the same evidence for
final identification gave 1.68%. Every order
gained over 91 percentage points from this
feedback. The learner needed 35.49% of the
application pool, compared with 100.00% for
the held evidence. Each comparison excludes
simple lessons with a single call.

* With a larger allowance through the first
  10% of work, all names were identified on
  88.09% of excluded profiles. Recovery of
  individual calls varied from 93.87% to
  94.79% across orders. In one order the
  learner identified **no name** in the
  early phase at any exclusion and still
  reached 93.87%. The other orders ended
  their early phase at 2.10% and 2.93% on
  excluded calls.
* The learner spent 10.51% of the pool
  early, including the last chart begun
  before the threshold. Only 1.34% of
  eligible programs used more than 1k.
  CPU fell 68.51% relative to uniform 1k
  in these runs. Uniform 1k exhausted
  every chart. The 5% schedule averaged
  62.68% recovery but varied from 0.00%
  to over 94% between individual splits.
* Allowing larger searches throughout
  recovered 95.01% using 74.55% of the
  pool. Without carrying earlier results
  into any proposals, even the larger
  allowance gave 26.34% and reached only
  11.77% of eligible programs before running
  out of work. Longer searches alone
  explain little of the gain.
* These are dictionary results on verified
  teacher profiles, with no deployment yet.
  Measured candidate applications. CPU covers
  inference and bookkeeping in independent
  processes. Checked the shared prefix
  including all surviving derivations, every
  assignment after freezing and the earlier
  controls in the original order.
  Registration `36f44627`. See
  `d28jx-results.json`, `launch/d28jxlearn.py`,
  `launch/d28jxscore.py`, `d28jx.log`,
  `d28jxscore.log` and `d28jx` frozen records
  in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Before testing the value of partial knowledge

Can a learner send just confident answers to
the next search, or does it have to transmit
uncertainty too?

* Repeat the 10% schedule with the same early
  searches and all orders. After the early
  phase pass either every restriction, only
  names with a single implementation, just
  the frozen initial choices without further
  updates to proposals, or nothing. Also
  try passing a restriction only when it has
  at most 2, 4, 8, 16, 32 or 64 alternatives.
  These are nested information controls at
  a given state, but the resulting trajectories
  can differ. Never prune any alternative
  merely for having low confidence.
* Keep propagating all observations for final
  recognition. Compare against the earlier
  runs, verify each commitment and the exact
  proposals allowed into later searches.
  Use the same pool of applications,
  eligible lessons and excluded callers.
* Expect the complete feedback learner to
  lead the certainty-only learner by at
  least 30 percentage points on excluded
  calls and the frozen learner by at least
  15. Check whether passing at most four
  possibilities suffices for 85% recovery.
  No dev or locked test. Prefix `d28jy`.
  2026-12-29 Pacific.
