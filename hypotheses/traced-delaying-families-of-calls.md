# Can a learned property delay a whole family of calls?

## Before charging now and executing only on demand

One observation from successful searches might be
worth more than one prediction at a time. An
operation has two queues of eligible arguments
at a given price. If it produces only lists and
we need a number, **none of their combinations
can finish the search now**. Represent that whole
product by a single promise. Charge its size in
the usual place. Expand it in order only if
the price reaches a possible consumer of lists.
The backward phase cannot use a list as the
missing argument of a scalar sum either.

An [earlier delay](traced-learning-completion-costs.md)
also moved the attempt charge, replacing cheap
attempts with expensive ones. [Another](traced-open-search.md#can-demonstrated-invariants-safely-defer-work)
still allocated each proposal. [Delaying
later examples](traced-refining-examples.md)
already pays. Try postponing even the first.
The intended comparison changes representation
and scheduling alone.

* Recover possible result types from calls in
  verified `d28ax0` practice programs, including
  which type the caller accepts. Attribute a
  learned function the result kind of its root.
  Separately execute each operation on small
  synthetic operands, including lists of lists.
  Delay on agreement among successes. Try the
  union of the evidence, the synthetic trials
  alone and the trace alone. Leave unknown and
  ambiguous kinds alone. This is empirical.
  Check against every actual proposed result
  in a separate diagnostic before trusting a
  timing. Check actual decision changes too.
* Keep ordinary prices, attempts, ties, input
  order and calls that can serve an inverse.
  When an integer pair is requested both
  kinds may be needed. Compare charging and
  remembering a group with remembering each
  proposal separately. Include an unchanged
  build and the public solver. Disable extra
  instrumentation for timings. Freeze any
  exceptions before measuring. No filtering
  based on the grades.
* On training tune use the ordinary one-pass
  PCG model and 100k attempts. Inspect what
  fraction of attempts can go in a group, how
  many never run, VM executions, proposed
  outputs, attempt counts, decisions, grades,
  solver CPU, whole deployment CPU and elapsed.
  Rotate orders. Prefer the combined evidence.
  Charge the marginal cost of learning separately.
  No dev or locked test. If at least 10% of
  attempts never run with no decision changes
  and at least 5% median solver CPU saved against
  both unmodified controls, try a version with
  checked result types, including practice and
  the full cost. Otherwise inspect how often
  the deferred work came due. Evidence prefix
  `d28iv` under `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## Charging for proposals before executing them saves work

![Postponing groups of calls](../reports/learning-value-20261221/waiting-to-expand-a-group.png)

**The delay worked. Grouping added little.**
With both kinds of evidence, 15.59% of attempts
waited. Only 19.70% of those came due. The rest
never ran. Grouping removed 88.60% of the pending
entries for those calls, yet saved little over
individual delays. Every schedule gave the same
programs and 74.91% solved on training tune.
The 5% solver CPU target missed against the
unchanged copy at 4.91%.

| Type evidence and schedule | Never ran | VM executions saved | Solver CPU saved | Deployment CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Verified practice | 13.14% | 4.35% | 7.08% | 4.53% | 2.37% |
| Synthetic calls | 12.51% | 4.24% | 3.83% | 2.21% | 1.31% |
| Both, individual | 12.52% | 4.25% | 5.09% | 3.39% | 2.79% |
| Both, grouped | 12.52% | 4.25% | 5.61% | 3.03% | 2.08% |

* Savings against the public solver. The
  changed build with the delay off used
  1.11% more solver CPU. Median fresh
  timings with cached builds. The deployment
  includes grading. Charged once, marginal
  estimation on loaded examples including
  a cold probe in the learner left grouped
  deployment with 1.86% less CPU and 9.44%
  more elapsed. No training charge here.
  Used the monotonic wrapper for elapsed.
  The system time utility reported implausible
  wall times on some cells.
* **The inference can be wrong.** On the
  ordinary calls before changing the schedule,
  types from practice alone disagreed on
  0.017% of checked results. They changed
  the attempts or join attempts on 0.34%
  of problems. The combined evidence
  disagreed on 0.004%, from reading a fourth
  or fifth item. The probe panel included
  nested lists too short to expose those
  cases. Combined evidence preserved every
  decision and attempt count on this run.
  Independent regrading passed. No general
  soundness claim. Keep the ordinary schedule.
* Registration `2c4be075`. See `d28iv-frozen.json`,
  `d28iv-diag.json`, `d28iv-results.json`,
  `launch/d28ivtypes.py`, `launch/d28ivdefer.hpp`,
  `launch/d28ivcreate.py`, `launch/d28ivprime.py`,
  `launch/d28iventry.py`, `launch/d28ivcell.sh`
  and `launch/d28ivgrid.py`. 2026-12-29 Pacific.

## Before learning what to delay before practice

[Following each memoized call](traced-preserving-distinctions.md#a-conflict-delays-many-attempts-and-few-executions)
suggests that in a learner's first search
much more work is unnecessary. Could the
solver teach itself when to delay a whole
group of operations without solving any
tasks first?

* Use the same individual and grouped delay
  builds. Infer result kinds from a short
  synthetic panel only, once per process
  before forking. Include longer nested
  lists and mixed values, given the earlier
  type errors. No learned program, earlier
  requests or names in the prediction.
  Check successes on a second input panel
  and against actual calls without scheduling.
  Log all disagreements and keep unknowns
  eager. No general safety claim.
* Use the ordinary verified practice job
  on non-tune training at 100k, with
  selective verification. Measure avoided
  attempts, residual VM executions, grades,
  program, action and attempt identity.
  Refit prices, check the library and compare
  the resulting training tune deployment.
* Compare to stock, an unmodified private
  build, and disabling the schedule in the
  experimental build. Charge learning the
  types in every timed practice process
  that uses them. Rotate repeated timings
  on warm builds in fresh processes. Expect
  grouped delay to save 5% on both median
  practice clocks compared to stock and
  the unmodified build, with unchanged
  submissions, grades, model and search
  attempts. If so, test reinvesting the
  savings on excluded sources before dev.
  If grouping fails but individual delay
  meets both thresholds, try that schedule.
  No dev or locked test here. Prefix
  `d28ks`. 2026-12-29 Pacific.
