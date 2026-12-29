# How much space should the next search reserve?

## Before measuring the cost of growing memory

**Can a learner optimize its own data structures
from past searches without predicting the problem
or the program?** A short search needs a small
table. A long one can repeat the cost of building
that same table several times as it grows. We
can recognize a long run after it starts. Learn
how much growth to expect given that the table
is full **now**.

This is an [online decision with a prediction](https://papers.neurips.cc/paper/8174-improving-online-algorithms-via-ml-predictions.pdf).
[Contiguous tables](traced-fragment-search.md#compact-search-tables-on-tune)
already reduce the cost of releasing the state.
[Sharing values across requests](traced-selective-reuse.md#shared-value-identities-recover-calls-more-easily-than-time)
saved fewer calls than hoped. Here every request
forgets all actual keys, values and programs.
Carry only observations about required space.

* Instrument the append-only hash indexes for
  integer and list identities, computed transitions,
  completed columns and backward refinements. On
  training tune deploy the same 100k practice PCG
  model at 100k and 400k attempts in fresh workers.
  Check every old answer, attempt and execution,
  including a disabled build. Time growth separately
  with a monotonic clock, check the cost of an empty
  measurement and report peak memory. Use the
  measurements as a diagnostic only.
* Replay on these traces in input order, distributing
  requests round-robin over the usual workers. Start
  a separate history for each worker and table role.
  After a completed job add its final required size
  to a histogram. At each capacity boundary estimate
  the cost of jumping ahead by a factor of 2, 4, 8
  or 16 and reverting to doubling afterward. Include
  only histories that also reached the boundary.
  Pick the lowest cost, breaking ties in favor of
  less space. Allow a jump at initial allocation
  with the same alternatives relative to the initial
  size. Also test pooling the histories across roles,
  fixed jumps at each growth and knowing the final
  size in advance. Retain the original load bound.
* Cost here is slots initialized plus four times
  entries migrated. Report both components and
  sensitivity at unit migration cost. Report the
  change in peak simultaneous table space and total
  final sizes. Demand above a forecast always
  falls back to real growth. No change in answers
  or search limits is permissible.
* Try live deployment only if growth accounts for
  at least 5% of summed search time at either limit
  and the role-specific learner reduces estimated
  work by 20% there without more than doubling peak
  table space. Compare against simple policies before
  crediting learning. Keep ordinary verification and
  charging, one timed cell at a time. No dev or test.
  Evidence under `checkpoints/learning-value-20261221/`
  with prefix `d28dt`. 2026-12-29 Pacific.
