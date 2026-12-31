# Can search learn which computations to make cheaper?

## Before locating expensive operations

[Compiling simple sequences](traced-optimizing-inventions.md#straight-line-calls-account-for-little-of-the-job)
had little opportunity. Most interpreter
time was in **programs that contain control
flow**. That category included almost every
complex computation. Can cheap measurements
during practice identify a small, transferable
set of targets for specialization? Compare
with picking frequent actions or just the
longest definitions. This draws on [tracing
interpreters](https://doi.org/10.1145/1565824.1565827).
The first test measures opportunity only.

* Use the fixed-price 100k practice searches
  on training outside tune. Record execution
  counts and fuel on each miss in the outer
  cache. Include failures and credit each
  operation for its nested calls. Do not use
  grades. Freeze the top 10% and 5% of the
  primitive menu, rounded up, by aggregate
  fuel, miss count, definition length and
  sampled time. Use original order for ties.
  Fuel includes work debited on internal
  cache hits.
* Use those rankings on training tune, with
  the existing one-pass learner and its new
  functions at 100k. Give those new functions
  their actual share of measured cost. They
  cannot be selected retrospectively. Compare
  with the best selection on the same profile
  as an optimistic reference. Profile the
  whole call after an outer cache miss up to
  the point of inserting the result. Sample
  using a seeded stream per question and
  subtract a neighboring empty thread-clock
  interval, randomizing the order. Break
  out failures and calls using all fuel.
* Check search paths, logical work and grades
  against ordinary runs. Use uninstrumented
  job CPU including grading as denominator.
  Repeat the transfer estimate with different
  sampler seeds. Expect the top 10% by fuel
  to cover at least 20% of whole deployment
  CPU, beating frequency by at least five
  percentage points of whole CPU. Test a
  general transformation if the opportunity
  is that large. A later live comparison
  would have to include observation, training
  and installation costs. No dev or locked
  test. Prefix `d28io` under
  `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.

## The expensive operations change after practice

![Time inside expensive operations](../reports/learning-value-20261221/which-calls-take-time.png)

**Skip specialization by operation name.**
Ranking by fuel on practice beat counting
misses by 7.66 percentage points of median
deployment CPU for the top 10%. It reached only 12.91%,
short of 20%. Even ranking by time in practice
reached just 16.65%. The leader changed from
generating a range to computing a power.

| Selection | Top 5% | Top 10% |
|---|---:|---:|
| Cache misses | 2.02% | 5.25% |
| Body length | 2.80% | 8.55% |
| Fuel | 8.90% | 12.91% |
| Sampled time | 9.81% | 16.65% |
| Same timing, originals only | 16.89% | 23.49% |
| Same timing, allow new functions | 16.89% | 24.42% |

* Each cell is the median over sampler seeds.
  For the top 10% by practice fuel, estimates
  ranged from 12.54% to 13.21%. Choosing from
  the deployment observations themselves is
  optimistic. New functions accounted for
  8.31% of CPU. All operations together took
  45.21%, including 6.68% of total CPU on
  failed calls and 1.64% using all the fuel.
  Those last categories can overlap.
* Clocked 3.125% of misses in expectation.
  Profiling added 6.76% CPU in the median.
  The numerator uses sampled thread time
  including the effects of instrumentation.
  The denominator uses ordinary job CPU.
  On practice alone the top 10% by fuel
  accounted for 35.58% of the **instrumented**
  job. This suggests changing how the solver
  explores during practice.
* The profiled practice reproduced the
  previous decisions and counters exactly.
  New deployments and independent regrading
  agreed throughout at 74.91% on training
  tune. Registration `ffe9d7c5`. See
  `d28io-frozen.json`, `d28io-results.json`,
  `launch/d28iogrid.py`, `launch/d28ioentry.py`,
  `launch/d28iocreate.py`, `launch/d28ioprofile.hpp`
  and `launch/d28iocell.sh`. 2026-12-29 Pacific.

## Before looking for repeated work inside the operations

A range, an aggregate and an invented
function might all use the same loop body.
If the useful unit of learning is the **inner
program**, specializing on the outer operation
name can understate how much of deployment the
learner can speed up. Focus on a very simple
generalization. Keep the instructions in a
loop and erase the values bound by its caller.
Count one occurrence of an outermost loop
including its whole execution, even if it
contains another loop. Separate map, filter
and fold. Compare two forms of identity.

* Group by all instructions in the body,
  identifying non-code arguments by kind.
  Treat a nested list as an argument. For a
  finer view distinguish the literal values
  of small integers and expand nested lists
  to bounded depth. Use a deterministic key.
  Check the observed keys for collisions.
* Use the previous 100k training procedure
  and learned policy. Measure loop time on
  an independent sample of loop entries,
  including failures. Subtract a neighboring
  empty interval in randomized order. Measure
  ordinary total CPU separately. Verify the
  original search decisions, work and grades.
  The estimates include the effects of profiling
  on inner execution. This is only a measure
  of opportunity.
* Freeze the leading 16 keys of each kind of
  grouping in practice, by time, entry count
  or fuel consumed. Also report coverage for
  the leading four. Compare on training tune
  with the share of ordinary CPU inside all
  loops, the share in the same number of outer
  operations selected by time in practice
  (from the [earlier profile](#the-expensive-operations-change-after-practice))
  and the best selection in hindsight. Repeat
  with new profiling seeds. Check the share of
  time in loops from the invented operations.
* Expect better transfer by body than by outer
  name. Consider an implementation if the median
  share available to the 16 most expensive keys
  exceeds 15% of ordinary deployment CPU and
  beats the outer name control. If the keys
  cover less, distinguish fragmented identities
  from little time in the loops at all. If all
  loops together reach 15%, consider a change
  common to every iteration. No dev or test.
  Prefix `d28tg`, 2026-12-30 Pacific.
