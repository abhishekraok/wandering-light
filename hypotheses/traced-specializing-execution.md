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

## Loop bodies predict more of the next job than operation names

![Coverage of deployment time by targets selected during practice](../reports/learning-value-20261221/which-loops-survive-learning.png)

**The leading 16 loop bodies in practice
accounted for 28.87% of deployment CPU.**
Choosing by operation name gave 15.28%.
Even the leading four bodies captured 15.83%.
Try compiling reusable loop bodies. These
percentages measure where time goes. Removing
the entire cost of the loop is unrealistic.

| Time covered on training tune | Leading four | Leading 16 |
|---|---:|---:|
| Outer operations by time | 5.47% | 15.28% |
| Detailed loop bodies by time | 11.60% | 23.57% |
| Abstract bodies by entry count | 15.59% | 22.62% |
| Abstract bodies by fuel | 15.83% | 26.60% |
| Abstract bodies by time | 15.83% | 28.87% |
| Abstract bodies in hindsight | 16.78% | 29.59% |

* Count a loop at its outermost call, including
  nested execution. Folds that carry a previous
  value took an estimated 23.54% of CPU, maps
  8.96%, filters 3.86%. Together they reached
  36.45%, including 5.39% from invented functions.
  Medians over sampling seeds need not add.
* Exact keys keep the loop kind and the ordered
  instructions. Abstract keys retain the types
  of bound values and hide nested quotations.
  Detailed keys reveal lists through depth three,
  booleans and integers from −8 through 8. Checked
  totals and unique coarsening. The most expensive
  abstract fold passes part of its state through
  a program and then chooses between two branches.
* Sampled thread CPU on 3.125% of entries in
  expectation, with an adjacent empty interval.
  The profiling job used 11.79% more CPU in the
  median. The denominator uses separate ordinary
  jobs. The outer control reuses the earlier
  profiler with its own ordinary jobs. Confirmed
  identical submissions, work and grades across
  both studies. Both used the same 100k one-pass
  policy. Registration `70824315`, 2026-12-30
  Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28tg-frozen.json`, `d28tg-measured.json`,
`d28tg-results.json`, `d28tg.log` and under
`launch/` see `d28tggrid.py`, `d28tgscore.py`,
`d28tgcreate.py`, `d28tgprofile.hpp`,
`d28tgentry.py` and `d28tgcell.sh`.

## Before turning recurrent computations into straight line code

Use the [cost profile](#loop-bodies-predict-more-of-the-next-job-than-operation-names)
to choose what to translate. A loop body can
use stack instructions to describe an ordinary
computation on local values. Symbolically trace
that stack. Emit instructions for the actual
work, with local variables for the data and a
branch for each supported conditional. This is
a form of partial evaluation. A compiler needs
the body but can serve different enclosing
programs, operands and learned functions.

* Take literal quotations passed to fold, map
  and filter in the original lifted menu. Try the
  leading 16 abstract keys by practice time, a
  smaller version with the leading four, and all
  supported literal bodies. No extensions chosen
  from tune. Keep exact syntax checks. Handle
  unsupported bodies and dynamic quotations with
  the original interpreter. Permit nested loops
  to use it too. Retain the existing call cache.
* Test on fresh cases with little fuel, deep
  calls, failures and extreme values. Have a
  separate audit build re-execute accelerated
  calls, checking results, failures and remaining
  fuel. Compare the complete search submissions,
  counters and grades against stock. Measure
  the share of execution fuel reaching translated
  bodies on misses, and its distribution across
  old and invented actions.
* Measure 100k on the same training tune with
  the frozen learner. Rotate fresh processes for
  ordinary, the two selections and all supported
  code. Also try a disabled control for the
  integration cost. Check 400k if median whole
  deployment CPU falls at least 4% for a method
  with exact checks. Require 5% median savings
  in CPU and elapsed with savings in each order
  at either limit to take it further. Prefer the
  all-body version if within 2% on both clocks
  because it needs no profile. Compare preparation
  and native compilation costs separately. Warm
  deployment excludes practice, profiling and
  compilation. A new job would need to account
  for those before claiming more solves.
* Only training data. No grade feedback for code
  generation. Leave the public engine alone.
  Prefix `d28th`, 2026-12-30 Pacific.

## Translating every supported loop saves time without profiling

![Warm search and deployment costs with equally charged operations](../reports/learning-value-20261221/faster-execution-inside-loops.png)

**Try translating every supported literal body.**
At 100k this saved 8.01% CPU and 6.52% elapsed
for a whole warm deployment. At 400k the
savings rose to 10.94% and 9.01%. Every order
saved on both clocks. The selection learned
from practice was slightly faster, within
one percentage point on both clocks.

| Which bodies | 100k CPU saved | 100k elapsed saved | 400k CPU saved | 400k elapsed saved |
|---|---:|---:|---:|---:|
| Disabled in translated build | 0.71% | 1.56% | 2.58% | 2.00% |
| First four groups by time | 5.31% | 4.25% | 7.92% | 6.31% |
| First 16 groups by time | 8.42% | 7.11% | 10.99% | 9.80% |
| All supported bodies | 8.01% | 6.52% | 10.94% | 9.01% |

* Each translated procedure receives just
  its arguments, remaining fuel and execution
  context. Instructions that only move values
  become changes in which variable to read.
  Branches can compute different values for
  a shared variable. Older operations and new
  inventions can use the same procedure.
* All bodies together handled 23.92% of fuel
  at 100k and 23.78% at 400k inside translated
  calls on cache misses. Inventions accounted
  for 19.45% and 21.06% of this work. Replayed
  the accelerated calls against interpretation
  including failures and fuel. Also checked
  extreme arguments, short fuel and depth.
  Search work, programs and grades agreed
  throughout at 74.91% and 76.63% solved.
* These are median changes vs stock on training
  tune. The small difference with acceleration
  disabled cautions against attributing all of
  the savings to faster calls. Generation took
  0.04 s. Compilation took 15.30 s vs 4.66 s.
  These charges and practice are **outside**
  the comparison. Registration `c355b862`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28th-build.json`, `d28th-results.json`,
`d28th.log`, `d28thgrid.log` and under
`launch/` see `d28thbuild.py`, `d28thgrid.py`,
`d28thcreate.py`, `d28thlower.py`,
`d28thcode.hpp`, `d28thcheck.cpp`,
`d28thcell.sh` and `d28thentry.py`.

## Before giving the faster interpreter a full job

**Does the time saved in practice and search
buy any correct programs?** Use all supported
literal bodies, so no selection or compilation
depends on an observed training or evaluation
question. Generate from the original menu,
discard even the unused rankings, and build
once. Check build cost against stock separately.

* On excluded training sources repeat the
  [combined procedure](traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves)
  at 225k on both engines. Use the public
  options for verification in practice, PCG,
  96 functions, early prediction, 10% indexed
  reserve and a final formula. Verify source
  exclusions, prices, choices, work and grades.
  Practice and fit afresh in every rotation.
  Require agreement at 225k. Also run fixed
  search without practice on the faster engine
  with the same reserve and formula.
* Pay for the full job including practice,
  fitting, deployment and grading. Sum across
  folds then take medians in rotated orders
  with fresh processes. Match the ordinary
  **combined** 225k bill on both clocks.
  Report each order as well. The primary
  comparison uses warm builds, just as the
  reference does. Also charge each engine one
  generation and build per complete set of
  folds. Estimate the repetitions needed to
  repay an extra build at 225k.
* Start at 300k learned or 700k fixed,
  moving by 50k or 100k respectively up
  to the first miss or down to the first
  affordable point. Include the translated
  225k measurement when choosing. Below
  100k halve, above 1M double. Choose the
  largest covered limit per procedure by
  measured costs alone before scoring.
  Independently grade the submitted programs.
* Expect at least 5% less CPU and elapsed
  at 225k. Pair 95% intervals by generating
  program. Take it to reused dev if it saves
  at least 5% on both clocks and in every
  order at the same limit, or reinvestment
  raises solves by at least 0.25 points with
  a positive lower bound and positive change
  at 4+ with at most a point more wrong.
  Report the difference from longer fixed
  search on the common engine separately.
  No locked test. Prefix `d28ti`, 2026-12-30
  Pacific.
