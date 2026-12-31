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

## Faster loops save a tenth of the full job at the original limit

![Solve rates and cost at the limits selected by time alone](../reports/learning-value-20261221/spending-the-loop-savings.png)

**Keep the original search limit and save the
time.** On excluded training sources, translating
all supported loop bodies saved 12.41% CPU
and 10.45% elapsed with identical programs
and 77.35% solved. Spending the savings on
more search gave 77.40%, up 0.05 percentage
points [−0.15, +0.29]. Wrong answers rose
0.29 points [0.05, 0.58].

| Job | Limit | Solved | At 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Original learner | 225k | 77.35% | 64.89% | 18.36% | reference | reference |
| Same job translated | 225k | 77.35% | 64.89% | 18.36% | 12.41% | 10.45% |
| Translate and search longer | 300k | 77.40% | 64.89% | 18.66% | 4.28% | 3.24% |
| Fixed search translated | 500k | 74.91% | 58.43% | 20.60% | 6.55% | 19.04% |

* **Learning helped on the common engine.**
  At the chosen limits the gain over fixed
  search was 2.48 points [1.16, 3.84] overall
  and 6.46 [3.92, 9.09] at 4+, with 1.95
  points fewer wrong overall [0.64, 3.28].
  Under the same ceiling the 300k learner
  used 2.42% more CPU and 19.51% more elapsed
  than fixed 500k. As a sensitivity check,
  the fixed 700k job exceeded both original
  clocks and solved 75.40%.
* The smallest saving in any order at 225k
  was 12.30% CPU and 10.45% elapsed. At
  350k the learner exceeded median CPU by
  0.06% and elapsed by 0.50%. Fixed 600k
  exceeded CPU by 5.85%. Chose limits by
  cost alone, including practice, fitting,
  deployment and grading with warm builds.
* **Cold start changes the decision.** With
  one build per job the same 225k search saved
  6.96% CPU but took 20.84% longer. At 300k
  CPU and elapsed rose 0.98% and 27.14%.
  The extra 10.63 s of compilation is repaid
  in elapsed time after four equivalent 225k
  jobs at the observed medians.
* Verified practice paths, fitted arrays,
  early decisions, limits and source exclusions.
  Replayed grades independently and checked
  repeated programs and work. Paired 95%
  intervals resample generating programs.
  Training only. Registration `a9357d70`,
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28ti-build.json`, `d28ti-training.json`,
`d28ti-frozen.json`, `d28ti-results.json`,
`d28ti.log`, `d28tiscore.log` and the fold
audits starting with `audit-d28ti-train-0.json`.
Under `launch/` see `d28tigrid.py`,
`d28tiscore.py`, `d28tibuild.py`, `d28tilower.py`,
`d28ticreate.py`, `d28thcode.hpp`,
`d28tientry.py` and `d28ticell.sh`.

## Before spending the savings on reused dev

Freeze the compiler and solver. Use all
supported bodies from the original menu
regardless of the practice profile. Compare
with the [short combined procedure](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
at its original 175k on `stack_pbe_traced_v1`
dev. The question is whether the full job
gets cheaper, and what else the learner can
solve for that same budget.

* Fit on all non-tune training with type probes,
  verified early answers, 96 learned functions
  and PCG. Compare early prediction, a 10%
  indexed reserve and the final formula with
  identical options and code before translation.
  Separately use the translated engine without
  learning or early exits, keeping the reserve
  and formula.
* Give both the simultaneous reference and the
  tighter of current and earlier 175k public
  timings from `d28mj`. Include practice,
  fitting, deployment and grading. Primary
  comparison is against the simultaneous
  reference with warm builds. Show each rotation
  and also add one build per complete procedure
  using the generation and compilation times
  from the previous study.
* Include 175k translated. Start the additional
  trials at 225k translated and 450k fixed.
  Move in steps of 25k or 50k respectively,
  down until both clocks fit in every order
  against the tighter bill and up until one
  clock exceeds the median simultaneous bill.
  Below 50k halve, at 1M or more double.
  Determine the highest limit covered on each
  comparison from costs alone and freeze before
  opening results. No tuning by grades.
* Expect at least 5% lower median CPU and
  elapsed in the identical search. Verify
  practice, model, decisions, programs,
  counters, repeated runs and independent
  regrades. Compare wrong answers and 4+
  solves at the chosen limits, with 95%
  intervals paired by generating program.
  Require a positive lower bound, improvement
  at 4+ and no more than one point added
  wrong for a new claim of better solving
  at the old budget. Keep the original
  answers otherwise. This is reused dev.
  The locked test stays closed. Prefix
  `d28tk`, 2026-12-30 Pacific.

## Before translating loop bodies during search

Could an interpreter learn when to translate
a running program without generating native
code? Static compilation required a known menu
and a comparatively expensive build. The next
approach can also follow a loop that a program
constructs from its inputs. This borrows from
[stack to register translation](https://www.usenix.org/legacy/events/vee05/full_papers/p153-yunhe.pdf)
and [self-optimizing interpreters](https://lafo.ssw.uni-linz.ac.at/pub/papers/2012_SPLASH_Truffle.pdf).

* Observe calls to an inner program that miss
  the existing result cache. Record usage by
  exact program and arity within one search.
  After repeated work, symbolically execute the
  movement of values once. Retain instructions
  for the actual calculations and branches,
  identifying inputs by register. Cache the
  translation separately from computed results.
  Never specialize on observed outputs. Fall
  back on ambiguity or overflow of the internal
  representation.
* Compare translating immediately, after four
  or 16 misses, a version that learns based
  on 64 units of accumulated execution fuel,
  and leaving translation off. Measure missed opportunities
  from the threshold and failures of translation.
  Keep the direct native compilation and original
  engine as controls. No time spent generating
  a new native function in response to a program.
* Use the same 100k policy and training tune.
  Keep the fuel charges, work and programs.
  Cross-check results, errors, low fuel and
  nesting at the call level, and independently
  verify the complete searches. Measure total
  CPU, monotonic elapsed and search CPU in
  rotated fresh processes with warm builds.
  Measure cold build cost separately. Repeat
  at 400k if median deployment CPU falls by
  at least 4% at 100k.
* Look for 5% median savings on both clocks
  at either limit, savings in every order,
  and a build under twice the original time.
  Prefer the simplest qualifying policy
  within 2% of the best on both clocks.
  Look for a 2% advantage over immediate and
  disabled to claim a gain from adaptation.
  No test or dev. Prefix `d28tj`, 2026-12-30
  Pacific.

## On reused dev the faster learner keeps the same successes

![Timing and paired gains on the reused dev questions](../reports/learning-value-20261221/faster-loops-on-traced-dev.png)

**Keep 175k and reuse the build.** The
translated engine gave exactly the same
programs and 67.83% solved with 13.86%
less CPU and 11.73% less elapsed. Reinvesting
in search reached 68.00%, a gain of 0.17
points [0.00, 0.53] with the lower bound
at zero. Wrong answers rose by 0.50 points
[−0.17, 1.26]. At 4+ the solve gain was 0.33
[0.00, 1.12].

| Reused dev | Solved | At 4+ | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Original 175k | 67.83% | 43.67% | 20.67% | reference | reference |
| Same search translated | 67.83% | 43.67% | 20.67% | 13.86% | 11.73% |
| Learner translated 250k | **68.00%** | **44.00%** | 21.17% | 2.72% | 2.43% |
| Fixed translated 450k | 65.67% | 41.00% | 23.67% | 0.30% | 14.62% |
| Fixed translated 400k | 65.83% | 41.33% | 23.50% | 9.68% | 22.52% |

* Against longer fixed search at the median
  ceiling, the 250k learner gained 2.33 points
  [0.16, 4.62] and reduced wrong answers by
  2.50 [0.17, 4.81]. The 4+ gain was 3.00
  [−0.73, 7.09]. With **every** order required
  to fit, fixed search fell to 400k and the
  advantage narrowed to 2.17 [0.00, 4.47].
  These comparisons include fresh practice,
  fitting, deployment and grading. Both
  procedures use the reserve and final formula.
  Only the learner uses early exits.
* Selected limits by costs alone. The tighter
  historical comparison gave the same choices.
  At 175k the least savings in any order against
  that tighter comparison were 12.09% CPU and
  10.66% elapsed. At 250k they were 0.70% and
  1.26%. The 275k job exceeded both median
  clocks and fixed 500k exceeded median CPU.
* Reusing a build matters. Adding one build
  per procedure as above makes the identical
  175k search save 3.26% CPU but take 44.93%
  longer. The extra build cost pays back after
  six equivalent jobs at the observed medians.
* Verified practice hashes, fitted parameters,
  deployment decisions, program and work
  equality against the prior public 175k run,
  source separation and independent regrades.
  The first audit expected a training-only key
  on dev. Corrected it to require absence. No
  selection or search changed. Paired 95%
  intervals by generating program on reused
  dev. Locked test closed. Registered in
  `7fd83229`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28tk-training.json`, `d28tk-frozen.json`,
`d28tk-results.json`, `d28tk.log`, `d28tkscore.log`,
`d28tkverify.log`, `audit-d28tk-practice-0.json`,
`audit-d28tk-deployment-0.json` and the other
rotations. Under `launch/` see `d28tkgrid.py`,
`d28tkscore.py`, `d28tkverify.py`, `d28tigrid.py`
and the compiler sources listed above.

## Translating exact programs at runtime saves little

![Translation cost and fuel coverage by trigger rule](../reports/learning-value-20261221/translating-loops-during-search.png)

**The highest median job CPU saving was
1.01% with the rule that accumulated fuel.**
It saved 0.94% elapsed and 3.85% of search
CPU. No trigger policy beat immediate
translation by 2% on both job clocks or
saved in every order. Stop before the 400k
comparison. The earlier native compiler saved
7.43% job CPU and 5.63% elapsed in this run.

* Translating immediately covered 6.52%
  of the charged fuel in the whole search.
  It passed over 28.34% at the table or depth
  limit. With a trigger at 64 fuel spent on
  misses, 7.34% ran through the new code,
  3.79% waited for translation and 23.73%
  fell back at capacity or depth. The table
  can keep 128 translations per search.
  Delaying by four or 16 misses covered
  6.58% either way.
* A cold build of the register interpreter
  took 4.77 s vs 4.47 s for stock. This is
  much less than the previous 15.12 s
  including generation for native code.
  The reported deployment timings are warm
  and include grading. Practice excluded.
* Programs, work and independent grades
  agreed at 74.91% on training tune at 100k.
  Checked results and remaining fuel against
  interpretation including low fuel, deep
  and failing calls. Medians across rotated
  orders. Registered in `7fd83229`,
  2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28tj-build.json`, `d28tj-results.json`,
`d28tj.log`, `d28tjgrid.log` and
`audit-d28tj0k100000.json`. Under `launch/`
see `d28tjbuild.py`, `d28tjcreate.py`,
`d28tjcode.hpp`, `d28tjcheck.cpp`,
`d28tjgrid.py`, `d28tjentry.py` and
`d28tjcell.sh`.

## Before separating code from captured data

A closure that captures a new integer for
every call is a poor key for a compiler.
The **rest of its program** can be identical.
Use the same translation for all its values.
This is separate from the result cache, which
must still check the complete program.

* Keep the register interpreter above. Use
  the end of the prepared arena as a hint
  about which programs came with the menu.
  Try only translating those programs.
  Next allow a new program starting with data
  and ending with an existing program. Pass
  the data as an extra input to the translation.
  Decline when that input needs to be known
  while translating. Keep arity and the
  presence of a capture in the key.
* Compare the same space and immediate
  translation for exact keys, prepared keys
  alone and keys that share across data. Also
  check a larger table for exact and shared
  keys. Preserve the ordinary and ahead of time
  controls. Distinguish work missed because of
  capacity, deliberately skipped programs
  and unsupported translations, and count work
  done by shared procedures.
* Predict a gain of at least ten percentage
  points of fuel coverage at the same capacity
  over exact keys. Seek 3% lower search CPU
  than just allowing prepared programs.
  Check extreme data, changing captures, errors,
  depth and fuel by differential execution.
  Keep the comparison and thresholds above
  for speed vs the ordinary engine. Stop
  pursuing the register interpreter if none
  clear the speed and build rule. Training
  tune only. Prefix `d28tn`, 2026-12-30 Pacific.

## Sharing code across captured values repays translation

![Costs and coverage when the same loop uses different inputs](../reports/learning-value-20261221/sharing-code-across-captured-inputs.png)

**Pass captured data as an input.** With a
small translation cache this saved 10.69%
of deployment CPU and 8.42% elapsed at
100k. At 400k the savings were 10.44%
and 8.63%. Every rotation saved on both
clocks. Building the interpreter took 4.74 s
vs 4.48 s for stock, well below the earlier
15.12 s for a native build.

| Cache key | 100k fuel translated | 400k fuel translated | 100k CPU saved | 400k CPU saved |
|---|---:|---:|---:|---:|
| Exact program | 5.77% | 2.50% | 0.94% | −0.03% |
| Prepared programs only | 23.29% | 23.04% | 8.59% | 8.50% |
| Prepared or captured input | 29.10% | 28.21% | 10.69% | 10.44% |
| Exact with larger cache | 27.03% | 17.53% | 8.08% | 5.86% |
| Share with larger cache | **31.68%** | **31.33%** | **11.39%** | **11.81%** |

* **Most of the speedup comes from avoiding
  translations of transient data.** Skipping
  new closures entirely already helped.
  Translating the rest of the program with
  the newly captured value in a register
  reduced search CPU a further 4.33% and
  3.58% respectively. At 100k the larger
  cache also translated 7.75% of all fuel
  through this extra register.
* Use the smaller cache for the next check.
  Increasing capacity eightfold bought at
  most 1.56% CPU and 0.52% elapsed vs that
  choice. The small version stayed within
  1.70% on both clocks of the native build.
  The exact control uses the same new hash
  layout as the other runtime variations.
  Capacity misses cost it 29.09% of fuel
  at 100k and 31.86% at 400k.
* Warm, training tune only. Includes grading
  but excludes practice. Results and work
  agreed on every search at 74.91% and
  76.63% solved. Regraded and checked fuel,
  depth, errors and changing captured values
  against direct execution. Registration
  `c9b2ef71`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/`
see `d28tn-build.json`, `d28tn-results.json`,
`d28tn.log`, `d28tngrid.log`,
`audit-d28tn0k100000.json` and
`audit-d28tn0k400000.json`. Under `launch/`
see `d28tnbuild.py`, `d28tncreate.py`,
`d28tncode.hpp`, `d28tncheck.cpp`,
`d28tngrid.py`, `d28tnentry.py` and
`d28tncell.sh`.

## Before making translation available in the public solver

* Offer runtime translation as an option in
  the fragment solver. Leave the ordinary
  interpreter and result cache available
  independently. Keep the smaller table,
  share the VM's arithmetic and use one
  translation per program, arity and presence
  of a captured argument. Check depth, fuel,
  integer extremes, branch joins, changing
  captured values, nesting and unsupported
  instructions. Include live search tests
  with and without the result cache.
* Check the public build against the research
  implementation on training tune with the
  same 100k policy and attempt limit. Require
  the same work, submissions and independent
  grades as stock. Compare the original build
  from before the new option, ordinary
  execution with the public code, and the
  option enabled. Measure compilation times
  and compare warm CPU and elapsed medians
  in fresh rotated processes.
* For 5% median savings on both job clocks
  against both references and savings in
  every order against current stock, check
  the complete 175k learner on reused dev
  without any further limit selection.
  Repeat practice, fitting and deployment.
  Count grading and, separately, one build
  per job. Check that the frozen estimates
  and decisions from the old run still match.
  Compare both clock medians to simultaneous
  stock and the original job above. Expect
  at least 5% savings on both clocks from a
  warm build, and savings even with a cold
  build against simultaneous stock. Keep
  the locked test closed. Prefix `d28tp`,
  2026-12-30 Pacific.

## The public loop compiler saves time even after a build

![Matched answers on reused dev with and without compilation](../reports/learning-value-20261221/compiled-loops-in-the-public-solver.png)

**Add `--compile-loops` to both search
commands in the [short procedure](../docs/GUIDE.md#learn-when-to-accept-an-early-answer).**
At 175k on reused dev it recovered exactly
the same programs and **67.83%** solved,
including 43.67% at 4+. Wrong answers
remained at 20.67%. The complete job saved
16.17% CPU and 13.46% elapsed against the
original engine. Charging a search build to
both sides left savings of 15.06% and 8.13%.

| Reference | Warm CPU saved | Warm elapsed saved | CPU saved with build | Elapsed saved with build |
|---|---:|---:|---:|---:|
| Original in this run | 16.17% | 13.46% | 15.06% | 8.13% |
| Option disabled | 16.09% | 13.21% | 15.32% | 9.90% |
| Earlier original run | 19.09% | 16.32% | 17.89% | 10.48% |

* Fresh practice, fitting, search and
  grading in rotated order. Warm savings
  against the simultaneous original were
  at least 14.87% CPU and 12.71% elapsed
  in every rotation. The build estimate adds
  one separately measured compilation of
  the search engine to each median, holding
  the common probe build warm. It assumes
  reuse between practice and deployment.
  The public build took 4.90 s vs 4.48 s.
  Historical costs fluctuate. Prefer the
  simultaneous comparison.
* On training tune at 100k with the existing
  policy, warm deployment saved 11.56% CPU
  and 9.42% elapsed vs original, 11.03%
  and 8.93% vs disabled. The public code and
  research run agreed on programs, work and
  grades at 74.91% solved. The option works
  independently of result caching. The timing
  comparison keeps result caching enabled.
* Checked branches, changing arguments,
  arithmetic extremes, nesting, fuel and
  fallback in the [new tests](../tests/test_traced_fragment_lazy.py)
  and against ordinary calls in a differential
  build. Recomputed fitting and stopping.
  Checked all practice and dev paths against
  the earlier runs and replayed grading.
  The full-corpus fixture skipped in the
  worktree. Checked the training and dev
  manifests, digests and disjoint sources
  separately. Locked test closed. No new
  limit selection. Registration `4dc6a5ab`,
  implementation [e8db9db5](../experiments/traced_fragments/loops.hpp),
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tp-build.json`, `d28tp-results.json`,
`d28tp-full.json`, `d28tp-verified.json`,
`d28tp.log`, `d28tpgrid.log`, `d28tprepeat.log`,
`d28tpverify.log`, `audit-d28tp-order-0.json`,
`audit-d28tp-public-train-0.json`,
`audit-d28tp-public-dev-0.json` and the
other rotations. Under `launch/` see
`d28tpbuild.py`, `d28tpcreate.py`,
`d28tpcheck.cpp`, `d28tpgrid.py`,
`d28tprepeat.py`, `d28tpverify.py`,
`d28tpentry.py` and `d28tpcell.sh`.

## Before translating the calls that contain loops

The [straight-line screen](traced-optimizing-inventions.md#straight-line-calls-account-for-little-of-the-job)
left out every program with control flow.
After [translating loop bodies](#the-public-loop-compiler-saves-time-even-after-a-build),
the caller still makes and consumes stacks.
Can the same compiler remove that work, even
when the caller is a new function built from
successful practice? Treat the whole function
as an expression in its arguments. Compile
on first execution in a request. Fall back
on unsupported control flow. Keep the loop
compiler and the result caches in both arms.

* Test all ordinary and invented definitions
  on fresh inputs including short fuel,
  failed calls, empty lists and extreme integers.
  Compare results and fuel to the original VM
  with the inner compiler on and off. Do not
  count a fallback as a compiled call. Require
  exact agreement.
* Use the public combined procedure with
  compiled loops in both arms. Pay for 100k
  practice, fitting and 175k deployment on
  training tune in fresh processes, alternating
  order. Require the same trace, grades, fit
  and decisions as ordinary calls, including
  a recheck with the independent interpreter.
  Time warm builds. Separate the cost of a
  new build and measure coverage in an untimed
  diagnostic. Check that calls to the newly
  learned functions actually use translated
  code. Include the cost of translating during
  search in each timing.
* Expect 5% saved on both whole-job clocks
  in the median. Require at least this, savings
  in each order, and unchanged results before
  testing general use. A failure on practice
  and deployment together ends the test here.
  No dev or locked test. Prefix `d28uu`.
  2026-12-30 Pacific.

## Compiling callers narrowly misses on elapsed time

![Time saved after compiling whole functions](../reports/learning-value-20261221/translating-the-caller.png)

**Keep the public loop compiler.** Translating
the callers too saved 5.60% CPU and 4.73%
elapsed in the complete warm job. Elapsed
savings ranged from 2.50% to 5.76%. Charging
a fresh search build in each arm with the
verification probe warm reduced the median
savings to 4.66% CPU and 1.27% elapsed.

| Compared to compiling the loops | CPU saved | Elapsed saved |
|---|---:|---:|
| Practice | 6.40% | 5.58% |
| Practice and fitting | 6.35% | 5.15% |
| Deployment | 3.51% | 2.69% |

* Every observed outer cache miss in practice
  and in direct deployment without indexed
  fallback used translated code. This includes
  the newly invented operations. In a separate
  stress test 98.40% of calls used translation.
  All results and fuel charges agreed, including
  on failed calls and short fuel.
* The same verified practice generated the same
  functions, prices and stopping decisions.
  All submission traces matched and independent
  grades agreed. The solve rate on training tune
  was 77.32% overall and 69.03% at 4+, with
  17.87% wrong overall. No dev or locked test.
  Registered in `7676f63b`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28uu-build.json`, `d28uu-frozen.json`,
`d28uu-results.json`, `d28uu.log`, `d28uugrid.log`
and `d28uuscore.log`. Under `launch/`, see
`d28uucreate.py`, `d28uubuild.py`,
`d28uucheck.cpp`, `d28uuentry.py`, `d28uucell.sh`,
`d28uugrid.py` and `d28uuscore.py`.

## Before caching scalar identities inside the compiler

**Try a cheaper representation for repeated
results.** A compiled expression still looks
up the identity of every integer it creates.
An arithmetic loop can produce the same value
as a completely different operation. Test a
small front table that remembers the last
integer seen in each slot, learns without a
profile and discards everything at the next
request. Unlike [reuse across requests](traced-selective-reuse.md#executing-fewer-instructions-costs-more-cpu-2026-12-25-pacific)
this caches neither computations nor programs.

* Combine it with the [caller compiler](#compiling-callers-narrowly-misses-on-elapsed-time).
  Index by the low nine bits. Compare
  the stored integer before using its ID.
  On a miss consult the ordinary index and
  remember the result. Compare a table of
  the same size covering just the signed
  nine-bit interval, callers without a front
  table and the public loop compiler.
* Before timing, stress the tables on
  collisions, repetitions and signed limits.
  Require identical identities, arena size,
  answer and fuel charges on ordinary and
  invented definitions. Use the same public
  practice, fit, 175k training tune deployment,
  regrading and rotating warm timings as the
  caller study. Separate a one-time search
  build. Verify every decision, fit and grade.
* Expect at least 2% median whole-job CPU
  and elapsed savings for remembering recent
  values over callers alone. Require the same
  over the fixed interval to favor adaptation.
  Test further only with an incremental gain
  on both clocks, at least 5% median savings
  over the public compiler and improvement
  in each order over public. If the fixed
  interval also qualifies, keep it unless
  adaptation earns the difference. No dev
  or locked test. Prefix `d28vj`, 2026-12-30
  Pacific.

## Caching integer identities does not improve the compiler

![The cost of two tables for repeated integer values](../reports/learning-value-20261221/caching-arithmetic-results.png)

**Keep the public loop compiler.** Over
compiling whole functions alone, remembering
recent integers increased median job CPU
by 0.51% and elapsed by 1.00%. The fixed
range saved 0.07% CPU and increased elapsed
by 0.36%. Neither alternative qualified.

| Savings vs public | CPU | Elapsed | CPU with build | Elapsed with build |
|---|---:|---:|---:|---:|
| Compile whole functions | 6.01% | 4.52% | 5.41% | 2.66% |
| Also remember recent values | 5.53% | 3.56% | 4.98% | 1.99% |
| Also remember small signed values | 6.08% | 4.17% | 5.64% | 3.09% |

* Whole functions with either table still
  beat the public solver in every warm
  rotation but missed the 5% elapsed
  threshold. Adding the recent table
  increased elapsed time in every rotation
  against whole functions. The build column
  charges for a fresh search engine with
  the verification probe already available.
* All training decisions, fits, answers,
  grades and logical counters agreed. On
  training tune each solved 77.32% overall
  and 69.03% at 4+. The differential test
  matched on all results and fuel charges.
  Checked identities and storage growth in
  the arena under collisions and extremes.
  No dev or locked test. Registration
  `6a23c34f`, 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28vj-build.json`, `d28vj-frozen.json`,
`d28vj-results.json`, `d28vjgrid.log` and
`d28vjscore.log`. Under `launch/` see
`d28vjcreate.py`, `d28vjcheck.cpp`, `d28vjbuild.py`,
`d28vjentry.py`, `d28vjcell.sh`, `d28vjgrid.py`
and `d28vjscore.py`.
