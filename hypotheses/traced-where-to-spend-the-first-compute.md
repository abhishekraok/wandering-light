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

## Uncertain answers carry much of the benefit

![Incomplete answers in search](../reports/learning-value-20261221/passing-incomplete-answers.png)

**Only sending certain answers gave 18.27%
recovery.** Continuously passing all restrictions
gave 94.46% and used 61.48% fewer applications.
Freezing early restrictions for the rest of
search gave 34.91%. All learners received
identical early evidence and could use every
subsequent observation for final recognition.

* The lead of full feedback was 76.19
  percentage points over certain answers
  alone and 59.55 over freezing. In the order
  with no initially resolved names, passing
  only certain answers still ended at 0.00%.
  Frozen restrictions got 16.57%. Full updates
  reached 93.87%.
* Even allowing up to four choices in a
  message gave only 62.05% recovery overall.
  With up to eight, recovery reached 83.41%,
  but varied from 61.29% to 94.56% across
  orders. Sixteen covered most of the benefit
  here. This threshold depends on the candidate
  set, available work and length order. The
  learner always kept every possibility when
  a restriction was too broad to send.
* Replayed the proposal restrictions from
  the stored successful derivations and
  verified every true choice. The full and
  withheld controls reproduced all earlier
  decisions and execution counts. The shared
  budget covers attempted applications only.
  Registration `1cb5ad8c`. See
  `d28jy-results.json`, `launch/d28jylearn.py`,
  `launch/d28jyscore.py`, `d28jy.log` and
  `d28jyscore.log` in the same directory.
  2026-12-29 Pacific.

### Try it with Python functions

[Choices.observe_counts](../docs/GUIDE.md#learn-when-only-invocation-counts-are-available)
accepts a mapping of opaque names to counts.
Provide the arity of each candidate, leaving
open how many arguments were used at each
call. It shares the subset search and atomic
updates of the [profile learner](../experiments/shared_choices.py).
[Tests](../tests/test_shared_choices.py)
include an independent enumeration of short
trees with mixed arities and a check that
later evidence resolves a previously
ambiguous caller. The measurements above
used the native implementation.

## Before changing the language

Will partial answers let a learner recognize
ordinary Python functions more cheaply?
Test the same rule in the [typed-list
setting](search-learning-across-machines.md#transfer-at-the-middle-budget).
Calls are unary here. The learner knows how
to execute the candidates. It receives no
indication of which type of input an anonymous
identifier expects. A long vector of input
examples is available as one typed value.

* Replay successful search paths from the
  1,024-attempt solver in each discovery
  stream, using the original order. Replace
  names by a stable permutation and hide
  order, intermediate values and all type
  hints. Use only multi-call demonstrations
  from the first stream. Hold out starts by
  root across the streams. Test identification
  on all successful calls in the other stream
  at the excluded roots. Reveal only the input
  vector and the teacher's actual final output
  vector, including signs of zeros. Check the
  observed outputs against the task goals.
* Run [the Python learner](../experiments/shared_choices.py)
  in length order. Count every candidate
  application, including type rejections,
  against the common pool of 1k per eligible
  caller. Track calls that passed type checks
  separately. Keep the same 10% allowance
  schedule and uniform 1k or 10k local
  limits. Compare full feedback, only certain
  answers and holding all early evidence
  back from proposals. Compare on the original
  order and shuffle ties with seeds 894191
  and 894192. Include a check with single-call
  lessons and full feedback at uniform 1k. No changes to the limits after
  seeing results.
* Verify the recovery of known identities
  only once all choices are frozen. Check
  ambiguous menus against teacher functions.
  Seek 60% recovery of excluded calls with
  the 10% rule and a ten-point gain over
  certainty alone. If absolute coverage is
  low, distinguish names absent in practice
  from exhaustion and ambiguity. These are reused
  discovery streams with a different unit of
  computation. No dev, test or stack
  tuning. Prefix `d28jz`. 2026-12-29 Pacific.

## Early spending transfers to Python with a smaller role for ambiguity

![Early spending when learning Python functions](../reports/learning-value-20261221/partial-answers-on-python.png)

**On typed lists the early allowance
raised recovery from 92.39% to 95.86%
while using 57.29% fewer candidate
applications.** Calls that passed the type
check also fell 50.55%. CPU fell 44.34%
in these runs. Unlike the stack, the
learner could start at the small uniform
limit. All the functions here are unary.
A successful search gives an entire vector
of results on its input examples.

* Allowing only certain answers reached
  95.12%. The gain from passing ambiguous
  choices was just 0.74 points, missing the
  ten-point target. Partial choices did save
  25.83% of applications versus certain
  ones alone. The initial lessons already
  identified 58.18% of excluded calls.
  Withholding the restrictions from later
  proposals gave 62.92% in the end.
* With all restrictions through the 10%
  schedule the learner identified every
  name on 90.23% of excluded profiles.
  Of excluded calls 98.61% used a name
  present in the eligible lessons and
  98.01% were represented in a completed
  chart. Allowing up to 10k throughout gave
  96.30% identification. Including simple
  lessons at 1k reached 96.72% with a
  different set of eligible callers.
* Replayed the original searches' submissions
  and learning histories. Excluded starting
  inputs by root across discovery streams.
  Recovered every proposed menu from the
  saved evidence and verified that every
  compatible chart retained the original
  assignment. Counted attempts including
  type rejections. CPU covers the Python
  inference loop including audit logging.
  Recognition here says nothing yet about
  solving a new synthesis request faster.
* Registration `089154e6`. See
  `d28jz-results.json`, `launch/d28jzteach.py`,
  `launch/d28jzlearn.py`, `launch/d28jzscore.py`,
  `d28jzteach.log`, `d28jz.log` and
  `d28jzscore.log` in the same directory.
  2026-12-29 Pacific.

## Before choosing a lesson from what is still possible

How quickly can a learner become useful with
only a small fraction of the pool? Give it
access to all the anonymous profiles at once,
still hiding the connection between identifiers
and implementations. Ask it to prioritize
the next example based on what it has learned.

* On both machines keep just the multi-call
  lessons. Use the same information, pools,
  orders and exclusions. Give up to 10k for
  lessons begun within the first 10% of work
  and 1k after. Within each pass skip profiles
  whose meanings are already certain. Compare
  length order with and without this skip.
  Reproduce the complete earlier comparison.
* Predict work from the number of call
  orderings times the product of remaining
  menu sizes, including repeated names.
  Refresh priorities when a menu shrinks.
  Prefer lower predicted work, breaking ties
  by larger total frequency of the unresolved
  names in the training profiles. Keep the
  initial order for otherwise equal lessons.
  Compare with omitting the frequency term
  and with frequency as a tie break on
  length alone. The work prediction ignores
  actual values, types and opportunities to
  merge equivalent results.
* Record the first cost of each identification.
  Report excluded calls identified by 10%,
  20% and the full allowance. A chart crossing
  a threshold only counts when complete.
  Also record the work needed for 90%
  identification as a diagnostic, including
  failures to reach it. No excluded calls
  guide the scheduling or stopping. Track
  CPU including the queue and propagation.
* Against skipping in length order seek a
  ten-point lead at 10% on each machine with
  at most one point lost at the full allowance.
  Use the same true choice and profile checks.
  If work falls enough to matter, take the
  partial dictionaries through synthesis
  without revealing extra hints at deployment.
  No dev or test. Prefix `d28ka`.
  2026-12-29 Pacific.

## The fewest remaining combinations first

![Choose the next lesson based on the surviving choices](../reports/learning-value-20261221/ordering-by-current-choices.png)

**The simpler ordering transferred.**
Estimate a lesson's difficulty by multiplying
the sizes of the remaining menus for its
calls and the number of possible call orders.
Take the smallest estimate. Update it as
other examples rule things out. After 10%
of the budget this identified 86.11% of
excluded stack calls versus 1.29% for
length order. On Python the comparison
was 96.30% versus 58.01%. Both controls
skip programs whose names are all known.

* The registered preference for popular
  names on ties **failed** the final
  coverage condition on the stack. It
  ended at 84.38% against 94.46%. The
  learner failed to get started in one
  exclusion and order. The simpler control
  without the popularity rule reached
  94.96% with no such failures. Treat it
  as a selection pending further tests.
* For 90% recovery the median share of
  the pool fell from 25.62% to 8.26% on
  stack and from 12.71% to 4.27% on Python.
  This is a diagnostic readout. Discovery
  continued without access to these scores.
  Over complete jobs the simpler rule saved
  55.02% of applications on stack and
  59.40% on Python. CPU including the queue
  fell 49.32% and 40.82%, respectively.
* Finished charts count only once their
  full cost is paid. This gives slightly
  different 10% scores than the earlier
  report on all charts **started** before
  the threshold. Without skipping known
  calls, the length control reproduced all
  decisions on both machines. Rechecked
  the original assignments, exclusions and
  queue choices. The queue also agreed with
  a fresh sort under simulated changes to
  arbitrary menus.
* Registration `9fe09e89`. See
  `d28ka-results.json`, `launch/d28kacurriculum.py`,
  `launch/d28kalearn.py`, `launch/d28kascore.py`,
  `d28ka.log` and `d28kascore.log` in the
  same directory. 2026-12-29 Pacific.

## Before teaching a solver on a small allowance

Can the ordering improve answers after the
learner goes back to the original problem?
Give it only the multi-call profiles, with
no signatures or wiring. Every such profile
can teach since this learner is recovering
functions for its own use. No single-call
program can reach discovery, reconstruction
or price fitting.

* Give discovery 10% or 20% of the
  application pool. Keep the earlier 10k
  then 1k schedule, charging every attempted
  application and discarding incomplete
  charts. Compare shortest first with
  fewest remaining combinations first,
  skipping known names under both. Use the
  original order for ties and repeat the
  10% comparison with both earlier shuffles.
  Verify each learned dictionary against
  the earlier prefix of completed charts.
  Also fit with a fresh tie order at 10%,
  seed 894193, which did not select the rule.
* Allow the same 1k per profile to reconstruct
  an executable program with the resulting
  dictionary. Use the [same library learner](traced-learning-from-call-counts.md#counts-and-answers-can-teach-a-solver)
  and fractional votes for missing paths.
  Keep all profiles available for this pass.
  Compare fixed search, the earlier counts
  learner including single calls, and the
  original names with and without dropping
  single-call programs. Rebuild and verify
  weights, profiles and grades independently.
* Use excluded training sources at 100k.
  Pair comparisons by source, averaging
  over tie orders before computing intervals.
  Track longer tasks and wrong answers.
  First compare at equal attempts and include
  descriptive timings for the full pipeline.
  Seek two points over length order at 10%
  with a positive paired lower bound, and
  within a point of names on the same profiles
  at 20%. If competitive measure against
  spending all costs on longer fixed search.
  No dev or locked test. Prefix `d28kb`.
  2026-12-29 Pacific.

## Choosing lessons improves synthesis under a discovery limit

![New synthesis from a limited discovery phase](../reports/learning-value-20261221/synthesis-after-early-lessons.png)

**Picking the fewest combinations first
raised solves from 65.55% to 74.14% with
10% of the application pool for discovery**
on excluded training sources.
The source-paired gain was 8.58 percentage
points [7.14, 10.08] and 13.10 points
[10.47, 15.82] at 4+. Both learners saw only
opaque counts and visible examples. Neither
received signatures, wiring or single-call
lessons. At deployment they had no profiles
and the same 100k search limit.

* In the fresh tie order the new rule
  identified 68.48% of excluded calls and
  solved 72.87% versus 64.83% in length
  order. It identified 86.11% and solved
  74.56% across the earlier tie orders.
  The 10% cutoff is sensitive to ties.
* Raising the limit to 20% in the original
  order gave 75.06% versus 72.63% in length
  order, +2.44 points [1.46, 3.47].
  The new rule spent just 12.03% of the
  pool on discovery, then another 8.51%
  of that size on reconnecting programs.
  Recovery reached 95.05% of excluded
  calls. It reconstructed 95.26% of eligible
  programs and gave 18.27% wrong answers
  on new synthesis.
* With original names and wiring on the
  same eligible programs, solves reached
  75.16%. The difference for the new rule
  was −0.10 points [−0.82, 0.63]. It used
  3.82% more CPU and 9.25% more elapsed.
  Including simple lessons gave 75.01%
  from the earlier counts learner and
  75.74% from the original programs.
* At 10% even fixed search at 69.80%
  beat the poorly informed length learner.
  The new order also used 23.83% less
  CPU and 19.38% less elapsed end to end
  than that learner. Timings are descriptive.
  Replayed dictionaries against earlier
  prefixes where available. Checked all
  trained models and regraded independently.
  Averaged across tie orders before pairing
  by source. 95% intervals.
* Registration `ee1c39b8`. See
  `d28kb-bills.json`, `d28kb-results.json`,
  `launch/d28kbteach.py`, `launch/d28kbmatched.py`,
  `launch/d28kblearn.py`, `launch/d28kbgrid.py`,
  `launch/d28kbscore.py`, `d28kb.log` and
  `d28kbscore.log` in the same directory.
  2026-12-29 Pacific.

## Before paying for discovery and reconstruction

Is there still a gain if the learner gets no
signatures or simple examples and fixed search
can spend the entire training budget? Move the
simpler ordering into the standalone Python
learner. Use the public ordering with the
native evaluator for the stack. Check it on
the previous Python tasks too.

* Freeze the 20% discovery allowance and
  1k applications per profile for recovering
  connections. Repeat with the original
  order and the fresh tie seed 894193.
  Train only on the multi-call profiles.
  Charge all practice, including tasks later
  dropped, all observation generation,
  inference, compression, fitting and search
  with grading. Reuse the repeated measured
  practice. Refit and deploy with 100k
  attempts, rotating with fixed search and
  the learner with the original programs.
* Begin fixed search at 650k, then 700k,
  750k, 800k, 900k, 1M and double until it
  covers both orders of the counts learner.
  If 650k covers by over 10% on both clocks
  also check 600k. Take the smallest covering
  limit tested. Use medians of summed costs
  and freeze the limit before grades. Check
  identical models and all independent grades.
* Seek at least half a point over fixed search
  for the original order with a positive
  paired lower bound and no loss on 4+.
  Expect the fresh tie order to stay within
  half a point. Keep the original program
  learner as the reference when the paths
  are available. Reused training exclusions
  only. Prefix `d28kc`. 2026-12-29 Pacific.

## The recovery transfers but the full cost advantage is uncertain

![Paying for the entire learner](../reports/learning-value-20261221/paying-for-the-lesson-order.png)

**Fixed search at 700k solved 73.94%.
The counts learner at 100k solved 75.06%**
on excluded training sources. Its advantage
of 1.12 percentage points [−0.24, 2.52]
missed the positive lower bound. It used
20.96% less CPU and 5.63% less elapsed
including practice, collecting observations,
discovery, reconstruction, fitting, deployment
and grading. Wrong answers fell from 20.12%
to 18.27%.

* The fresh tie order reached 75.11% with
  18.22% wrong, saving 20.91% CPU and 4.44%
  elapsed. Its advantage over fixed was 1.17
  points [−0.19, 2.57]. At 4+ the comparisons
  were 60.96% and 60.81% versus 58.43%.
  The larger allowance made the tie order
  much less consequential here.
* **Keep programs when available.** The
  original learner used all successful
  programs, including single calls. It
  reached 75.74% with 17.29% wrong. At the
  same 700k reference the advantage was
  1.80 points [0.49, 3.13]. CPU was 23.75%
  lower and elapsed 13.16% lower. This
  fixed limit was chosen to cover the counts
  learners, so it is a conservative comparison
  for the original.
* Fixed 650k covered the original tie order
  but fell 0.75% short on elapsed against
  the fresh order. Chose the first limit
  covering both by medians of summed bills
  before grading. Charged earlier repeated
  full practice, regenerated the anonymous
  profiles and repeated all subsequent stages.
  Independent grades. Source-paired 95%
  intervals. The [public scheduler](../docs/GUIDE.md#choose-a-lesson-from-current-knowledge)
  reproduced the research dictionaries,
  reconstructions and models, as well as
  every earlier decision and proof on Python.
* Registration `57465924`. See
  `d28kc-bills.json`, `d28kc-results.json`,
  `launch/d28kcteach.py`, `launch/d28kclearn.py`,
  `launch/d28kcgrid.py`, `launch/d28kcscore.py`,
  `d28kc.log` and `d28kcscore.log` in the
  same directory. 2026-12-29 Pacific.

## Before choosing when to ask for another example

A lesson can make its own next example cheap.
The [staged evaluator](traced-learning-coupled-choices.md#each-example-makes-the-next-cheaper-to-check)
tested that idea with the wiring given.
Now even the inputs to each function and
the logical order of calls are unknown.
The first answer can constrain both.

* Keep only multi-call lessons and order by
  the fewest remaining combinations. Use the
  same pool, early limits and 20% cap. Compare
  one example per program in each pass with
  taking the next example immediately while
  a name remains ambiguous. Charge 10k or
  1k **per program**, keeping the early
  allowance only while the early budget lasts.
  Keep all partial deductions from finished
  charts. A timeout supplies no new evidence.
* Cross both schedules with two ways of
  combining evidence. One intersects possible
  names, allowing the next example to have
  different wiring. The other carries forward
  exactly the surviving explanations including
  which inputs were read and how calls were
  connected. Refine each surviving value by
  the possible results of those derivations
  on the next input. Reuse the shared names
  across programs, including the current
  narrowing. Compare processing the entire
  vector at once and charge every individual
  example execution in all conditions.
* Verify small trees by independent enumeration
  and compare refinement against eager execution
  under identical menus. Check all original
  choices after freezing. Require the independent
  pass order to reproduce the earlier prefix.
  Keep the original and shuffled tie orders
  and add 894194 and 894195. Inspect 5%,
  10% and 20% of the pool and total CPU.
  Measure recovery only by completed work.
* Seek a ten-point gain for immediate
  refinement at 10% versus independent passes,
  at least two points over asking immediately
  but allowing rewiring, and no more than a
  one-point loss at 20%. If the effects are
  similar, prefer the simpler rule. Reused
  stack training exclusions only. Prefix
  `d28kd`. 2026-12-29 Pacific.

## Follow up while the connections are still available

![Reusing a lesson](../reports/learning-value-20261221/when-to-ask-again.png)

**Requiring the same program on the next
example improved early learning.** Immediate
follow-up identified 86.29% of excluded calls
at 10% of the budget, against 74.31% when
allowed to change the wiring. Separate passes
reached 80.71%. The gain over passes missed
the ten-point target. Each tie order improved,
but the range for immediate refinement was
still 67.93% to 95.46%.

* At 5% of the budget the comparison with
  passes was 54.06% versus 42.58%. By 20%
  it was 95.33% versus 94.98%. Immediate
  refinement spent 11.77% fewer executions
  and 11.12% less discovery CPU over the
  capped jobs. In separate passes keeping
  connections helped only late.
* Requiring one consistent program from
  the outset with all examples at once
  reached only 57.25%. Just 54.01% of
  attempted searches fit the allowance.
  Staging lets a program teach the learner
  even if a later search runs out of time.
* Saved edges include the input positions
  even where two inputs had the same value.
  Checked independent enumeration on small
  cases and the saved sets of derivations
  on **100%** of completed refinements by
  running all examples together with the
  same incoming choices and a larger cap.
  Checked true assignments and the previous
  prefix. Recovery on reused training splits.
  No deployment here. Registration `b6a8af33`.
  See `d28kd-results.json`, `launch/d28kdbag.cpp`,
  `launch/d28kdengine.py`, `launch/d28kdtoy.py`,
  `launch/d28kdlearn.py`, `launch/d28kdscore.py`,
  `d28kd.log` and `d28kdscore.log` in the
  same directory. 2026-12-29 Pacific.

## Before using the number of inputs to predict cost

When the lesson hides the wiring, one unknown
is which input to use at every leaf. With at
most binary functions, a tree of length n
can read the inputs up to n+1 times. That
gives a cheap upper bound on the number
of input assignments for a fixed tree. Do
narrower problems make better first lessons,
or do they hide too much about the program?

* Use the immediate schedule that keeps
  connections. Multiply the combination
  count by the input width to the power
  n+1. Use at least one for the width.
  Compare leaving the priority unchanged
  and breaking exact ties only with width.
  Also compare applying the multiplier in
  passes that forget connections. No type
  annotations, outcome features or tuning
  the power. Include the cost of getting
  width from the first visible input.
* Keep the pool, caps, exclusion and proof
  checks. Reproduce the previous baseline,
  then repeat with 894196 through 894201
  as fresh tie orders. Compare 5%, 10%
  and 20% discovery and CPU. Seek ten more
  points of recovery at 5% and five at 10%
  against immediate refinement, on fresh
  orders, and at most one point lost at 20%.
  Check the worst exclusion and order. If
  ties alone are within a point on average
  at both early limits, prefer the simpler
  rule. If an early gain transfers, test the
  impact on synthesis. Training only. Prefix
  `d28ke`. 2026-12-29 Pacific.

## Fewer possible inputs make better early lessons

![Choosing narrower programs](../reports/learning-value-20261221/counting-possible-inputs.png)

**Multiplying by the number of possible
input assignments raised recovery from
41.86% to 93.08%** at 5% of the budget on
fresh tie orders. It also raised the worst
result across orders and exclusions at
10% from 0.00% to 94.88%. Discovery CPU
fell 19.02% over the capped jobs. Keep the
multiplier for the early test of synthesis.

* The multiplier is the number of inputs
  raised to one more than the number of
  calls. This is an upper bound for a
  particular wiring with binary or simpler
  operations. It says nothing about the
  functions themselves. Using fewer inputs
  just to break ties reached 91.47% at 5%,
  missing the one-point margin. At 10%
  there was little difference, 95.46%
  versus 95.44%.
* **Separate passes also benefited**, from
  28.54% to 91.62% at 5%. At 10% they
  reached 94.04%. Immediate refinement
  ended at 95.44% on the fresh orders and
  95.42% on the earlier orders. With no
  width term even immediate refinement
  ended at 89.89% on the fresh orders.
  An individual run could still identify
  nothing before the large allowance expired.
* Measured on excluded calls in training,
  averaging within tie sets. Checked
  previous orders against the saved jobs
  and derivations, assignments and every
  completed refinement. CPU includes
  parsing the first visible input.
  Registration `10bfdd1f`. See
  `d28ke-results.json`, `launch/d28kelearn.py`,
  `launch/d28kescore.py`, `d28ke.log` and
  `d28kescore.log` in the same directory.
  2026-12-29 Pacific.

## Before teaching synthesis with narrow lessons first

Use 5% of the pool and immediate follow-up
with consistent wiring. Compare priorities
with and without the width multiplier.
Compare also to separate passes using
width at 5% and separate passes without
width at 10%. If the learner starts with
cheaper problems, does the cost of
reconstructing the rest eat up the saving?

* Use the same profiles without single
  calls, signatures or wiring. Keep the
  [reconstruction allowance and price fit](#before-teaching-a-solver-on-a-small-allowance)
  and 100k deployment with no profiles.
  Compare names on the same lessons and
  all original solutions, fixed search and
  the counts learner with simple lessons.
  Verify discovery against the earlier
  prefixes for 894196, then repeat with
  new tie orders 894202 through 894204.
  Independently check the fits, source
  exclusions and grades.
* Average fresh orders before pairing
  by source. Seek two points from the
  width multiplier at 5%, a positive 95%
  lower bound, no loss at 4+ and within
  one point of separate passes using twice
  the discovery allowance. Compare wrong
  answers, reconstruction success, both
  kinds of search work and descriptive
  whole-job times. Prefer separate passes
  with width if within half a point on
  both overall and longer problems at
  similar or lower cost. Reused training
  exclusions only. Prefix `d28kf`.
  2026-12-29 Pacific.

## Starting with narrow inputs improves synthesis

![Discovery and synthesis at a small allowance](../reports/learning-value-20261221/narrow-lessons-for-synthesis.png)

**At 5% discovery the width multiplier
raised solves from 69.23% to 74.85%.**
Keeping the same connections on successive
examples, the gain was 5.62 percentage
points [4.49, 6.78]. On 4+ it was 7.54
points [5.59, 9.54]. Wrong answers fell
from 20.04% to 18.41%. The narrow lessons
saved 14.90% CPU and 11.74% elapsed
including practice, discovery, reconstruction,
fitting, 100k synthesis and grading.

* **A small discovery budget can make
  reconstruction expensive.** Without width,
  recovery reached only 46.00% of excluded
  calls. Reconnecting the programs took
  248.92% of the discovery pool in individual
  example executions. With width, recovery
  reached 92.58% and reconstruction used
  58.05% of that pool. The same allowance
  for reconstruction counts each operation
  on an example vector once. The learners
  used 60.56% and 12.57% in those units.
  Here the pool is 1k per eligible program.
* Using separate passes with the multiplier
  gave 74.53%. The gain from immediate
  refinement was 0.32 points [0.07, 0.60]
  overall but 0.75 [0.19, 1.38] on 4+,
  above the half-point margin. Without the
  multiplier, passes with twice the discovery
  budget reached 73.42%. The preferred
  method gained 1.43 points [0.92, 1.94]
  at 5.43% less CPU and 5.17% less elapsed.
* Known programs on the same lessons gave
  75.16%, a difference for narrow inputs
  of −0.31 points [−1.02, 0.41]. Keeping
  single calls gave 75.74% from the originals
  and 75.01% from the earlier counts learner.
  Fixed search was cheaper at the same
  100k. The [paid comparison](#the-recovery-transfers-but-the-full-cost-advantage-is-uncertain)
  used a different schedule. This one
  screens ordering, with descriptive times.
* Averaged fresh tie orders before 95%
  source-paired intervals. Reused training
  exclusions. The prior order at 5% gave
  74.91% with width and 66.88% without.
  Verified the earlier prefix, reconstructed
  models and independent grades. Replayed
  every decision and derivation digest with
  the [public scheduler](../docs/GUIDE.md#choose-a-lesson-from-current-knowledge).
  Registration `ec1f8950`. See
  `d28kf-bills.json`, `d28kf-results.json`,
  `d28kf-public.json`, `launch/d28kflearn.py`,
  `launch/d28kfgrid.py`, `launch/d28kfscore.py`,
  `launch/d28kfpublic.py`, `d28kf.log`,
  `d28kfscore.log` and `d28kfpublic.log` in
  the same directory. 2026-12-29 Pacific.
