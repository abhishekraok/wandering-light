# Results

Selected project results. [Hypotheses](../hypotheses/) holds each experiment’s attempts, interpretation and evidence. [Historical measurement tables](RESULTS_DETAILED.md) retain the earlier per-run breakdowns.

## Frozen I/O retrieval for PBE

**No detectable benefit, with a coverage ceiling.** Archive this front end for the fit-only bank on these skeleton-disjoint tasks. The bank held a verified program for only 4–6 of 120 tasks (four confirmed, two unresolved). Even perfect lookup with I/O's observed fallback solves would miss the registered three-solve gate once paired uncertainty is included. Frozen I/O plus BEST verified **5**, BEST alone **6** and shortest-first plus BEST **6**. All five I/O solves came from BEST, and all four I/O bank returns failed hidden grading. The same encoder still supports program-to-program ranking.

The 1 s wall-clock budget ran under launch load averages of 42.2/34.5/28.8 on 16 logical CPUs. The bank audit (18:00–18:24 Pacific) overlapped the timed pass (18:02:43–18:10:31), departing from the registered serial timing. Arms ran back to back per task, with each of the six orders used 20 times, so they saw roughly comparable contention.

[Record](../hypotheses/program-embeddings.md) · [Paired timing and coverage](../reports/program-embeddings-20261024/README.md)

## Teaching a solver before it sees a task

After randomly removing 20.59% of the available
operations, a learner used synthetic examples to
rebuild missing calls, then practiced. On held-out
training sources it solved **65.69%** versus
**63.41%** for restarting with the surviving
operations. Wrong answers fell from 16.95% to
15.73%. The gain was +2.28 points [+1.24, +3.44]
varying both machines and sources. CPU fell 14.97%
and elapsed time fell 2.87%, including the teacher.
The teacher could execute the old operations but
had no task history. Forward search only, with
99.95% paired coverage after a grading timeout.
[Evidence and limits](../hypotheses/traced-recovering-operations.md#a-teacher-without-task-history-improves-the-whole-job)
and [costs by strategy](../reports/learning-value-20261221/teaching-before-the-first-task.png).

## Learning stack programs from Python demonstrations

A stack learner translated 55.55% of new compatible
Python chains after studying anonymous demonstrations,
versus 16.74% without lessons. CPU fell 20.02% and
elapsed fell 18.66% including the course. Errors rose
from 1.92% to 10.13%. The learner benefited about as
much from a matched sample of recurring sequences.
Only 4.88% to 7.19% of candidate chains used compatible
types throughout. This measures translation on training
workloads. [Costs and controls](../hypotheses/traced-teaching-between-machines.md#a-course-pays-for-itself-on-one-translation-job)
and [an example](../reports/learning-value-20261221/teaching-between-machines.png).

## Learning from unreliable anonymous programs

**Learning solved 75.34% vs 73.70% with longer
fixed search** on excluded training sources of
`stack_pbe_traced_v1`. Wrong answers fell from
20.12% to 18.33%. CPU fell 14.51% and elapsed
time fell 1.59% including practice, fitting
and grading. The solve gain was 1.64 points
[0.51, 2.77]. The stronger verified learner
remains the choice when programs and grades
are available.

The learner receives the connections between
calls, stable anonymous names and one desired
input and output per practice submission. That
example can contradict the program. It tests
one replacement at a time and applies improving
changes together. Repeating this learned enough
functions to invent a library and prioritize
search on new tasks. The same update also
[learns from Python tests](../hypotheses/learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them).
See the [cost comparison](../hypotheses/learning-from-unreliable-callers.md#repeated-corrections-beat-longer-search-after-reinvesting-the-savings),
[figure](../reports/learning-value-20261221/what-an-imperfect-program-can-teach.png)
and [example](GUIDE.md#learn-functions-from-noisy-python-tests).

**The solver can train before it understands
the operations.** With the policy frozen,
changing just the assignments [raised solves
from 72.51% to 74.81%](../hypotheses/learning-a-plan-before-its-functions.md#better-functions-improve-a-frozen-search-policy).
In a [fresh comparison including practice](../hypotheses/learning-a-plan-before-its-functions.md#the-frozen-policy-beats-longer-search-on-the-full-bill),
the byte policy solved 75.03% vs 73.70% for
fixed search and 75.06% for refitting. In a
separate storage comparison, the [public
planner](GUIDE.md#learn-a-planner-before-identifying-the-calls)
with three-bit weights [used 67.44% of the
compact archive](../hypotheses/learning-a-plan-before-its-functions.md#the-public-planner-reproduces-both-complete-and-partial-assignments)
and reproduced the inputs to the search
that solved 74.73%. All on excluded training
sources. The storage figure includes the
templates and evidence for assignments.

## Learning search from unordered call counts

**Partial answers can make the next search much
cheaper.** A learner knew how to run candidate
functions. Practice showed only inputs, final
answers and how often each anonymous function
ran. Names were consistent across programs.
The teacher supplied successful examples from
search and no connections, signatures or
intermediate values. The comparison omits single-call lessons.

| Excluded calls identified after spending 10% of the pool | Short programs first | Fewest remaining combinations first |
|---|---:|---:|
| Stack programs | 1.29% | 86.11% |
| Python functions | 58.01% | 96.30% |

[Reorder after each answer](../hypotheses/traced-where-to-spend-the-first-compute.md#the-fewest-remaining-combinations-first)
as it rules out implementations in other
programs. Both learners skip profiles whose
calls are already known. A pool allows 1k
attempts per eligible profile on average.
On the stack, [passing only certain
answers](../hypotheses/traced-where-to-spend-the-first-compute.md#uncertain-answers-carry-much-of-the-benefit)
left most calls unidentified in the original
length order. On Python the benefit of
[partial evidence](../hypotheses/traced-where-to-spend-the-first-compute.md#early-spending-transfers-to-python-with-a-smaller-role-for-ambiguity)
was mostly cheaper inference.

**Synthesis on new requests.** At 5%
discovery on stack, also counting possible
input connections [raised solves from
69.23% to 74.85%](../hypotheses/traced-where-to-spend-the-first-compute.md#starting-with-narrow-inputs-improves-synthesis).
Both learners kept the wiring consistent
on successive examples. Narrower lessons
first used 14.90% less CPU and 11.74% less
elapsed including reconstruction and
deployment. These are training exclusions.

At a 20%
discovery limit, reconstructing programs
and learning reusable functions gave
[75.06% versus 72.63% in length order](../hypotheses/traced-where-to-spend-the-first-compute.md#choosing-lessons-improves-synthesis-under-a-discovery-limit).
The solver saw no profiles at deployment.
After [paying for all stages](../hypotheses/traced-where-to-spend-the-first-compute.md#the-recovery-transfers-but-the-full-cost-advantage-is-uncertain),
longer fixed search reached 73.94%.
The counts learner used 20.96% less CPU and
5.63% less elapsed, with an uncertain solve
gain of 1.12 percentage points [−0.24, 2.52].
The original learner with names and wiring
reached 75.74% for less work.
These are reused training exclusions on
`stack_pbe_traced_v1`. Keep the original programs
when available. The learner assumes the true
implementation belongs to each menu. See
[the Python example](GUIDE.md#choose-a-lesson-from-current-knowledge).

**What if the functions themselves are
unknown?** In a separate comparison the
teacher supplied operation counts aggregated
across batches, anonymous call counts per
program and input-output examples. The
learner [reconstructed possible functions](../hypotheses/traced-learning-inside-new-functions.md#even-the-function-definitions-can-be-learned-at-covered-cost)
and shared training credit across the
implementations that still fit. On excluded
training sources it reached **75.35%** versus
**73.70%** for longer fixed search, a gain
of 1.66 points [0.30, 3.00] with 19.17%
less CPU and 3.73% less elapsed including
practice, learning and grading. Learning
primitive prices from the counts alone and
spending more time on search reached 74.62%.
That difference is uncertain. Keeping the
original practice programs gave 75.74%
and cost less. [Try the first inference step](GUIDE.md#identify-operations-from-batch-totals).

## Learning which searches to repeat

**Once other solvers have run, a more precise
comparison can cost less.** Predict where new
solvers will disagree from the errors made
when one old solver predicts another. Sample
more of these requests together, then correct
the estimate of the solve difference for the
unequal inclusion probabilities. Pairing by
old work keeps the cost steadier.

On excluded training sources of `stack_pbe_traced_v1`
at 50k attempts this gave [29.41% less variance
in solve differences](../hypotheses/learning-which-searches-to-repeat.md#comparing-new-solvers-costs-less-for-the-precision)
than ordered uniform sampling. CPU fell 2.89% and
elapsed fell 2.43%, including fresh search and
grading. At the same request target the learned
method cost more. We compared 20% against 22.5%
to cover both clocks. The earlier results and
candidate models were in memory. The precision
gain [also held for typed chains](../hypotheses/learning-which-searches-to-repeat.md#ordering-by-past-work-stabilizes-actual-work)
at matched request targets. [Use for screening](GUIDE.md#compare-solvers-with-a-partial-rerun).
The solve rates themselves are unchanged.

## Predicting the next answers as a form of memory

On list procedures collected from ungraded search,
predicting answers to short continuations learned
to maintain 53.23% of procedures, versus 42.74%
for earlier updates using the last answer. That
requires access to the teacher on short contexts
for unfamiliar integers. Without those queries,
learning how the answers change improved recovery
from 32.26% to 40.32% with 68.79% fewer search
attempts. [How the state was learned](../hypotheses/traced-learning-predictive-state.md)
and [an example](GUIDE.md#learn-to-predict-continuations).
[On growing streams](../hypotheses/traced-learning-predictive-state.md#the-cost-of-answering-at-every-step)
the learned system matched every output, saving
31.93% CPU and 31.70% elapsed including learning.
That includes a specialized executor, with access
to the original programs on the known alphabet
before deployment. These measure learning a running computation separately
from solving a new task on dev. [Sharing the learned state](../hypotheses/traced-learning-predictive-state.md#several-programs-can-share-one-smaller-state)
reduces its dimension by 69.62% while preserving
the rational predictions on the known alphabet. It
[slowed service in the same engine](../hypotheses/traced-learning-predictive-state.md#smaller-rational-state-costs-more-on-both-clocks).

[Compiling both update rules](../hypotheses/traced-learning-predictive-state.md#the-predictive-learner-covers-more-expensive-routines)
left predictive state **17.56% cheaper on CPU and
17.46% on elapsed** than keeping only the last
answer, including discovery. On routines both
could accelerate, the last answer was slightly
faster. [Comparison](../reports/learning-value-20261221/comparing-learned-state.png)

[Predicting responses from independent questions](../hypotheses/traced-learning-predictive-state.md#the-smaller-query-set-transfers-to-numbers-and-text)
cut requests about **new symbols** by 94.03% on
stack integers, 98.20% on Python numbers and
97.86% on Python text, preserving recovery.
Including the initial tables, Python savings
fell to 33.21% and 5.00%. The clipped minimum
is a counterexample to exact extrapolation.
[Figure](../reports/learning-value-20261221/questions-about-symbols.png)
and [example](GUIDE.md#predict-the-next-answer-with-fewer-queries).
[Including the cost of choosing questions](../hypotheses/traced-learning-predictive-state.md#choosing-questions-also-reduces-learning-time),
discovery on stack used **10.21% less CPU and
10.34% less elapsed**. Every installed rule
matched. [How much that saves in repeated use](../reports/learning-value-20261221/paying-for-questions.png)

[Choosing the initial histories by testing predictions](../hypotheses/traced-learning-predictive-state.md#tests-between-distinct-behaviors-recover-the-missed-text-rules)
matched full Python text recovery with 81.64%
fewer teacher questions. Sparse discovery lost
about 0.27 points on both numeric populations.
[In the stack timing study](../hypotheses/traced-learning-predictive-state.md#sparse-discovery-is-faster-even-after-validation-on-stack)
it saved **23.04% CPU and 23.63% elapsed** including
validation. All outputs in the replay matched
direct execution. The transition planner was
the same on both sides. [Why test pairs](../reports/learning-value-20261221/finding-rare-pairs.png)
and [how to run it](GUIDE.md#find-which-histories-are-worth-testing).

[Refitting after a failed consistency check](../hypotheses/traced-learning-predictive-state.md#repair-preserves-the-speedup-on-stack-and-text)
restored the missed length rule and matched full
recovery on the timing inputs. Including retries,
the simple replay saved **20.99% CPU and 20.72%
elapsed on stack**. Checking what each coordinate
predicts saved **27.56% and 27.48% on Python text**.
Neither check reliably saved time on Python numbers.
[Example and times](../reports/learning-value-20261221/checking-the-basis.png) · [Commands](GUIDE.md#check-the-state-before-relying-on-it)

## Learning shared answers during service

When the caller needs a table of outputs from
opaque functions on common inputs, the
[shared learner](../hypotheses/traced-planning-shared-answers.md#the-public-learner-saves-time-when-the-caller-can-see-only-answers)
can use the first batch to infer which calls
can supply other answers. On the long Python
jobs this saved **16.65% CPU and 16.63% elapsed**
on numbers and **12.19% and 12.17%** on text,
including fitting and checking. Every result and
refusal matched on the tested streams. With code
access, sharing literal prefixes was faster.

These are execution savings on programs found
by earlier searches. The [same checks on stack](../hypotheses/traced-planning-shared-answers.md#one-learned-check-and-a-reserve-for-novel-failures-work-together-on-python)
missed errors. There is no change to synthesis
or grading. [Figure](../reports/learning-value-20261221/reuse-answers-in-batches.png)
· [Example](GUIDE.md#learn-shortcuts-for-a-batch-of-answers)

## Reusing computations after an edit

[Undoing a replaced value](../hypotheses/traced-learning-predictive-state.md#undoing-helps-when-all-procedures-must-answer)
saves **33.18% CPU and 33.18% elapsed** on the full
integer procedure collection, including discovery
and unchanged programs. Restarting the same learned
machines already saves 30.07% CPU and 30.01% elapsed.
All traces matched, including missing values.
This measures repeated edits on a shorter workload
than the original tree comparison below.

**Learning to combine partial answers** from
previously submitted programs allowed a tree to
save 22.88% CPU and 22.90% elapsed on repeated
edits, including discovery. This applies to
the 39.52% with a confirmed rule using both
arguments. [On all procedures](../hypotheses/traced-learning-to-merge-answers.md#tree-updates-still-pay-when-every-answer-is-requested),
savings were 6.87% CPU and 6.86% elapsed.
The learner transferred simple rules
to Python functions too. These are execution
and induction experiments separate from the
dev solver. [Comparison and limits](../hypotheses/traced-learning-to-merge-answers.md#what-to-recompute-after-an-edit).

## Traced values — paying for training on one dev pass

**Learning reusable functions improves 66.50% to 69.00%**
on `stack_pbe_traced_v1` dev. Both learners have 1M attempts
and the same execution engine. The gain is +2.50 percentage
points [0.78, 4.37] with 2.63% less total CPU and 2.34% less
elapsed time, including all training. On problems requiring
four or more reference steps it moves 41.67% to 46.00%.

With extra training to challenge wrong fits, the solver reaches
69.50%. Giving fixed search enough work to cover training and
deployment reaches 66.00%. Learning saves 19.58% of CPU and 7.84%
of elapsed time. It mostly changes **which** program is returned
when several satisfy the examples. The gain over learning
functions alone is uncertain. Giving the earlier learner 1.5M
attempts covers the corrected learner on both clocks. The
earlier learner gets 66.50%, and the corrected learner
[saves 11.98% CPU and 8.21% elapsed](../hypotheses/traced-counterexample-teacher.md#cold-comparison-to-extra-search-by-the-original-learner).
The locked test remains untouched.

Keeping every other price fixed and [disabling the learned
calls](../hypotheses/traced-open-search.md#the-contribution-of-executing-learned-functions)
drops 69.00% to 63.50%. Access to those functions gains
+4.72 points even where no verified training program solves
the entire problem. One [example](../reports/traced-open-search-20261220/access.png)
reuses a list operation inside an integer transformation.

[Costs](../reports/traced-open-search-20261220/cold.png) · [Record](../hypotheses/traced-counterexample-teacher.md#training-and-one-dev-pass) · [Replication](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

**Recognizing likely errors can help if abstaining is free.**
On the archived one-pass traced dev answers a predictor trained
on the first practice search reduces wrong answers from 22.33%
to 15.83%. The solve rate falls from 67.50% to 66.17%.
For equal reward and penalty the net gain over submitting all
fits is 5.17 points [2.56, 7.93]. Compared with the unfiltered
corrected learner it is 2.50 [−1.52, 6.42]. Keep the original
submission rule for maximum solves.
[Figure](../reports/learning-value-20261221/deciding-on-dev.png) · [Paired results and cost](../hypotheses/traced-agreement-across-searches.md#a-frozen-rule-avoids-errors-on-dev-at-a-cost-in-solves)

## Traced values — transfer at longer budgets

**69.50% vs 66.50% on traced dev at the same 1M attempt ceiling**,
+3.00 percentage points [0.84, 5.26]. At four or more reference steps
the change is 41.67% → 46.33%. With a 1.5 s deadline and the same delayed engine,
[rotated comparisons](../hypotheses/traced-counterexample-teacher.md#repeating-the-deadline-comparison)
give 66.17% → 68.11% for functions, 68.28% with corrections. With no list decomposition the new solver still gets
69.17% at 1M. The combination of learned functions and delayed execution
already reaches 69.00% with decomposition. The extra gain from teaching
with counterexamples is uncertain at this budget. These are frozen
policies, with training cost measured separately.

[Figure](../reports/traced-open-search-20261220/large.png) · [Details and costs](../hypotheses/traced-counterexample-teacher.md#what-survives-at-a-long-budget) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

## Traced values — transfer to dev at 20 ms

**A solver trained on its own ungraded submissions reaches 59.37%
vs 50.28% with fixed prices.** Averaging over training orders,
the final fit gains +9.09 percentage points [6.65, 11.70] at
the same deadline. Outside replay of any archived program the
gain ranges from 7.71 to 9.32 points. Search takes 18.39% less
CPU. With startup and grading, total CPU increases by 13.02%
and elapsed by 13.00%. These [repeated comparisons](../hypotheses/traced-stream-learning.md#the-cost-of-not-seeing-grades)
exclude training. The figure shows the separate seed 0 check.

With verification available in training, challenging a wrong
fit and continuing search teaches better prices for the same
functions. The student moves 57.78% to 59.44%, +1.67 points
[0.49, 2.88]. Extra ordinary search reaches 58.28%. These are
separately interleaved comparisons on dev. No locked test.

[Figure](../reports/traced-open-search-20261220/dev.png) · [Ungraded submissions](../hypotheses/traced-stream-learning.md#reusing-a-frozen-learner-on-traced-dev) · [Corrections](../hypotheses/traced-counterexample-teacher.md#correcting-a-training-fit-helps-at-20-ms-on-dev) · [Commands](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

## Reusing work within a search

**The same answer for 23.19% less CPU.** Remembering
the results of inner calls in map, filter and fold saves
22.20% of elapsed time and leaves solve rate at 65.00%
on traced dev at 50k attempts. At 20 ms it helps solve
more problems. A larger uncached deadline of 25 ms brings
the difference within noise.

Give both systems the cache. Learning prices and functions
then reaches 60.69% at 20 ms against 55.39% at 40 ms for
fixed prices, +5.31 points [2.69, 8.03] with 12.57% less
CPU and 10.01% less elapsed. This prices deployment of a
trained solver. The advantage remains +4.23 points where
no verified training program directly solves the problem.

[Figure](../reports/learning-value-20261221/short-dev.png) · [Record](../hypotheses/traced-selective-reuse.md#deployment-on-traced-dev) · [Commands](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

### Learned functions still pay when every solver can reuse work

With the cache on in every system, the simpler library
reaches **69.00%** at 1M attempts against **66.50%** at
1.25M for learning prices alone. The library saves 9.00%
CPU and 4.04% elapsed over that larger search including
all training. At equal attempts the library costs more.
The gain is +4.33 points on 4+ steps and +2.70 where
whole training programs cannot directly solve the task.

The corrected student reaches 69.50%. Its 0.50-point
lead over the simpler library is uncertain and costs
21.73% extra CPU at equal cap. Fixed search at 3M covers
both median costs with a score of 66.00%.

[Figure](../reports/learning-value-20261221/full-cost.png) · [Complete cost comparison](../hypotheses/traced-selective-reuse.md#learning-with-a-common-cache-training-included)

### Before seeing requests

Generating small values and learning how to undo operations on them
gives **63.52%** on excluded traced training groups. Learning on values
from other requests gives **63.18%**. At 50k, including discovery,
the self-taught learner beats equal-price forward search at 200k by
**5.80 points [4.42, 7.21]**, using 18.85% less CPU and 16.14% less
elapsed time. Handwritten joins with manual prices still solve 67.17%
at 50k at lower cost. These are training comparisons.

A [simpler learner](../hypotheses/traced-learning-without-requests.md#a-single-operation-suffices-for-most-of-the-gain-2026-12-25-pacific)
tries one operation at a time. It reaches **63.47%** with 0.70 CPU
seconds of discovery, vs 2.68 for the full learner. It uses 21.09%
less total CPU and 17.08% less elapsed time than forward search at
200k. Once prices and functions have been learned, handcrafted joins
are competitive and cheaper. [Comparison](../reports/learning-value-20261221/one-operation.png)

[Figure](../reports/learning-value-20261221/before-tasks.png) · [Study](../hypotheses/traced-learning-without-requests.md#a-solver-can-learn-backward-search-before-seeing-a-request)

### Learned backward search on traced dev

**The solver can learn how to work backward without handwritten
inverse rules.** Both learners beat giving forward search twice
as many deployment attempts. The costs include discovery,
training, grading and one deployment. Each comparison uses
the first forward budget covering both CPU and elapsed time.

| Training | Forward | Learned joins | Gain and 95% interval in points | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| First submissions, no grades | 64.17% | **67.17%** | +3.00 [1.06, 5.06] | −19.02% | −14.88% |
| Earlier corrected student | 65.67% | **69.33%** | +3.67 [2.14, 5.36] | −15.38% | −11.92% |

On 4+ steps the gains are +5.11 and +6.00 points. The ungraded
learner studies its own executions before seeing tasks, then
updates from its own submissions. The corrected comparison holds
the student fixed while switching how it searches at deployment.
Handwritten joins give 68.11% and 69.50% respectively.

[Figure](../reports/learning-value-20261221/backward-dev.png) · [Training, timing and uncertainty](../hypotheses/traced-learning-without-requests.md#frozen-dev-transfer-with-training-charged-2026-12-25-pacific)

### The cost of correcting training mistakes

Giving a one-pass learner a second chance after a wrong
answer raised the solve rate for 4+ step requests from
57.91% to 59.46% at the same deployment cap. **Spending
the savings from discarding mistakes on longer search
did better.** On excluded training sources, 100k attempts
without correction give 75.60% overall and 60.67% on 4+,
vs 74.53% and 59.46% at 50k with correction. Total CPU
falls 11.45% and elapsed 6.46%. The comparison charges
training to one deployment workload. With more reuse
the difference becomes uncertain.

[Reuse and cost](../reports/learning-value-20261221/repair-paid.png) · [Record](../hypotheses/traced-learning-from-corrections.md#spending-the-correction-budget-on-search-2026-12-25-pacific)

### Dividing work between practice and deployment

**With faster training, three stages can afford
200k search at the old 50k budget.** On reused traced
dev that raises **65.00% to 67.33%**, +2.33 points
[0.98, 3.85], with 1.40% less CPU and 19.66% less
elapsed time. Wrong answers rise from 17.17% to
20.67%. One pass at 500k still fits and reaches
**67.67%** with 22.67% wrong. The 0.33-point
difference between learners is uncertain.

For a long deployment the updated three stages keep
**69.50%** with the same submissions at 1M and
**10.01% less CPU and 19.67% less elapsed time**.
At 1.1M only the error rate rose. The interval for
the lead over one pass includes zero. These comparisons
pay for learning once, with warm builds.

[Curves](../reports/learning-value-20261221/dev-budget-curves.png) · [Results and reuse](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev) · [Commands](GUIDE.md#compare-the-costs-of-complete-training-jobs)

#### Earlier comparison with ordinary verification

**On traced dev, one practice pass and a longer search
raise 65.00% to 67.50%**, +2.50 points [0.49, 4.66] by
source. With [both scheduling options on each side](../hypotheses/traced-refining-examples.md#one-pass-still-wins-the-short-job-with-the-same-scheduler)
this saves **7.69% CPU and 25.36% elapsed** including
training, compared to the corrected student at 50k.
The savings cover one such deployment. A second at
the same limits would exceed the CPU budget.
[Figure](../reports/learning-value-20261221/same-scheduler-dev.png)
With both learners at 50k the single pass scores 63.50%.
Spending the savings on 400k deployment raises solves on
4+ steps from 39.33% to 43.67% relative to the corrected
student. Wrong answers increase from 17.17% to 22.33%,
as more requests get a response. Fixed search at 1.25M
covers the single-pass learner on both clocks and scores
64.17%. The comparison uses one deployment per fit.

Outside replay of either learner's verified programs the
gain is 53.95% to **57.34%**. Learning prices alone on the
same solutions gets 66.33% overall. The extra 1.17 points
from also learning functions remain uncertain [−0.17, 2.58].
With indexed search and a larger budget the corrected
learner is still ahead, 69.50% versus 68.67% with one pass.
Fixed search reaches 66.00% at higher cost.
[Both budgets and controls](../reports/learning-value-20261221/practice-budget-dev.png) · [Breakdown](../hypotheses/traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget)

[Figure](../reports/learning-value-20261221/shorter-practice-dev.png) · [Record](../hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev) · [Commands](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

A forward learner that practises on a random half of the
questions can spend eight times as many attempts on new ones.
It goes from 70.84% at 10k to 73.63% at 80k while saving
12.01% CPU and 3.60% elapsed on excluded training sources.
At a 50k reference, halving practice depth on every request
raised 73.89% to 74.59%. Neither budget favored choosing
the half by estimated information and chance of solving.
[Comparisons including training and reuse](../hypotheses/traced-choosing-questions.md#less-practice-per-question-beats-the-chooser-2026-12-26-pacific)

### Learning backward steps, prices and functions without grades

On first encounters in the training stream, learning from ungraded
submissions and self-generated examples solves **71.86%**. A
forward-only learner with four times the attempts solves **69.28%**.
The difference is +2.58 points [1.64, 3.53], with 34.36% less CPU
and 20.55% less elapsed including discovery. Handwritten joins
remain competitive. These are online training results.

[Figure](../reports/learning-value-20261221/ungraded-steps.png) · [Record](../hypotheses/traced-learning-without-requests.md#online-comparisons-including-discovery-2026-12-25-pacific)

### The solver can learn backward search from forward executions

On traced training groups excluded from fitting, the solver learns to
recover missing arguments by solving problems it constructs itself.
Including discovery and a deployment, it reaches **75.60%** at 50k
attempts against **73.45%** for forward search at 200k, using 27.10%
less CPU and 7.70% less elapsed time. This comparison uses the earlier
engine without inner call caching and excludes shared price training.
Handwritten joins reach 75.69% at 50k. The integrated solver reproduces
the grades with caching. Restricting it to learning inverses for familiar
operations closes the gap with 25% more attempts. Dev transfer is open.

[Figure](../reports/learning-value-20261221/inverse-scope.png) · [Comparisons and limits](../hypotheses/traced-synthesizing-inverses.md#does-the-learner-need-the-extra-inverse-operations) · [Future work](STATUS.md#future-work)

## Knowing when a branch cannot work

On typed lists a chain of deterministic itemwise
functions can never separate equal values. **Drop
the branch when the answers must differ.** With
learned inverses at 256 calls this improved
39.38% to **42.59%** while saving 7.76% CPU and
7.37% elapsed. After changing destinations on
the same starting inputs, solve rate rose from
38.76% to **42.34%**, using 4.58% less CPU and
1.22% less elapsed. These comparisons include
practice, fitting and replay. Both sides already
prepare the goal once. A program with another
operand available can regain a distinction.

[Figure](../reports/learning-value-20261221/stopping-a-unary-search.png) · [Experiment](../hypotheses/traced-preserving-distinctions.md#the-public-solver-preserves-every-search-decision) · [Example](GUIDE.md#keep-the-differences-the-answer-needs)

## Learning when to postpone a call

A typed solver can remember how a function
acted on an individual item in an earlier
request. If the same item now needs a different
answer, that call could still help but it needs
another step. [Waiting to try it](../hypotheses/learning-when-a-call-cannot-finish.md#remembered-mismatches-improve-forward-search-at-lower-cost)
improved forward search from 36.91% to 38.92%,
with 5.49% less CPU and 2.73% less elapsed time.
On changed destinations it improved 35.69% to
37.38%, with 2.42% and 1.25% less respectively.
The learner started fresh in each stream. Both
comparisons include learning and checking.
The first comparison **with learned inverses**
favored spending more on search, 42.82% vs
41.54%. [Full cost comparison](../reports/learning-value-20261221/paying-for-remembered-mismatches.png).

## Learning to work backward from wasted search

**Keeping track of which actions undo each other improves
first-encounter solve rate from 44.95% to 51.40% on typed
lists.** On chains at least four steps long the rate moves
from 14.33% to 24.46%. Both learners start with equal prices
and update from their own submissions. Reversal learns from
failed paths too. When an action undoes another often enough,
try it from the goal, verify forward and join to any path
that arrives at this predecessor. Both directions share 1024
calls, including suffix replay on the actual meeting state.
Job CPU falls 9.11%, elapsed 8.02%.

Replace every goal, keep the roots and start again. The
result is 44.13% to 50.78% with 10.02% less CPU and 10.74%
less elapsed. Giving forward search 25% more calls reaches
46.15%. The comparison uses the discovery split of
`deep-corpus-v2` with the typed `wl-core-v1` basis.

[Figure](../reports/learning-value-20261221/undo-checked.png) · [Experiment and controls](../hypotheses/learning-to-undo-search.md#replaying-at-the-meeting-point)

## The same update on two machines

**A [small online learner](../experiments/search_prices.py)
improves both searches when it trains on its own first answers.**
On typed lists with a type-based lower bound, it learns
action costs from an empty history and improves 42.02%
to 44.95%. It uses 8.59% less total CPU and 7.92% less
elapsed time than uniform search with 25% more attempts.
Changing every target and starting again gives 41.54%
to 44.13% at lower cost. The smaller budget evidence is
mixed. [Counting actions alone](../hypotheses/search-learning-across-machines.md#what-counting-alone-explains)
reaches 44.06% and 42.70% at the larger budget. The extra
gain from conditioning on the question is uncertain after
matching cost. These are discovery streams. The learning algorithm
transfers and each machine trains separate weights.

[Figure](../reports/traced-open-search-20261220/portable.png) · [Comparison](../hypotheses/search-learning-across-machines.md#a-common-estimator-on-both-machines) · [Usage](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

## Changing the vocabulary while solving

**An online solver can invent functions and learn to reuse them
after discarding each answer.** It tracks frequent expressions,
expands new calls in the next answer and updates from that
path alone. On first encounters with equal initial prices,
the shape and equality learner improves 70.11% to 71.20%
(+1.09 points [0.56, 1.63]) when it can also introduce
functions. It uses 2.97% less total CPU. The given fixed
prices reach 69.80% with twice the attempt budget and
more work on both clocks.

The standard features give 71.28% online. Freezing that learner
on traced dev at 20 ms gives 57.17% vs 50.36% fixed, using
9.70% less solver CPU and 13.57% more whole evaluation CPU.
Learning only prices reaches 56.89%. For that snapshot
and deadline, the incremental benefit is uncertain.

**Updating once more after the last ungraded submission**
and using a longer search gives 68.11% on dev vs 66.67%
for the price learner given 25% more attempts. The difference
is +1.44 points [0.12, 2.81]. Including the cost of the
training stream, the solver with new functions saves
10.24% CPU, 7.39% elapsed and 11.69% VM calls. At equal
attempt caps the new functions cost more time. The final
update in isolation has an uncertain effect.
[Cost comparison](../reports/traced-open-search-20261220/export.png) · [Paired results](../hypotheses/streaming-function-discovery.md#functions-against-a-more-expensive-price-learner)

[Figure](../reports/traced-open-search-20261220/growth.png) · [Record](../hypotheses/streaming-function-discovery.md) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

### Learning functions without solutions or grades

The learner received visible requests in a shuffled order
derived from ID alone. It kept its own matching programs
as examples. On [traced dev](../hypotheses/traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
the frozen function learner reached **64.50%** against
**63.06%** for price learning with 25% more search,
a gain of 1.44 points [0.11, 2.80]. Wrong answers fell
from 22.06% to 19.06%. Including practice, the function
learner saved 10.10% CPU and 8.73% elapsed. Against
handcrafted search at 63.17%, the difference was
+1.33 [−1.12, 3.76].
[Figure](../reports/learning-value-20261221/requests-alone-dev.png)

On [excluded training sources](../hypotheses/traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems),
waiting until deployment to call learned functions
retains **91.46%** of the improvement. With identical
practice answers, enabling calls improves 73.79% to
75.01%, +1.22 points [0.58, 1.88]. Enabling them
during practice too adds 0.11 [−0.34, 0.58] at 75.13%.
Waiting has no cost advantage.
[Figure](../reports/learning-value-20261221/when-functions-help.png)

[Checking old programs and single function calls](../hypotheses/traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
leaves a gain of **0.63 points** [0.07, 1.21] where neither
works on excluded sources. The corresponding contribution
on dev is +1.00 [−0.17, 2.21]. In one example the learner
used an invented doubling operation on the smaller of two
inputs. Direct application of its learned functions to
the original inputs could not solve the request.
[Figure](../reports/learning-value-20261221/beyond-direct-reuse.png)

[Restricting new functions to the original inputs](../hypotheses/traced-calling-learned-functions.md#operating-on-original-inputs-retains-most-of-the-gain)
leaves 74.88% vs 75.01% unrestricted, with little
change in cost. Requiring a learned call to come
last in forward search drops the score to 72.84%.
A call can then displace another expression with
the same value that could have continued. [Letting
the other expression continue](../hypotheses/traced-calling-learned-functions.md#a-second-route-restores-most-of-the-loss)
recovers 70.15% of the loss, to 74.36%. A gap of
0.65 points [0.16, 1.17] remains.
[Figure](../reports/learning-value-20261221/calling-functions.png)

[Learning just adjacent operations and repeated arguments](../hypotheses/traced-inventing-small-functions.md#adjacent-operations-retain-much-of-the-gain)
reaches **74.85%** on excluded sources, against 73.97%
for whole answers made callable. It retains 86.67% of
the full gain over prices and uses 56.29% less numeric
state for tracking candidate functions. Total times
barely change. The interval still allows more than half
a point lost against the full learner.
[Figure](../reports/learning-value-20261221/parts-of-answers.png)

[Repeating arguments or supplying constants](../hypotheses/traced-inventing-small-functions.md#repeated-arguments-and-constants-account-for-most-of-the-gain)
accounts for **80.67% of the solve gain** on excluded sources.
For example, making `x + x` a function removes the choice
of a second argument. Across orders for enabling the groups,
these functions contribute +0.98 points [0.47, 1.52] out
of +1.22. On longer problems, ordinary composition contributes
+0.94 [0.07, 1.83] out of +1.69. Keep both capabilities.
[Figure](../reports/learning-value-20261221/arguments.png)

[Treating earlier inventions as single operations](../hypotheses/traced-inventing-small-functions.md#pairing-earlier-inventions-matches-full-induction-within-half-a-point)
lets the learner build larger functions from adjacent
pairs. It learned to halve a sum and later applied
that function to a list of absolute values.
This reaches **75.26%** vs 75.13% for full induction
on excluded sources, +0.13 [−0.26, 0.52], at similar
cost. Peak numeric statistics shrink by 40.82% but
final statistics grow by 18.31%. The capacity is
unchanged. The primary comparison of combining both
rules against expanding first was inconclusive.
[Figure](../reports/learning-value-20261221/building-on-inventions.png)

[Giving the neighbor rule a quarter of the candidate
capacity](../hypotheses/traced-inventing-small-functions.md#pairing-neighbors-passes-the-smaller-memory-test)
saves **59.46% of peak and 26.33% of final numerical
state**, scoring 75.22% against 75.13% for the original
full learner on excluded sources. This measures learning
statistics. The smaller table on its own explains most
of the peak saving. There is no clear speed difference.
[Figure](../reports/learning-value-20261221/smaller-invention-table.png)

[On traced dev](../hypotheses/traced-inventing-small-functions.md#capacity-saves-memory-on-dev-but-the-accuracy-test-is-inconclusive)
the smaller neighbor learner saves **59.38%** of peak
and **53.45%** of final numerical state. It reaches
**64.39%** vs 64.67% at covered cost, −0.28 points
[−0.92, 0.38]. A larger loss than half a point is still
possible. Lowering capacity alone saves as much peak
state. [Figure](../reports/learning-value-20261221/smaller-invention-dev.png)

### Evaluating only the arguments a backward step needs

On [excluded training programs](../hypotheses/traced-refining-examples.md#deferred-work-pays-for-a-longer-search),
finishing partial computations only as far as
requested preserved every decision while saving
13.35% CPU and 11.60% elapsed, including training.
Spending part of the savings on 125k attempts
raised **75.13% to 75.45%**, +0.32 points [0.16,
0.51]. Wrong answers rose from 17.65% to 17.81%.
Both sides used learned inverses.
[Figure](../reports/learning-value-20261221/paying-for-backward-requests.png)

On [traced dev](../hypotheses/traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev),
the same change preserved **64.50%** and saved
15.51% CPU and 13.92% elapsed at 100k. Spending
part of that saving on 125k raised solves to
**64.94%** (+0.44 points [0.11, 0.81]) with 6.15%
less CPU and 6.03% less elapsed. Errors rose
from 19.06% to 20.11%. At covering median budgets,
learning functions beats learning prices alone
by 1.89 points [0.51, 3.32]. The gain over handcrafted
search is uncertain (+1.44 [−1.05, 3.94]).
[Figure](../reports/learning-value-20261221/backward-requests-dev.png)

A [replay audit](../hypotheses/traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev)
places **1.44 points [0.22, 2.73]** of the 1.89
outside the reach of unchanged practice programs
or single learned calls on any original inputs.
In 93.62% of the wins there, a learned function
was combined with other operations. The share
of the gain outside direct reuse is estimated
at 76.47%, with a majority still uncertain.
[Figure](../reports/learning-value-20261221/composition-on-traced-dev.png)

[Waiting until an operation can afford an input](../hypotheses/traced-refining-examples.md#type-delays-transfer-to-dev-but-more-search-barely-changes-solves)
preserves **64.94%** with another 8.73% CPU and
6.87% elapsed saved at 125k on traced dev. 150k
fits the old budget in every practice order but
adds only 0.11 points [−0.11, 0.34] in solves
and 0.44 [0.17, 0.76] in wrong answers. All
controls get the same scheduling improvement.
[Figure](../reports/learning-value-20261221/delaying-work-dev.png)

The [verified learner on traced dev](../hypotheses/traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
keeps **67.50%** at 400k with **18.17% less CPU
and 15.41% less elapsed** than the original schedule
for the same learner. With the same optimizations,
fixed search at 1.25M reaches 64.17%, a gap of
3.33 points [1.17, 5.57]. Learning prices alone
at 500k reaches 66.50%. The extra point from
adding functions is uncertain [−0.34, 2.45].
Both comparisons pay for practice where used.
[Figure](../reports/learning-value-20261221/verified-work-dev.png)

[Selective verification during practice](../hypotheses/traced-selective-verification.md#same-dev-answers-with-less-verification-work)
preserves **67.50%** and the same fitted arrays with
**10.08% less CPU and 8.46% less elapsed** on top of
both scheduling changes. These are whole-job timings
with native builds cached. Python had to check at least
one pair for 1.66% of practice submissions. The ordinary
grader still scored every deployment.
[Figure](../reports/learning-value-20261221/selective-verification.png)

At a [smaller job budget on traced dev](../hypotheses/traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583),
spending the saving on 100k search instead of 50k
raises **63.50% to 65.83%**, +2.33 points [+1.21, +3.65]
with 5.50% less CPU and 3.73% less elapsed. Wrong answers
rise from 17.83% to 19.33%. A cold compile of the extra
interpreter can erase the wall time saving. Prices alone
at 100k give 65.50%. The online learner without grades
at 200k gives 65.33%. The differences between these
learners are uncertain.
[Figure](../reports/learning-value-20261221/selective-budget-dev.png)

At that 100k budget on reused traced dev, [spending
the savings on additional questions](../hypotheses/traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
raises **65.83% to 67.83%**, +2.00 points [+0.54, +3.49],
with **3.00% less CPU and 2.66% less elapsed** across
practice, fitting, search and grading. For length 4+
the improvement is 41.00% to 43.67%. Wrong answers rise
from 19.33% to 20.67%. The learner verifies promising
early answers during practice. In deployment it predicts
when to accept an early answer, tries indexed loops and
fits final formulas. Waiting on early answers reaches
67.67% at its own covered limit. The extra questions
give the clearest gain relative to direct prediction.
[Figure](../reports/learning-value-20261221/more-solves-in-a-short-traced-job.png)
The [public commands](GUIDE.md#learn-when-to-accept-an-early-answer)
[reproduced every program](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
and saved 4.12% CPU and 3.28% elapsed against the simultaneous
ordinary run. Medians fit the tighter historical budget.
One repeat exceeded historical CPU by 0.04%.
A [later run with shorter practice as a control](../hypotheses/traced-sampling-deep-practice.md#full-practice-still-leads-on-reused-dev)
again solved **67.83%**, saving 3.53% CPU and 2.39%
elapsed vs simultaneous ordinary on medians. This time
the full job exceeded both historical clocks by over
10%. Letting a student finish practice saved time
but solved 67.33% even after spending the savings.
A [surcharge learned from input reads](../hypotheses/traced-pricing-tree-inputs.md#the-surcharge-ties-the-original-learner-on-reused-dev)
tied **67.83%** at 150k on reused dev, using 2.75%
less CPU and 1.97% less elapsed than original 175k.
At equal attempts it cost more on both clocks.
[Figure](../reports/learning-value-20261221/paying-for-reads-on-traced-dev.png)

With a cached build, [translating the inner loops](../hypotheses/traced-specializing-execution.md#on-reused-dev-the-faster-learner-keeps-the-same-successes)
kept the same programs at **67.83%** with **13.86% less
CPU and 11.73% less elapsed** for the full job. With
one build per engine it took 44.93% longer. Spending
the warm savings on search reached 68.00% against
65.67% with longer fixed search at the same median
ceiling. The gain over 67.83% was uncertain and wrong
answers rose 0.50 points.
[Figure](../reports/learning-value-20261221/faster-loops-on-traced-dev.png)

The [public register compiler](../hypotheses/traced-specializing-execution.md#the-public-loop-compiler-saves-time-even-after-a-build)
reused the same loop body across changing input values.
With [`--compile-loops`](GUIDE.md#learn-when-to-accept-an-early-answer)
on practice and deployment the entire 175k learner kept
**67.83%** solved with **16.17% less CPU and 13.46%
less elapsed** against the original in the same comparison.
With one search build charged per procedure the savings
were 15.06% and 8.13%. Every submitted program matched.
[Figure](../reports/learning-value-20261221/compiled-loops-in-the-public-solver.png)

**When to stop.** On reused traced dev at 200k,
[predicting early exits on dev](../hypotheses/traced-pricing-answers.md#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget)
kept exactly the same **67.00%** solved as waiting
until the end while saving **6.73% CPU and 5.38%
elapsed** across practice, fitting and deployment
including grading. Hand-priced search at 600k cost
more and solved 63.33%. At the smaller 100k job
budget, 175k with prediction solved 66.50%. Its
advantage over 65.83% with ordinary learning is
uncertain. Wrong answers rose from 19.33% to
20.33%. [Comparison](../reports/learning-value-20261221/paying-for-early-answers-on-dev.png)
The [public implementation](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings)
reproduced every answer. At 200k the savings were
11.00% CPU and 10.73% elapsed in deployment, 6.31%
and 4.20% overall. At 100k, probing operation types
during practice alone preserved 65.83% at 8.97% less
CPU and 6.94% less elapsed overall.

The [preconditioned price fit](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
gave identical submissions on both traced dev jobs.
At 100k it preserved **65.83%** with 3.51% less
CPU and 18.02% less elapsed. At 400k it preserved
**67.50%** with 1.90% less CPU and 11.72% less
elapsed. Both include practice and grading. Spending
the savings on 110k left solves unchanged and
increased wrong answers from 19.33% to 19.83%.
[Figure](../reports/learning-value-20261221/dev-price-fit.png)

[Reserving 10% on list requests](../hypotheses/traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain)
for a filter or an indexed item after an ordinary
miss reached **66.33%** at 100k versus **65.83%**
for ordinary 105k. It used 0.82% less CPU and 0.96%
less elapsed including practice. Wrong rose from
19.67% to 19.83%. The solve gain of 0.50 points
[−0.34, 1.38] is uncertain. Keep it optional.
[Figure](../reports/learning-value-20261221/reserve-on-dev.png)

[Fitting one last formula to existing computations](../hypotheses/traced-finding-an-output-transformation.md#the-formula-adds-half-a-point-on-reused-traced-dev-with-an-uncertain-gain)
after a miss with that reserve took independent
solves from **66.33% to 66.83%** at 100k. Wrong rose
from 19.83% to 20.17%. Both median costs were within
1% of the control and the solve gain of 0.50 points
[0.00, 1.15] is uncertain on reused dev.
The [public replay](../hypotheses/traced-finding-an-output-transformation.md#public-replay-and-the-cost-of-five-percent-more-search)
matched, but an additional 5% of attempts brought the
control to 66.67% and narrowed the lead to 0.17 points
[−0.52, 0.91]. Keep the option off by default.
[Figure](../reports/learning-value-20261221/final-formula-on-dev.png) · [Longer control](../reports/learning-value-20261221/public-final-fit.png)

[Giving every solver the reserve and final fit](../hypotheses/traced-finding-an-output-transformation.md#prices-alone-tie-the-full-learner-on-reused-dev)
left **66.83%** on reused dev for both learned
prices alone at 105k and prices with functions
at 100k. Each solved 1.67% of requests missed
by the other. Fixed search at 500k used 110.29%
of full CPU and 97.22% of elapsed. It solved
65.67%, an uncertain gap, with 24.00% wrong vs
20.17% for full learning and 21.50% for prices.
[Figure](../reports/learning-value-20261221/learning-cost-on-dev.png)

[Sharing an earlier answer within a batch](../hypotheses/traced-reusing-answers.md#sharing-misses-the-target-on-traced-dev)
at 100k with the 10% reserve reached **66.83%** on
reused dev versus 66.67% independently at 125k.
The 0.17-point gain [−0.65, 1.07] missed the target.
Sharing saved 4.92% CPU and 0.64% elapsed. It needs
other visible requests on the same inputs. Keep
independent evaluation as the reference.
[Figure](../reports/learning-value-20261221/sharing-on-dev.png)

[Learning when to accept an early answer](../hypotheses/traced-pricing-answers.md#the-predictor-saves-deployment-time-on-dev-and-preserves-the-same-successes)
on a separate 200k dev comparison preserved the same
67.00% successes while saving 12.08% CPU and 11.78%
elapsed in deployment. Including training cuts those
savings to 6.52% and 4.67%. At the smaller budget
above, 66.33% vs 65.83% was inconclusive.
[Figure](../reports/learning-value-20261221/predicting-dev-exits.png)

### Learning from submissions during use

On traced training streams excluded from initial practice,
[one update](../hypotheses/traced-learning-during-service.md#continued-learning-beats-a-longer-frozen-search)
beat giving the frozen solver 10% more attempts. Solve rate
rose from 71.72% to 72.45%, +0.73 points [0.27, 1.19], and
wrong answers fell from 19.73% to 19.16%. Both started with
20.95% of full practice. Updating used 5.82% less CPU and
2.70% less elapsed time. More extensive preparation still
did better at 73.71%. [Changing primitive prices and updating
reusable functions](../hypotheses/traced-learning-during-service.md#an-update-helps-through-both-prices-and-functions)
both helped. [Enabling new functions](../hypotheses/traced-learning-during-service.md#new-functions-account-for-most-of-the-library-gain)
contributed 0.41 points [0.15, 0.69] to the 0.46 point
library effect at equal search limits.
[Budget comparison](../reports/learning-value-20261221/learning-or-more-search.png) · [Interventions](../reports/learning-value-20261221/new-functions.png)

### What transfers between requests?

**Saving the first search changes the comparison.**
On [unrelated training requests](../hypotheses/traced-unfinished-requests.md#public-retry-reproduces-the-decisions-and-pays-its-way),
start at 10k, learn from first submissions and retry
unanswered questions at 25k with the updated model.
Keeping past function evaluations gives **71.32%**
against 69.85% for one 25k pass, +1.47 points [0.89,
2.05], with 14.90% less CPU and 5.40% less elapsed.
Peak memory grows from 156 to 570 MiB. Responses
can wait until practice finishes. The [updated policy](../hypotheses/traced-unfinished-requests.md#updating-the-retry-policy-beats-working-longer-with-the-old-one)
beats giving the original policy a 30k retry by 1.57
points [1.10, 2.06] with the same evaluations available.

[Reviewing earlier submissions](../hypotheses/traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers)
at their original limit and keeping only answers found
sooner reaches **72.19%**, with 15.70% wrong. A single
30k pass gets 70.57% with 16.30% wrong at covering cost.
Compared with extending retries on unanswered questions,
review gains just 0.37 points on solves but 1.86 [1.25,
2.50] on solves minus errors.
[Public command](GUIDE.md#resume-the-traced-learning-experiments) · [Whole job](../reports/learning-value-20261221/public-live-queue.png) · [Isolating learning](../reports/learning-value-20261221/learning-while-waiting.png)

[Making decisions earlier](../hypotheses/traced-unfinished-requests.md#closing-the-queue-early-loses-much-of-the-gain)
saved 58.12% of peak memory but cost 1.36 points on
the same training workload. [Waiting for the final policy
and recomputing](../hypotheses/traced-unfinished-requests.md#retaining-the-question-is-sometimes-enough)
preserved the answers. Recomputing reduced peak memory
74.07% at a cost of 15.89% more CPU and 11.04% more
elapsed. Full review still beat a 40k one-pass learner
by 0.93 points [0.34, 1.53].
[Memory and delay](../reports/learning-value-20261221/bounding-the-wait.png) · [Recomputation](../reports/learning-value-20261221/remembering-the-request.png)

**In earlier runs without reuse, a later answer could help on a harder question that
arrived earlier.** On a training workload with at most
one request per generating program, the same 50k retry
solved 8.78% of outstanding requests with the original
policy and 18.24% with the final one. The whole job
gained 1.25 points [0.79, 1.74] from switching policies.
Against one longer first pass at a covering cost the
change was just +0.02 [−0.66, 0.70]. A shorter retry
without retention beat a single pass only in the full batch, which also
contains related requests. [An earlier cutoff](../hypotheses/traced-unfinished-requests.md#no-clear-gain-from-delaying-unrelated-work)
gave a similar result, +1.19 [0.59, 1.81] in the full
batch and +0.46 [−0.12, 1.05] without repetition.
On [typed lists](../hypotheses/traced-unfinished-requests.md#learning-helps-on-the-second-machine-but-the-restart-costs-too-much)
the updated learner also improved the retry, and one
longer initial pass was cheaper and solved more.
[Figure](../reports/learning-value-20261221/unrelated-retries.png) · [Learning and scheduling](../hypotheses/traced-unfinished-requests.md#transfer-survives-removing-relatives-the-scheduling-win-does-not)

**Skills can help each other.** After the solver practised
requests for list outputs, it improved from 73.90% to
75.70% on new requests from its earlier subject, other
outputs. The gain of 1.80 points [0.99, 2.66] required
additional practice. The [primitive prices and learned functions](../hypotheses/traced-remembering-skills.md#a-new-subject-helps-through-both-prices-and-functions)
contributed 0.89 and 0.92 points respectively. In the reverse
direction the change was +0.40 [−0.49, 1.27]. A separate
[matched comparison](../hypotheses/traced-remembering-skills.md#switching-subjects-helps-but-so-does-staying)
found no clear advantage of switching subjects over
continued practice on the first one. Both comparisons
use frozen models on excluded training sources.
[Figure](../reports/learning-value-20261221/transfer-back.png) · [Transfer and order](../hypotheses/traced-remembering-skills.md#practising-the-other-subject-helps-on-return)

**When partners have trained independently, combine their
statistics.** On the same training folds the combined solver
reached 74.90%, compared with 73.57% when routing each
request to its specialist with 10% more search. The gain
was 1.33 points [0.69, 1.99]. Errors declined from 19.01%
to 18.09%. Total CPU fell 3.02%, elapsed 0.33%. Pooling
improved the prices of familiar actions. Access to new
definitions alone had an uncertain effect. From scratch,
joint practice cost less. The [merge command](../experiments/traced_fragments/merge.py)
reproduced the frozen models from saved statistics.
[Routing](../hypotheses/traced-merging-skills.md#sharing-beats-live-routing-at-covered-cost) · [Smaller exchange](../hypotheses/traced-merging-skills.md#send-counts-first-and-request-details-for-the-winners) · [Figure](../reports/learning-value-20261221/sharing-or-routing.png)

### Teaching a solver with fewer operations

A pupil missing 20.59% of the original choices
reached **68.00%** on excluded training groups,
within a point of its teacher at 68.37%. It got
input and output examples for missing functions
and fitted prices for when to use them. It had
the same underlying machine. The missing operations
were selected for apparent recoverability. Independent
practice reached 66.41%, or 67.40% with enough extra
search to cover the handoff. The remaining +0.60
points [−0.34, 1.55] are uncertain.
[Costs and comparisons](../hypotheses/traced-teaching-by-example.md#a-smaller-language-recovers-most-of-the-gap-to-the-teacher) · [How one lesson unlocked another](../reports/learning-value-20261221/using-an-earlier-lesson.png)

## Traced values — learning without an answer archive

**Starting all operations at equal price, learning from first
submissions improves 62.93% to 69.57%** on shuffled training
groups outside tune. A ridge update uses 0.613 MiB of feature
statistics, with 27.54% less total CPU and 16.87% less elapsed
than keeping prices fixed. Read costs and the execution
language stay the same. Replaying answers and discovering
functions reaches 69.85%. The standard starting table
helps both approaches. With that table ridge reaches
71.26% vs 69.80% for fixed search given twice the attempt cap,
using 20.36% less CPU and 11.01% less elapsed. All answers
count on first encounter and no grade enters the update.

[Updating earlier](../hypotheses/traced-stream-statistics.md#earlier-updates-help-from-an-equal-start)
and doubling the amount of history before each update raises
69.57% to [70.73%](../reports/traced-open-search-20261220/doubling.png)
when starting from equal prices. This saves 3.13% CPU and
0.98% elapsed. With the given starting table there is
little change in accuracy at a higher cost.

Freezing the 0.613 MiB learner halfway and applying it to dev
at 20 ms gives 56.44% vs 40.94% for the equal starting prices
and 50.50% for the standard table. It saves 8.62% of solver CPU
vs the latter but costs 13.71% more CPU including startup and
grading. Starting the learner itself at the standard prices
gives 56.22%, an inconclusive difference.

[Using only shape and equality](../hypotheses/traced-relational-transfer.md#transfer-of-the-halfway-snapshot)
in the predictor takes 0.319 MiB. It reaches 69.35% online
vs counting at 66.57% with 6.25% more attempts. On frozen
dev at 20 ms it retains [66.19% of the gain](../reports/traced-open-search-20261220/relations.png)
over the given fixed prices, below the 70% target.

[Stream](../reports/traced-open-search-20261220/neutral.png) · [Transfer](../reports/traced-open-search-20261220/fixed-memory.png) · [Details](../hypotheses/traced-stream-statistics.md#what-the-initial-prices-buy)

## When to keep what search has learned

Keeping memory on a new random block improves 69.30% to 73.49%
with 7.47% less total CPU. Changing from non-list to list goals
loses 1.84 points, even though the reverse direction gains 1.51.
Clearing only the function table leaves most of the loss.

Resetting when most new requests exceed the old feature ranges
predicts that asymmetry. It fails on a new partition by number
of inputs. Every incoming batch triggers a reset, yet retaining
memory would improve 70.37% to 71.94% with 5.55% less CPU.
[Discounting earlier experience](../hypotheses/traced-stream-learning.md#discounting-old-evidence-helps-one-direction-and-hurts-overall)
recovers the loss on entering the list block, yet trails full
retention 71.19% to 72.03% across the mixture of partitions.
These are paired training streams outside tune. No grades enter
the learner. Costs include both blocks and learning.

[Figure](../reports/traced-open-search-20261220/retention.png) · [Results](../hypotheses/traced-stream-learning.md#transfer-depends-on-direction)

## Traced values — learning during search

**Learning from the first answer pays for itself.** On shuffled
training problems outside tune, the solver starts with fixed prices
and learns from all submissions without seeing grades. It averages
71.65% at 50k attempts, compared with 68.44% for fixed search
at 75k, the nearest larger control that covers both CPU and elapsed
time. Even at 100k, fixed search reaches 69.80%. Learning gains
1.85 points (+0.60 to +3.12) against that control, with 23.56%
less CPU and 10.48% less elapsed. Both clocks include grouping,
grading and fitting. Each problem counts only on its first encounter.
Conditional prices account for most of the gain.

[Figure](../reports/traced-open-search-20261220/stream.png) · [Record](../hypotheses/traced-stream-learning.md#learning-on-first-encounters-across-shuffles) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

## Traced values — learning to order stack fragments

**At 20 ms per task, traced dev improves from 50.3% to 57.5%**
(+7.2 percentage points, paired 95% interval +4.6 to +9.9).
Only the word prices change. The solver learns them from its own
verified training programs. Across timing repeats the gain ranges
from 7.0 to 8.7 points. On tasks no complete training program can
solve, the first comparison gains 6.3 points. Training on KodCode
alone gains 5.1–5.7 points on CodeI/O and handwritten tasks.
World-v3 dev shows no consistent benefit.

At 10k attempts the policy solves 59.8%. A 15k fixed control uses more
CPU and wall time and solves 54.0%. At 4+ reference steps the gap is
5.7 points. The two training passes take 46.62 s. Charging training to
a single dev pass eliminates the advantage, even with a cheaper fit.

At 50k the change from 59.5% to 62.7% falls short of the predicted
4 points. With list decomposition and 1M attempts the policy reaches
**66.5%**, or 66.2% with an additional 1.5 s deadline. Fixed costs give
65.3% at 1M and 65.5% at 1.5M. The large-budget gaps are inconclusive.
The test split remains locked.

**Delayed execution and learned functions reach 64.83% with 6.7%
less solver CPU** than the earlier 62.67% result. Delaying evaluation
alone saves 30% with the same programs at 50k attempts. Increasing the
cap to 75k with the learned functions gains 2.17 points (+0.31 to
+4.13) in this secondary comparison. At 20 ms the new method scores
58.50% vs 50.67% fixed with the same engine. Its gain over the
earlier learned solver is smaller and uncertain (+1.33 points,
−0.63 to +3.32). These figures assume a fitted model.

[Accuracy and solver cost](../reports/traced-open-search-20261220/delayed.png) · [Replication](../hypotheses/traced-open-search.md#delaying-execution-on-traced-dev)

[Compute and training](../reports/traced-fragment-search-20261220/costs.png) · [Deadlines](../reports/traced-fragment-search-20261220/deadlines.png) · [Transfer checks](../reports/traced-fragment-search-20261220/figure.png) · [Record](../hypotheses/traced-fragment-search.md) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)

## Traced values — search, then train (600 traced dev tasks, three seeds)

BEST's search verified programs for 476 of 2,867 `stack_pbe_traced_v1` training tasks. Retraining BEST's recipe from scratch with them added, at matched rows and updates, lifts traced dev from **14.1% to 18.8%** (seeds 0–2: control 90 / 83 / 80, treatment 109 / 118 / 111): mean net +28.3 tasks against a registered bar of 10, ahead in every seed pair. Most of the gain is in short programs (80% in the three shortest step bands), and few gained tasks reuse a harvested program verbatim. Offering the same programs as a library without retraining gains 10 over BEST's 89.

A second round helps too. The retrained policy searches the training split again and finds 641 tasks. On the 2,344-task training split left after the test carve, the union of both rounds' labels (501 tasks) solves **19.3%** against **17.3%** for round one's labels alone (seeds 0–2: 118 / 113 / 117 against 108 / 103 / 100), a mean net +12.3 against the bar of 10.

[record](../hypotheses/traced-search-then-train.md)

Witnesses from a stronger search teach more. The Codex native search verified base-op programs for 1,911 of the 2,344 training tasks. Retrained on the 1,337 of them within BEST's depth of 48, BEST's recipe lets BEST's unchanged beam solve **23.3%** of traced dev (seeds 0–2: 138 / 141 / 140). That compares with 19.3% for round two's 501 own-search labels and 17.3% for round one's 366. Mean net is +23.7 and +36.0 tasks against a bar of 10, ahead in every seed pair, at fewer search executions than BEST. The arm had 2.7× round two's labels, so label count and label source are not separated.

[record](../hypotheses/traced-expert-witness-training.md)

## Certified coverage — M3, synthetic stack pairs, three seeds

Certified coverage, as registered, did not move over three cycles. Walker success rose in every branch over the frozen start policy: adaptive +0.039 to +0.052, control +0.061 to +0.065 and solved +0.062 to +0.070, as paired panel differences over seeds 0–2. The readout measures how well the refit P head is calibrated, not capability. A same-seed replicate moves it by 0.05.
[STATUS row](STATUS.md) · [novelty-reduction (#171)](../../issues/171) · [numbers](RESULTS_DETAILED.md#certified-coverage-m3-an-adaptive-attempt-selector-against-a-u-ranked-control-171)

## Stack PBE v4 — 220 behaviours, eval split 1,800 tasks

Held-out grading, one sample per task. "Sample 40" is the seed-17 eval sample;
it is the easy end of the split (median witness 26 ops against 40).
[report](../reports/stack-pbe-v4-baseline-20260901/README.md)

| solver | config | tasks | solved | wall (s) |
|---|---|---:|---:|---:|
| `gpt-6-astra` (via `codex exec`) | effort low | full 1,800 | **995 (55.3%)** | 33,487 (6 shards) |
| `gpt-6-astra` (via `codex exec`) | effort low / medium / high | sample 40 | **24 / 24 / 23 (60.0% / 60.0% / 57.5%)** | 606 / 661 / 840 |
| `claude-opus-5` (via `claude -p`) | effort low / high / xhigh | sample 40 | **17 / 20 / 25 (42.5% / 50.0% / 62.5%)** | 1,424 / 2,220 / 3,568 |
| `gpt-5.6-luna` | effort high | sample 40 | **15 (37.5%)** | 2,286 |
| `gpt-5.6-terra` (via `codex exec`) | effort high | sample 40 | 16 (40.0%) | 1,344 |
| BFS | 100,000 nodes | sample 40 | 6 (15.0%) | 3,917 |
| `qwen3:30b-a3b` (local, 4090) | 300 s deadline | sample 40 | 6 (15.0%) | 3,381 |
| BFS | 10,000 nodes | full 1,800 | 120 (6.7%) | 22,803 |
| beam 64 × depth 48, 1m next-op policy trained on v4 train | seeds 0 / 1, CPU | sample 40 | 7 (17.5%) / **10 (25.0%)** | 131 / 126 |

One solve per frontier arm and one BFS solve are the `aligned_matches`
sampler shortcut, so 24 (Opus xhigh), 23 (astra), 15 (terra), 14 (luna) and 5 (BFS) compute
the behaviour. BFS solves nothing at 6+ ops; qwen3 nothing at 16+. On the sample every
frontier arm solves 0 or 1 of 12 tasks past 40 ops, but on the full split
astra solves 214 of 840 past 40 ops (`median_floor`, 253-op witness, 17/40):
the sample's wall was the sample's. Astra memorises 714 of 1,800 (shown-only
94.9%), concentrated on flag-valued behaviours. Astra fits
the shown examples on 38–40 of 40 tasks and 15–16 of those are memorisations,
so shown-only grading would say 100%; its effort setting moved median
reasoning only 256 → 396 tokens per task, which is why the curve is flat.
Luna re-run through `codex exec` scores 12/40 against the API row's 15,
agreeing on 33 of 40 tasks (one-sample noise).
[codex-exec report](../reports/stack-pbe-v4-codex-exec-20260910/README.md)
Claude Opus 5 does spend its effort knob (median thinking 526 → 1,400 →
1,962 tokens per task, high above low on 38 of 40 paired tasks) and the curve
rises 17 → 20 → 25; every gain is a 12–49-op behaviour, the twelve tasks past
40 ops stay at 0–1 solved, and at xhigh Opus solves the same tasks as astra
(agree 38/40 with astra high, none astra-only) at 12.5× the output tokens.
[claude-exec report](../reports/stack-pbe-v4-claude-exec-20260913/README.md)

**v3 anchor, same protocol on the 40-behaviour predecessor:** luna 30/40
(75.0%) on its sample 40, `gpt-5.6-terra` 377/440 (85.7%) on the full split,
BFS at 100,000 nodes 11/40 (27.5%). The frontier number **halves** from v3
to v4 luna-against-luna; search and the local arm fall by about the same
ratio.

## Stack PBE v4 — policy size (300-task eval cohort, 60 per witness-length bucket)

Next-op policies trained on v4 train, beam 64 × depth 48 with the #70 guard, two
seeds per arm; solve rate is the mean of two seeds over the CPU cells. CUDA
agrees on every task but one (10m seed 1, `negate_each`), which puts 10m at
6–10 at 0.033 there and its coverage at 0.180. Witness length is an upper
bound, not a certified distance.
[report](../reports/compute-optimal-mark28-20260903/README.md),
[compute-optimal-mark-28 (#101)](../../issues/101)

| witness length | 1m (655,836 params) | 2m (2,045,660) | 10m (6,288,412) | BFS 10,000 nodes, full split |
|---|---:|---:|---:|---:|
| 1–5 | 0.608 | 0.592 | 0.617 | 0.500 |
| 6–10 | 0.050 | 0.000 | 0.042 | 0.000 |
| 11–20 | 0.267 | 0.267 | 0.233 | 0.000 |
| 21–40 | 0.000 | 0.000 | 0.000 | 0.000 |
| 41+ | 0.000 | 0.017 | 0.017 | 0.000 |

Cost to clear the cohort, (coverage, total wall-clock): CPU 0.185 / 1,009 s,
0.175 / 1,374 s, 0.182 / 2,198 s; CUDA 0.185 / 887 s, 0.175 / 940 s,
0.180 / 1,074 s, for 1m / 2m / 10m. Per-execution AUC at 1–5 ops: 0.315 /
0.312 / 0.315. Every arm's validation CE bottoms at 0.925–0.976 at epoch 1 or 2
and rises after. Eleven of the cohort's 43 behaviours are ever solved at these
checkpoints; the longest verified solve is 10m seed 1's 22-op `capped_sum`, which
world-plus-v4-policy (#134) later verified, and the 44-op and 28-op solves the report
quotes are held-out-surviving shortcuts. Every arm here was selected at epoch 1 or 2;
the 1m arm retrained under the same recipe and searched at epochs 3–6 verifies 31-
and 40-op catalogue witnesses and up to 94 of 300 tasks, so at least the 1m rates
understate what its training reaches (`docs/STATUS.md`, Superseded).

## Stack PBE v4 — adding world-authored training data (300-task eval cohort)

The 1m policy above, trained on v4 train alone and with `stack_pbe_world_v3` train
added (world behaviours whose program or skeleton equals a v4 eval witness dropped,
model selection on the same v4 holdout), three seeds, searched at every epoch 1–6.
Verified solves of 300, mean of three seeds.
[report](../reports/world-plus-v4-policy-20260912/README.md),
[world-plus-v4-policy (#134)](../../issues/134)

| | v4 only | v4 + world | v4 + world, 156 `keep_below` carriers dropped |
|---|---:|---:|---:|
| holdout CE at the best-validation epoch | 0.954 | 0.858 | 0.871 |
| verified solves at the best-validation epoch (v4 only 1–2, v4 + world 2–4, dropped 2) | 52.3 | 86.0 | 62.0 |
| verified solves, mean over epochs 1–6 | 72.3 | 80.1 | 71.6 |
| verified solves at each seed's best epoch (chosen on the cohort) | 87.0 | 105.0 | 87.7 |

The search difference is one behaviour, `keep_below`, whose 6-op witness occurs
inside 156 world training programs and no v4 training program: summed over seeds and
epochs 1–6 it gains 186 solves against the cohort's net 141. 29 of the 43 cohort
behaviours are never solved by either arm. Dropping the 156 carrier programs
([keep-below-ablation (#136)](../../issues/136), third column) removes the search
gain (`keep_below` 7 solves over 18 cells, the other 42 behaviours level with v4 only)
and keeps 86% of the loss gain; dropping 156 world programs at random (one seed)
keeps 35%.

## `deep-corpus-v1` — learned solver against search (96 held-out tasks, 12 per distance 1–8)

[report](../reports/materialized-rollout-20260829/README.md)

| solver | solved /96 | distance 5–8 /48 |
|---|---:|---:|
| aligned-pair rollout policy, 90,374 params, beam 64 | **60** | **12** (7/12 at d5, 5/12 at d6, 0 at d7–8) |
| BFS at the policy's mean d5–8 spend (6,238 executions) | — | 1 |
| `opt-125m` SFT, k=64 | 14 | 0 |
