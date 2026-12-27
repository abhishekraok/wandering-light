# Can a pupil learn which demonstrations to ask for?

## Before choosing one short exam for each argument type

The [pupil](traced-teaching-by-example.md#the-ordinary-solver-learns-the-same-functions-and-saves-work)
can recover a large part of what a stronger
machine learned. It starts by running a teacher
on many inputs. What if only a few queries are
available for each new lesson? Can the pupil use
its **own** programs to pick them in advance,
before the identity of any teacher is known?

An example can separate two hypotheses if both
answer and disagree. Prefer examples that would
separate hypotheses left indistinguishable by the
previous questions. This uses the idea of
[tests that distinguish alternatives](https://users.dimi.uniud.it/~giuseppe.lancia/psdir/TestCover.pdf)
and [active learning by disagreement](https://www.cs.jhu.edu/~jason/papers/zhong%2Bal.arxiv22.pdf).
Here the alternatives are programs already
available to the pupil. They may all be wrong.
Use the selected inputs over and over for any
unknown function with the same argument types.

* Start with the smaller pupil and the original
  teacher `lost-ordinary-after`. Freeze the same
  fresh panel pairs and shuffled courses as
  `original0`, `original1` and `original2` of the
  previous study. Use the exact original
  assessment even for lessons with too few valid
  demonstrations. The common unlabelled inputs
  are supplied externally as in the earlier study.
  They were generated with the intact initial
  vocabulary and made available to every selector. No teaching on the new panel.
* Before querying any teacher, run every available
  nonconstant pupil operation on every compatible
  argument assignment including repeats, plus
  individual input reads. Collapse identical
  columns. Count pairs of programs that both
  return a result but disagree on an input.
  Greedily maximize that count, downweighting
  already separated pairs by 75% per separation.
  Compare first in shuffled order, highest valid
  coverage and highest static separation. Ties
  favor earlier examples. Do it once per input
  signature. The pupil receives only the answers
  to the selected questions. Charge for undefined
  answers too.
* Allow 4 or 8 teacher queries per lesson, with 8
  primary. Retain the full-panel version as a
  reference. Require varying defined answers to
  start, then use the ordinary count-and-call
  learner up to 25k proposals per lesson. Grade
  every submitted function on fresh inputs as in
  the earlier study. Measure recovery, erroneous
  submissions and teacher calls saved. Predict
  three points over random at 8, also beating
  highest validity and static separation. Over
  random alone warrants checking different
  teachers if the gain is at least three points
  on average and positive on all orders. Check
  a new language if this replicates. No claim of
  cheaper compute from fewer teacher calls alone.
  Training only. Under
  `checkpoints/learning-value-20261221/` use
  prefix `exa`, 2026-12-27 Pacific.

## The most disagreements give a biased exam

| Rule | Recovery at 4 | Recovery at 8 | Wrong at 8 |
|---|---:|---:|---:|
| Shuffled | **71.98%** | **80.92%** | 9.18% |
| Most valid | 57.00% | 59.90% | 17.63% |
| Most disagreements | 48.79% | 57.25% | 23.67% |
| Discount earlier disagreements | 65.22% | 74.64% | 16.91% |

At eight queries the greedy choice lost to shuffled
examples in every order. It elicited answers to
91.55% of lessons, compared to 90.10% for shuffled.
The main failure was choosing an incorrect function.
The full version reproduced earlier programs and
grades with 91.30% recovery **over all lessons** and
1.93% wrong. The earlier 90.62% concerned inventions
only. The short versions used 1.64% or 3.29% of
teacher calls. Accepted functions count as wrong
if fresh variation is insufficient to confirm
them. Assessment was available on 99.28%.

See `launch/exa.py`, `launch/exacheck.py`,
`exa-choices.json`, `exa-frozen.json`,
`exa-report.json`, `exa-fit.log` and
`exa-check.log`. 2026-12-27 Pacific.

### Before covering the different ways programs can agree

Seeking disagreement may omit situations where
two routines agree. Cover the input space using
the partition each input induces on the pupil's
programs. This uses [facility location](https://submodlib.readthedocs.io/en/latest/functions/facilityLocation.html)
for representative selection.

* Keep the pupil alternatives, pool, teachers,
  budgets and scoring above. Describe each input
  by the behavior of every pair of operations.
  Record agreement, disagreement or at least one
  missing. Similarity between inputs is the share
  of matching descriptors. First maximize average
  similarity to all inputs. Then greedily maximize
  improvement in similarity to the nearest selected
  representative.
* Compare with choosing the input least like its
  nearest representative after the same start.
  Also try greedy test cover with no credit for
  repeated disagreements, and coverage of both
  first agreement and first disagreement. Break
  ties by original order. Use shuffled and discounted
  selection above as controls. Predict representative
  selection beats shuffled by three points at eight
  queries. Require that margin and an advantage
  in each order for any rule to proceed to new
  teachers. No repeated tuning of the geometry.
  Prefix `exb`, 2026-12-27 Pacific.

## Covering input space helps a little

| Rule | At 4 | At 8 | Wrong at 8 |
|---|---:|---:|---:|
| Shuffled | 71.98% | 80.92% | 9.18% |
| Representative | 73.91% | 83.33% | 7.49% |
| Farthest | 63.04% | 80.19% | 9.42% |
| First separation only | 64.73% | 84.78% | 8.94% |
| Both outcomes | 51.93% | 71.50% | 17.87% |

The representative set gained 2.42 points with
eight teacher calls, below the requested three.
First separation covered the most lessons on
average there. The changes by order were +12.32,
0.00 and −0.72 points. No rule cleared both
requirements. Stop before a new teacher. All
rates include the original missing operations and
the new inventions. See `launch/exb.py`,
`launch/exbcheck.py`, `exb-choices.json`,
`exb-frozen.json`, `exb-report.json`,
`exb-fit.log` and `exb-check.log`.
2026-12-27 Pacific.

## Before asking a question about this particular lesson

The first exam asks the same questions for any
lesson with the right argument types. A more
expensive option is to run a search on the first
few replies and ask where the resulting programs
disagree, as in [active disambiguation](https://www.cs.jhu.edu/~jason/papers/zhong%2Bal.arxiv22.pdf).
Can feedback help the student design an exam
specific to a lesson?

* Reuse the original orders, alternatives available
  to the pupil, pools and scoring. Use the first
  four shuffled queries. If the teacher supplied
  at least two different outputs, enumerate up to
  64 programs fitting the valid answers using the
  untrained pupil with 2k or 25k extra proposals.
  This auxiliary search sees no future lessons.
  Predict on the remaining unlabelled pool and
  remove duplicate prediction vectors. Choose the
  next input by the number of pairs of distinct
  predictions separated. Compare allowing missing
  results as a distinct prediction or counting
  only pairs of defined outcomes. On receiving a
  valid reply remove inconsistent hypotheses.
  If no distinguishing input is available, ask
  the next shuffled question. No answer to a
  question still spends a query.
* Supply the eight resulting examples to the same
  ordinary count-and-call learner as before. Do
  not train on the proposals used to design the
  exam. Independently recheck the answers and
  compare recovery, wrong outcomes and extra work
  to eight shuffled queries. Predict a gain of
  three points for the 25k auxiliary search with
  all distinctions. Require that margin and an
  advantage on each order, favoring cheaper search
  if it qualifies, to try another teacher.
  This is a label efficiency experiment. The extra
  selection work cannot support a compute claim.
  Training only, prefix `exc`, 2026-12-27 Pacific.

## Searching for alternatives buys fewer errors with much more work

| Selection before teaching | Reordered lessons | Correct | Wrong | Search work vs shuffled |
|---|---:|---:|---:|---:|
| Shuffled | 0.00% | 80.92% | 9.18% | 100.00% |
| 2k, include missing | 6.28% | 81.40% | 9.18% | 135.84% |
| 2k, defined only | 5.31% | 81.40% | 9.18% | 135.84% |
| 25k, include missing | 30.19% | 84.30% | 5.80% | 556.06% |
| 25k, defined only | 26.57% | 84.06% | 6.52% | 555.84% |

Reordered means some query in a lesson differed
from the initial order, including choices that
turned out to be permutations. Work is total
proposals across both searches. Every method
uses the same teacher allowance. For the primary
25k test the differences are +5.07, +5.07 and
0.00 points. That misses the requirement for
consistent gains. No new teacher. The separate
Python interpreter agreed on the assessment
outputs for the teacher and pupil. See
`launch/exc.py`, `launch/exccheck.py`,
`exc-frozen.json`, `exc-report.json`,
`exc-fit.log` and `exc-check.log`.
2026-12-27 Pacific.

### Before sharing the search for competing explanations

The first examples for every lesson with the same
input types are identical, except when an operation
does not return a result. A single search can keep
the first several answers for **every** requested
output vector at once. Keep the current behavior
of retaining the first representative of a value
during enumeration. This extends [sharing a first
fit](traced-teaching-by-example.md#shared-search-saves-cpu-but-teaches-at-the-same-pace)
to learning from the competition among later fits.

* Group by the valid input tuples after the first
  four probes. Build a shared search for the
  untrained pupil with a 25k cap per group.
  Collect up to 64 matching paths per target.
  Compare every path and attempt with independent
  runs. Use the same adaptive rule including
  missing predictions and the same count-and-call
  learner. Require the exact earlier query choices,
  outcomes, actions and grades.
* Count actual proposals after sharing. Also test
  **using** the work already done. If a program
  among the proposals in the first 2k fits all
  valid answers after the questions, accept the
  earliest such program as a first-round answer.
  Run the ordinary course on the rest, still
  updating counts and calls after a round. Try
  accepting the first match from the entire 25k
  bank as a second variant. Use the same policy
  on eight shuffled questions as a control.
  Keep the requirement of varying shown answers.
  Rerun without a bank for comparison.
* I expect sharing to remove at least 75% of the
  proposal cost of active question selection. To
  time a combined course require a three-point
  advantage over shuffled without a bank, lower
  error, no order losing more than a point, and
  combined proposals within 150% of the unassisted
  course. Favor lower work if several qualify.
  Do not infer a time gain from the number of
  proposals. A new teacher still requires a
  consistent gain. Same training-only original
  courses, prefix `exd`. 2026-12-27 Pacific.

## One search can teach many questions to ask

Sharing the first search removed **91.15%** of
the attempts needed to choose the next questions.
All candidate programs, proposal positions, chosen
questions and final decisions for the unchanged
learner matched the separate searches. Full replay
of the assessment with the independent interpreter
agreed.

| Questions | Admit matching answers through | Directly admitted | Recovery | Wrong | Total proposals vs shuffled |
|---|---:|---:|---:|---:|---:|
| Shuffled | None | 0.00% | 80.92% | 9.18% | 100.00% |
| Shuffled | 2k | 37.20% | 81.16% | 9.42% | 130.22% |
| Shuffled | 25k | 73.91% | 80.43% | 9.18% | 87.79% |
| Adaptive | None | 0.00% | **84.30%** | **5.80%** | 140.87% |
| Adaptive | 2k | 35.02% | 83.82% | 6.52% | 133.86% |
| Adaptive | 25k | 73.19% | 83.09% | 6.76% | 88.54% |

Reusing the entire shared search improved on
shuffled questions without direct admission in
every order (+4.35, +1.45 and +0.72 points).
The average gain of 2.17 points missed the
registered three. Only the original active
student with a shared search and **no** direct
admissions clears the combined screen. Time
that strategy. See `launch/exdbank.cpp`,
`launch/exdbank.py`, `launch/exd.py`,
`launch/exdcheck.py`, `exd-frozen.json`,
`exd-report.json`, `shared-question-choice.log`,
`exd-pool.log` and `exd-check.log`.
2026-12-27 Pacific.

### Before timing the shared questions

Keep the original teacher and eight teacher
queries per lesson. Compare shuffled, auxiliary
25k per lesson and auxiliary 25k shared, all with
the ordinary learner and no direct admissions.
Supply the same unlabelled pool to every method.
Charge for loading the pool and the teacher,
asking for demonstrations, searching for competing
programs, choosing questions, fitting the lessons
and recording the student. Exclude fresh validation.
Measure in rotated order, one fresh process per
job, with native libraries warm. Require the exact
earlier query choices, actions and answers.

I expect shared enumeration to save CPU against
individual enumeration but still lose to shuffled
because of the cost of predicting answers to all
potential questions. Time that phase separately.
If it dominates, test whether fewer predictions
could retain the improvement. No further teachers
on these criteria. Prefix `exe`, 2026-12-27 Pacific.

## Most time went to questions nobody asked

Median seconds per course, including startup, all
student search, teaching and output. The shared
search saved 59.09% CPU and 58.61% elapsed versus
a separate search for each lesson, reproducing every
choice, admission and proposal count from both
experiments. It still spent **266.48% more CPU**
than shuffled questions.

| Questions | CPU | Elapsed | CPU choosing questions after shared search |
|---|---:|---:|---:|
| Shuffled | 1.438 | 1.492 | 0.015 |
| Adaptive, separate | 12.879 | 13.239 | Included with search |
| Adaptive, shared | 5.269 | 5.480 | 3.509 |

At the medians, shared enumeration itself took
0.383 CPU seconds. Predicting outcomes across the
whole pool costs far more than finding the candidate
programs. See `launch/exejob.py`, `launch/exegrid.py`,
`exe-report.json` and `paying-for-alternatives.log`.
2026-12-27 Pacific.

### Before limiting the choices

After the same first four answers, let the pupil
choose four more questions from just the next 12
or 28 inputs. Cache the predictions on this short
list and reuse the first candidate fitting all
observed answers as before. Include a longer list
using the entire pool to check exact reproduction,
and an equally shared student admitting candidates
after shuffled questions. Use the ordinary shuffled
student without a shared search as the primary
baseline. Keep search limits, original teacher and
orders fixed. Compare medians from fresh processes,
rotating order. Check each answer independently on
the same disjoint inputs after recording the choices.

I predict the short list retains a two point gain
in recovery over ordinary shuffled questions and
reduces mistakes. To try a method on new teachers
require both, with gains in every order and median
CPU and elapsed times each within 20% of shuffled.
Prefer the cheaper short list meeting those criteria.
Check whether it also beats shuffled with reuse.
If close on time, look at the phase costs before
choosing the next step. Prefix `exf`, 2026-12-27 Pacific.

## Fewer choices can cost the student a lesson

| Questions | Recovery | Wrong | Proposals | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Shuffled | 80.92% | 9.18% | 100.00% | 1.412 | 1.474 |
| Shuffled with reuse | 80.43% | 9.18% | 87.79% | 1.237 | 1.287 |
| Next 12 with reuse | 81.88% | 7.49% | 88.97% | 1.403 | 1.468 |
| Next 28 with reuse | 81.88% | 7.73% | 89.23% | 1.589 | 1.649 |
| Entire pool with reuse | **83.09%** | **6.76%** | 88.54% | 4.314 | 4.452 |

Proposals are relative to the ordinary shuffled
student. Times are median seconds. The short lists
improved on both shuffled means but lost to
ordinary shuffled in the middle order. The cheaper
list took 0.228 CPU seconds to answer possible
questions, versus 3.133 on the whole pool.
Neither clears the recovery screen. All overlapping
choices and answers reproduced the earlier run.
Independent replay agreed. See `launch/exfjob.py`,
`launch/exfgrid.py`, `launch/exfcheck.py`,
`exf-frozen.json`, `exf-report.json`,
`short-list.log` and `exf-check.log`.
2026-12-27 Pacific.

### Before keeping the full predictions inside the interpreter

The chooser needs to know which programs agree.
Instead of transferring and reconstructing each
predicted value, let the interpreter assign equal
values the same identifier. Pass just these
identifiers to the chooser. Convert an actual
teacher reply to an identifier only after choosing
the question. Keep the existing interpreter limits
and the full pool with direct admission. Verify
equality on every prediction, choice and resulting
program against the previous implementation.

I expect a saving of at least 80% in the selection
phase. Require the previous time screen for the
whole job to justify new teachers. Use the same
timing protocol with both shuffled controls. Hold
the full-pool decisions fixed. Prefix `exg`,
2026-12-27 Pacific.

## Comparing answer identifiers preserves every choice

All candidate predictions agreed with separate
execution, including undefined results and equality
between predictions. Every choice and fitted program
reproduced the full-pool run. Recovery stays at
83.09%. The question phase fell from 3.133 to 0.812
CPU seconds (−74.10%). The full course still costs
48.07% more CPU and 47.24% more elapsed than
ordinary shuffled questions. Median CPU and elapsed
seconds were 2.072 and 2.144 against 1.399 and 1.456.
Both thresholds missed. Stop here on this rule.

The first build failed on a name collision before
producing measurements. Renamed the private VM type.
See `answer-equality.log`, `launch/exgtable.cpp`,
`launch/exgtable.py`, `launch/exgjob.py`,
`launch/exggrid.py`, `launch/exgverify.py`,
`exg-frozen.json`, `exg-parity.json`,
`answer-codes.log` and `exg-verify.log`.
2026-12-27 Pacific.

## Before designing one exam by simulating a learner

Can the pupil teach itself which questions to
ask **before seeing any real lesson**? Try to
recover the behavior of the pupil's own programs
from an exam. Score each proposed question by
how many more programs the simulated student could
recover. Related ideas include [Zhu's formulation
of machine teaching](https://pages.cs.wisc.edu/~jerryzhu/machineteaching/pub/MachineTeachingAAAI15.pdf)
and [choosing representative examples for synthesis](https://proceedings.mlr.press/v80/pu18b.html).
Here we have no target during selection. We design
one exam to use with any teacher of the right type.

* Start with the first 32 inputs per signature.
  Run the pupil's own operations on their possible
  arguments and make some longer programs by
  appending random unary operations. Keep up to
  192 distinct, varying behaviors. Prefer fewer
  operations, then fewer input reads. Each becomes
  both a pretend teacher and a possible answer.
* For a pretend teacher, count earlier, incorrect
  programs still consistent with its answers. The
  simplified learner succeeds if this count is
  zero and the observed answers vary. Missing
  teacher answers never rule a candidate out.
  Greedily maximize successes, breaking ties by
  the sum of reciprocal ranks among the varying
  lessons. Start with the best pair. Compare
  using only single operations, and maximizing
  the number of pairs ever separated on the same
  expanded library. Also include shuffled.
* Actual learners all use the ordinary serial
  procedure with counts and reuse, no auxiliary
  search. Keep eight teacher calls per lesson,
  original teachers, shuffled orders, pools and
  fresh assessments. Charge the whole job including
  exam design. Expect a three point increase over
  shuffled. To repeat on different teachers require
  three points, fewer errors, a gain in each order
  and median CPU and elapsed within 20% of ordinary
  shuffled. Prefer the cheaper eligible rule.
  Require improvement over both simpler rules to
  credit their combination. Prefix `exh`,
  2026-12-27 Pacific.

## Simulation helped most with simple programs

| Exam | Recovery | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|
| Shuffled | 80.92% | 9.18% | — | — |
| Simulate single operations | **84.06%** | **6.52%** | +19.72% | +18.27% |
| Separate pairs with compositions | 80.43% | 8.45% | +33.84% | +32.05% |
| Simulate with compositions | 82.85% | 8.70% | +67.52% | +64.13% |

Only single operations cleared the screen. The
gain of 3.14 points was uneven (+6.52, +0.72,
+2.17). The median exam took 0.202 CPU seconds
to prepare. The resulting search spent 16.44% more
attempts. The comparison does not establish a gain
at covered cost. Checks included the ordinary solver
control, fresh replay by the independent interpreter
and a direct implementation of the exam objective
on random answer matrices. See `launch/exhdesign.py`,
`launch/exhjob.py`, `launch/exhgrid.py`,
`launch/exhcheck.py`, `launch/exhverify.py`,
`exh-frozen.json`, `exh-report.json`,
`exh-verified.json`, `simulating-the-pupil.log` and
`exh-check.log`. 2026-12-27 Pacific.

### Before giving longer search to the shuffled student

Freeze the winner. Vary the instructors as in the
[earlier replication](traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
and use new pools, orders and assessments (seeds
51 through 53). The new instructors learned by
search with no correctness labels. Their inventions
can overlap. The original missing operations are
unchanged. Recompute the exam for the new supplied
inputs using just the same pupil actions and reads.
No prior teacher answers carry over. Use the same
eight teacher calls per lesson for every learner.

Compare the same 25k limit and the first shuffled
limit covering both median clocks. Include 37.5k,
50k then double the final cumulative limit until
coverage, keeping the first two limits unchanged.
Report every intervening result. If the new learner
is cheaper, report the advantage at the original
cap. Predict at least two points gain in recovery
at covered cost, with fewer errors and positive
changes in every order. Check inventions on their
own. If these conditions hold, try a new language.
Otherwise keep the result as evidence about the
limits of exam design. Prefix `exi`,
2026-12-27 Pacific.

## The exam helps inventions on average but loses on missing basics

![Recovery from a simulated exam across instructors](../reports/learning-value-20261221/designing-an-exam.png)

**Use shuffled questions as the default.** With
new instructors and questions, the pupil’s
exam gives up 0.72 points of recovery versus
ordinary questions with a longer search. Recovery on
inventions improved by 2.08 points on average, but
the loss on missing original operations was 7.14
points. The earlier comparison on the original
teacher gained 4.51 points on inventions and
tied on original operations. No new language.

| New teachers | Overall | Wrong | Inventions | Original operations | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|---:|
| Shuffled 25k | 75.36% | 9.18% | 74.31% | 77.78% | 2.042 | 2.110 |
| Simulated exam 25k | 75.12% | 7.97% | 77.08% | 70.63% | 2.286 | 2.372 |
| Shuffled 37.5k | 75.85% | 9.42% | 75.00% | 77.78% | 2.315 | 2.412 |

Against that last control the gains by order were
+1.45, +2.17 and −5.80 points. The simulated exam
saved 1.27% CPU and 1.65% elapsed at the medians.
Teacher, order and pool vary together. The exam
hurt recovery on the missing operations in every
order. Even on inventions, it lost in the last.
It could still help to keep poor answers out of
the library, but the coverage loss matters for
building on the earlier lessons.

The independent interpreter agreed with the native
one when assessing all submitted programs on fresh inputs. Evidence in
`launch/exijob.py`, `launch/exigrid.py`,
`launch/exicheck.py`, `exi-frozen.json`,
`exi-report.json`, `reusing-an-exam.log`,
`exi-check.log` and `launch/plot-designing-an-exam.py`.
2026-12-27 Pacific.
