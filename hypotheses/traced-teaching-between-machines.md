# Can a program teach another machine by example?

## Before testing transfer between languages

The [first pupil](traced-teaching-by-example.md)
could call its own reconstructions of earlier lessons.
It had lost some of the teacher's actions but both
still used the same machine. The [typed Python
learner](search-learning-across-machines.md#can-the-same-learner-invent-actions-on-the-second-machine)
found useful sequences of calls on a different
machine. Can those computations help a stack solver
understand new lessons without seeing Python code,
operation names or even the boundaries of steps?

* Take the final sequences learned by the typed
  learner with inherited frequencies on each of the
  two training workloads in `tg1r0b1024-inherit`
  and `tg2r0b1024-inherit`. Each teaches a separate
  course. Use the common domain of integers and
  integer lists, requiring every operation to take
  and return one of those types. Include the
  compatible original actions as separate lessons.
  Every program and intermediate result must obey
  the normal numeric limits of both interpreters.
  Record availability and keep unteachable lessons
  in the denominator.
* For new questions, use every distinct submitted
  chain of at least three operations from ordinary
  typed search on the **other** workload. Keep the
  same type restriction. Remove exact duplicates
  of teaching chains. This tests translating a
  program that worked elsewhere, on other data.
  The teacher is never asked to run a student's code.
* First estimate the opportunity. On common
  demonstrations, how many target chains implement
  something different from every lesson? Among
  these, how often does an invented lesson occur
  as an internal sequence? Contrast the other
  workload's lessons with an equal-size draw of
  recurring sequences from the teaching workload
  matched by type and length where possible.
  Use only demonstrated behavior to group similar
  requests, before seeing any assessment answers.
  Report both unique chains and distinct outcomes.
* Generate small integers and lists for teaching,
  including empty and repeated inputs. Ignore
  undefined teacher results on the domain of a
  partial function. Require varying results and
  sufficient valid inputs to use a lesson. Freeze
  a wider range and different examples for separate
  validation. If at least 15% of distinct new
  behaviors have a chain using an invented lesson
  on either workload, try transferring what the
  pupil learns. Compare with skipping the course,
  original lessons alone, and practicing without
  making new actions available. Charge for teaching
  before any claim of cheaper translation.
* This asks what changed languages can teach about
  learning. It does not measure solving the original
  typed or stack questions. Neither dev nor locked
  test is involved. Under `checkpoints/learning-value-20261221/`,
  prefix `xca`. 2026-12-27 Pacific.

## Frequent sequences recur on new workloads

| Teaching workload | Compatible inventions | Compatible target chains | Contain an invention | Matched recurring sequence |
|---|---:|---:|---:|---:|
| First | 45.83% | 4.88% | 88.46% | 81.04% |
| Second | 30.21% | 7.19% | 65.85% | 58.15% |

Compatible inventions are a share of learned
sequences. The target denominator starts with
distinct submissions of at least three actions on
the **other** workload. Only a small share stays
entirely in the common language. Original actions
were 17.80% compatible. All compatible lessons
varied on enough inputs. After removing identical
chains, 100% of compatible questions varied and
were distinct from lessons on the demonstrations.
Requiring a proper contiguous sequence, rates are
identical for distinct behaviors, particular
chains and choosing the first chain for each
behavior. Both pass the 15% threshold.

The control draws without replacement from
sequences used in at least two successful searches
during teaching. Size, signature and length match
exactly. Over seeds 0 through 99, the draws already
share 70.05% and 63.59% with the respective
invented sets. Repeated sequences alone offer most
of the opportunity. See `launch/xca.py`,
`xca-opportunity.json` and `xca-run.log`.
2026-12-27 Pacific.

### Before teaching a stack solver from Python

I expect the lessons to help at short search
budgets by packaging chains. Test whether adding
the inventions beats the original actions alone
and counting without calling. Check whether a
matched draw works as well. Finding improvement
over skipping the course alone would support
transfer, with no special credit for inventions.

* Freeze the first chain for each distinct new
  behavior and its demonstrations above for every
  comparison. Keep the questions independent. No
  feedback on their solutions. The stack pupil
  receives anonymous input and output panels for
  the lessons, in shuffled order, with the ordinary
  lifted vocabulary intact. Fit in cumulative
  rounds at 2k, 7k and 25k proposals per lesson,
  learning prices from accepted programs.
* Compare no course, original actions only, the
  whole course with counts only, the whole course
  with callable reconstructions, and originals plus
  the matched draw with callable reconstructions.
  Use seeds 0, 1, 2 for order and the draw. Also
  disable the calls **after** learning to isolate
  their contribution at deployment. Replay a fresh
  one-shot search at 2k and 25k per question.
  The matched draw may contain the target chain.
  Report that overlap on the common cohort.
* Assess on disjoint integers through ±125 and
  new lists up to length 14. Require agreement on
  every defined output and successful independent
  replay. Report percentages by workload and the
  equal-weight mean, including failures. Discovery
  pilot only. Further cost measurement needs enough
  gain to repay the course. Prefix `xcb`, training
  only, 2026-12-27 Pacific.

## The pupil translates more unfamiliar programs by calling what it learned

| What the pupil learns | 2k valid | 25k first → second | 25k second → first | 25k mean | 25k wrong |
|---|---:|---:|---:|---:|---:|
| No lessons | 0.00% | 11.54% | 21.95% | 16.74% | 1.92% |
| Original operations | 0.41% | 30.77% | 39.02% | 34.90% | 8.91% |
| Full course, counts only | 8.72% | 30.77% | 39.02% | 34.90% | 3.85% |
| Full course, calls withdrawn | 4.88% | 23.08% | 34.15% | 28.61% | 3.85% |
| Full course | **14.82%** | **52.56%** | **58.54%** | **55.55%** | **10.13%** |
| Matched recurring sequences | 16.10% | 53.85% | 60.98% | 57.41% | 10.54% |

Means weight the two directions equally. Wrong
means accepted on demonstrations but failed on
fresh inputs, as a share of all questions.
Independent replays agreed. The full course
itself had 94.15% fresh recovery. Matched recurring
sequences had 91.95%. Exact overlap between the
draw and target chains was 0.00%.

Removing access to reconstructed lessons after
training costs 26.94 points at 25k, even with
the same learned counts on the remaining actions.
The matched course does at least as well as the
full one here. The evidence favors teaching common
computations. The source learner's particular
selection has no demonstrated advantage.
The target exercises are a narrow compatible
subset. This result concerns translation between
these machines only. See `launch/xcb.py`,
`launch/xcbcheck.py`, `xcb-frozen.json`,
`xcb-report.json`, `xcb-fit.log` and `xcb-check.log`.
2026-12-27 Pacific.

### Before charging the full course to translation

Can we pay for the course even if we translate
each new program only once? I expect an advantage
over direct translation and the original operations
alone. Compare with counting and the matched
course too. Predict no advantage over the latter.

* Keep the exact questions, orders, lessons and
  scoring rule. Start a new process per workload,
  order, strategy and cap. Include imports, reading
  a shared bank of paths from prior search, typed
  execution to make demonstrations, student fitting,
  answering and writing the frozen artifact.
  Timings start with the archive available and
  native solvers built. They exclude the earlier
  typed searches and independent validation.
* Start at 25k proposals per question. Charge
  for the 25k course on every job that uses it.
  For controls take the first of 25k, 40k, 65k,
  100k and 160k covering the full course at 25k
  on both CPU and elapsed, using the median over
  seeds for each workload. If necessary extend
  to 250k. Keep failures and wrong answers.
  Replay coverage checks on fresh frozen outputs
  and verify reproduction of the pilot at 25k.
  Distinguish an efficiency gain on average from
  one present for all orders. No dev or test.
  Prefix `xcc`, 2026-12-27 Pacific.

## A course pays for itself on one translation job

![Fresh recovery and costs of translating new chains](../reports/learning-value-20261221/teaching-between-machines.png)

The stack solver reconstructed a Python operation
that doubles and decrements by adding its input to
itself, then subtracting one. When given examples
of decrementing **before** doubling, it used the
earlier lesson and subtracted one again. On a new
request it combined that with a learned maximum
and a sign change. If `m` is the maximum, the
Python chain computed `2 × (−(m − 1))`. The pupil
computed `−((m + m − 1) − 1)`. It used the last
item of a sorted list for the maximum, with the
same empty-list behavior on demonstrations.
See the first order in `xcc0-call-0-25000.json`.

| Course | Limit on first → second, reverse | Correct | Wrong | CPU saved by full course | Elapsed saved |
|---|---|---:|---:|---:|---:|
| None | 25k, 25k | 16.74% | 1.92% | 20.02% | 18.66% |
| Original actions | 25k, 25k | 34.90% | 8.91% | 18.41% | 17.48% |
| Counts alone | 25k, 25k | 34.90% | 3.85% | 23.12% | 21.96% |
| Full course | 25k, 25k | **55.55%** | **10.13%** | reference | reference |
| Matched recurring sequences | 25k, 40k | 60.26% | 12.98% | 8.35% | 8.60% |

Correct and wrong average the direction means.
Savings compare sums of the two median costs.
The figure instead shows each job's cost change
relative to direct translation. Every order in
both directions saves time on both clocks and
solves more with the full course than with no
lessons, original actions or counting alone.
Against no course, even the smallest paired
differences were +36.59 points, 8.98% CPU saved
and 7.42% elapsed saved. The same educational
benefit comes with more erroneous translations.

The matched recurring sequences also work well.
At 25k they cost 5.52% more CPU and 6.20% more
elapsed in the first direction, 1.46% less CPU
and 3.27% less elapsed in the other. The 40k
extension in the second direction reflects the
discrete cost rule. Every 25k repeat reproduced
the pilot programs. No special claim for the
selection heuristic. These are small workloads
derived from successful searches, with few
compatible signatures. Reaching 55.55% here
does not establish a benefit on traced requests.

Raw evidence under `checkpoints/learning-value-20261221/` includes
`launch/pricing-the-course.sh`, `launch/xccjob.py`,
`launch/xccgrid.py`, `launch/xccverify.py`,
`launch/plot-teaching-between-machines.py`,
`xcc-bills.json`, `xcc-check.json` and
`pricing-the-course.log`. 2026-12-27 Pacific.

## Can an unrelated machine prepare a pupil for its first traced request?

The [translation gain](#a-course-pays-for-itself-on-one-translation-job)
was on exercises built using the original vocabulary.
The real test of broader transfer is on requests
that come from elsewhere. I expect limited help,
because the common operations are unary and many
already exist in the lifted language.

* Use traced **training tune only**, with no prior
  practice on traced requests. Give everyone the
  ordinary lifted operations, lazy calls with
  caching, 10% backward search and the faster index.
  Use the previously discovered inverse rules with
  uniform starting prices. Include the ordinary
  hand priced solver with its built-in rules for
  scale. One 25k first-fit search per request.
* Freeze the full lessons and their accepted
  programs for the first order of each Python
  workload. Do not select on validation, including
  the fresh translation checks. Compare repricing
  with calls available, repricing with them removed,
  and enabling calls alone at the initial cost.
  Check the same deployment with the original
  Python operations as the only lessons.
* Report solve and wrong rates, longer requests
  and whether a learned call is used. Above one
  point over uniform on both workloads and no
  loss on the longer group, check a covered budget
  with full course charges on excluded training
  groups. Require beating the hand priced baseline
  there before considering transfer to dev. This
  first screen is at equal proposals only.
  Prefix `xcd`, 2026-12-27 Pacific.

## Transfer fades on requests from outside the source language

| Initial lesson source | Solve | 4+ | Wrong | Uses new call |
|---|---:|---:|---:|---:|
| Uniform | 59.45% | 43.36% | 20.62% | 0.00% |
| Hand priced | 64.95% | 46.02% | 17.87% | 0.00% |
| Full first | 60.14% | 43.36% | 20.62% | 17.18% |
| First prices | 57.39% | 40.71% | 23.71% | 0.00% |
| First calls | 59.11% | 41.59% | 20.96% | 17.18% |
| Full second | 59.79% | 40.71% | 20.27% | 17.87% |
| Second prices | 58.76% | 41.59% | 23.02% | 0.00% |
| Second calls | 59.11% | 41.59% | 20.96% | 16.49% |
| Original operations | **61.51%** | **45.13%** | 21.31% | 9.28% |
| Original prices | 60.14% | 44.25% | 21.31% | 0.00% |
| Original calls | 61.51% | 43.36% | 19.59% | 10.65% |

All rates are relative to requests in the respective
group. Original operations are identical across
workloads. They passed the screen with calls and
prices together or with calls alone. Neither full
course did, even though both were used often.
Only the common operations go forward. See
`launch/xcdgrid.py`, `teaching-before-traced.log`
and `xcd-rates.json`. 2026-12-27 Pacific.

### Before charging for teaching the original operations

Run the shared course in the same seed-zero order,
once per job, including example generation, fitting
from demonstrations and writing the policy. Compare
calls with and without price learning at deployment.
No longer use any typed search trace or reference
answer in preparing this course. All original actions
come directly from the source language. Verify that
the resulting course matches the frozen screen.

* Deploy once on all remaining traced training
  sources (`mine`). The pupil has seen no traced
  requests so no complementary fitting is needed.
  Charge the discovered inverses to everyone who
  uses them. Repeat in three rotated blocks, one
  fresh process per cell. From 25k, 35k, 50k, 75k,
  100k and 150k take the first limit covering both
  median clocks of each 25k student, separately
  for uniform and hand priced controls. Include
  equal-limit comparisons and wrong answers.
* Require a positive paired lower 95% bound over
  both controls by generating program, and no loss
  on longer requests, to propose a dev run. Expect
  a loss to hand pricing. Check all frozen solutions
  by separate replay. Prefix `xce`, training only,
  2026-12-27 Pacific.

## The original operations help at equal attempts but fail to repay the course

![Translation and transfer at covered cost](../reports/learning-value-20261221/where-lessons-transfer.png)

| Solver | Attempts | Solve | 4+ | Wrong |
|---|---:|---:|---:|---:|
| Uniform | 25k | 61.18% | 39.47% | 19.82% |
| Taught calls | 25k | 61.81% | 39.04% | 19.39% |
| Taught calls and prices | 25k | **62.25%** | **40.03%** | **19.34%** |
| Uniform | 35k | 62.59% | 41.99% | 20.51% |
| Hand priced | 25k | 64.98% | 43.54% | 16.61% |
| Hand priced | 100k | 69.80% | 51.83% | 18.36% |

Teaching the originals and using learned prices
helped by **1.07 points [0.15, 2.01]** at equal
attempts. The first uniform solver covering both
clocks turns the difference into **−0.34 points
[−1.30, 0.63]**. Teaching saved 8.43% CPU and
3.28% elapsed relative to this control. At the
first covering hand priced limit, the difference
is −7.55 [−9.14, −5.97]. Calls alone also missed
both comparisons. Replay matched. Intervals group
the frozen outcomes by generating program. Timing
repetitions use the same order and are not new
training draws. No dev run.

One lesson from translation survives here. Recovered
operations can be useful on new requests. Their
value relative to further search depends strongly
on how closely the questions resemble the lessons.
See `launch/first-job-with-python.sh`,
`launch/xcecourse.py`, `launch/xcegrid.py`,
`launch/plot-where-lessons-transfer.py`,
`xce-bills.json`, `xce-rates.json`,
`audit-xce-both25000.json` and
`first-job-with-python.log`. 2026-12-27 Pacific.
