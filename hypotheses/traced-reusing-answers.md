# When can the solution to one request become an input to another?

## Before looking for shared work

A common workload is a table with several questions
about its columns. Answering a question discovers
a program. If the next question is about the same table,
the previous answer is a new input that comes with a
recipe for computing it on **new** data. It could make
another difficult question easy. It could also be a
misleading coincidence. Can such local discoveries add
anything to a learner that already [grows a library](traced-practice-horizon.md)?

Unlike the [reference trace experiment](oracle-waypoints.md)
the solver must discover the intermediate program for a
separate visible request first. Unlike [whole answer
retrieval](traced-episodic-memory.md) it has to do more
work after retrieving it. Compare with simply reusing
the raw results of individual operations as in
[search memory](traced-unfinished-requests.md). This
is a study of multi-goal workloads. Separate any
benefit from generalization to unrelated requests.

* Start on the [excluded training groups](traced-practice-horizon.md)
  with 25k visible practice, learned inverses, functions and
  prices. Take the 100k independent submissions in each
  order and fold. Shuffle service order by that same seed.
  An exact match on the ordered shown input stacks gives
  access to earlier **submitted programs** in this stream,
  whether or not they generalize. No grouping by generator,
  labels, identities, or hidden cases. Keep orders separate
  and never borrow a program from a different fold.
* Measure exposure, especially on incorrect answers or
  misses. Compare earlier programs to proper subexpressions
  of later successful submissions, expanding the learned
  calls as well. Ignore raw reads and literals. Measure
  how often at least two operations can be replaced by a
  read. Contrast with a bank of the same size drawn from
  prior submissions on **other** inputs of the same types.
  Also check access in both directions as an opportunity
  estimate. Read generator labels only in the analysis to
  see how often matching inputs cross source boundaries.
* Expect repeated contexts on the stack. Proceed if
  there is a submitted donor available to at least 3%
  of all requests currently unsolved, measured against
  the full stream, or a saving of two operations on
  3% of all requests. Otherwise stop. Before a live test
  require a separate comparison to an ordinary longer
  search. The typed list workload, where goals can be
  changed independently for the same starting state,
  offers a check outside the traced distribution. No
  dev or locked test. Prefix `ghx` in
  `checkpoints/learning-value-20261221/`. 2026-12-26 Pacific.

## Previous solutions occur inside later answers

Earlier work on the same visible inputs exposes a program
to **23.15%** of all requests. **5.88%** of requests have
one available but are unsolved. Most of the latter already
have a wrong submission (5.00% of all requests). The
opportunity clears the screen, but in almost all cases the
programs are related. Only 0.08% of requests have an
available answer from another generating program.

| Eligible programs | Available | Available on unsolved | Inside correct | Saves at least two operations | Saves two at 4+ |
|---|---:|---:|---:|---:|---:|
| Earlier, same inputs | 23.15% | 5.88% | 3.36% | 2.29% | 3.56% |
| Earlier, different inputs | 22.91% | 5.78% | 0.15% | 0.00% | 0.00% |
| Either direction, same inputs | 39.91% | 10.23% | 6.97% | 4.72% | 7.44% |

Rates use the whole stream, restricting to 4+ only in
the final column. Count each match once. Compare operation
trees after expanding the learned calls and normalizing
the order of commutative arguments. Treat a read as free.
Keeping the calls intact reduces the two-operation
opportunity in the first row to 1.33% overall and
2.34% on 4+. The other-input control used a smaller
bank for 0.62% of requests when too few earlier programs
had the right input types. It tests syntactic coincidence.

All donors had at least one input read and one computation.
Their own correctness was hidden during selection. The
policies from visible practice on the complementary
training groups solve 75.13% without sharing. See
`launch/ghx.py`, `ghx-screen.log` and `ghx-opportunity.json`.
2026-12-26 Pacific.

## Before supplying previous answers as local variables

Use the same independent practice fits, deployment order
and exact input matching. Test **local variables** for the
most recent three eligible submissions in the same context.
An extra read gets the same price as an ordinary argument.
The solver receives the shown output of a submitted program.
Compile every read of it into the actual earlier path,
including any previous substitutions. Grade on the original
inputs. A wrong previous program can propagate a mistake.
Use the original request alone for action prices.

* Compare with the same grouping and no transfer, and
  with extra reads duplicating an input. Also measure
  reuse of individual evaluations on consecutive pairs
  of requests in a group, using separate caches per pair.
  The latter must leave all answers unchanged. For cost
  also compare with the original solver with no grouping.
* Charge the full training and deployment job including
  dispatch and grading. Interleave conditions, run one
  process per condition, audit every grade and check
  each archived first answer and expanded path. Reject
  timeouts or incomplete jobs. Report CPU, elapsed, solve
  rate, errors and 4+ at 100k. Split gains into repairs
  and new submissions. Resample generating programs,
  keeping folds and shuffles paired.
* Expect some benefit on longer problems. Require at
  least 0.5 points overall or a full point on 4+ with
  both ahead before confirmation. In that case raise
  the cheaper independent control through 110k, 125k,
  150k, 200k then double to cover median CPU and elapsed,
  checking each order too. Require the same gain with
  positive paired 95% lower bound at covered cost.
  Also test if raw evaluations save at least 10% on
  both clocks with identical answers. No dev, tuning on
  these groups, or use of locked test. Prefix `ghv`.
  2026-12-26 Pacific.

## Reusing earlier answers changes which problems are solved

![Earlier answers as new arguments](../reports/learning-value-20261221/answers-as-arguments.png)

**Stop at this budget.** The solver called an earlier
answer on 13.30% of requests, saving **11.96% of
uncached executions**. It gained only 0.03 points
[−0.42, 0.48] and made 0.37 points more errors
[−0.07, 0.83]. At 4+ the gain is +0.94 [0.00, 1.97],
just below the point required for confirmation.

| Reuse at 100k | Solve | 4+ | Wrong | Total CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Independent, original | 75.13% | 60.11% | 17.65% | 172.88 | 27.65 |
| Independent, grouped | 75.13% | 60.11% | 17.65% | 175.13 | 28.34 |
| Pairwise evaluation cache | 75.13% | 60.11% | 17.65% | 171.67 | 27.90 |
| Duplicate an input | 75.13% | 60.11% | 17.65% | 174.92 | 28.28 |
| Read earlier programs | 75.16% | 61.05% | 18.02% | 168.45 | 27.36 |

* Reuse repairs a wrong answer on 0.62% of requests
  and fills a miss on 0.32%, but breaks a correct answer
  on 0.91%. The overall solve changes across orders
  were +0.05, +0.54 and −0.49 points.
* Pairwise caching cuts executions 5.68%, CPU 1.97%
  and elapsed 1.54% vs grouped independent. The
  corresponding CPU and elapsed savings for earlier
  programs are 3.81% and 3.46%. Compared to the original
  solver they shrink to 2.56% and 1.07%. Times include
  the shared practice bills as well as service and
  grading. The small differences have no timing repeat.
* Grouped searches received only the visible inputs
  and goals. Grading ran after freezing the submissions.
  Reconstructed all prior programs, available and used
  arguments, virtual reads and expanded submissions.
  Independent grading agreed. The grouped control,
  redundant reads and raw cache all reproduced the
  original programs and attempts. Intervals cluster
  by generator across deployment orders. Related
  requests only offer local evidence for this rule.

See `launch/ghserve.py`, `launch/ghvgrid.py`,
`launch/ghvcheck.py`, `ghv-paid.json`, `ghv-results.json`,
`ghv-check.log` and `launch/plot-answers-as-arguments.py`.
2026-12-26 Pacific.

## Before attributing failed transfers to a previous mistake

Did the reusable program itself fail its original
hidden checks? It might be correct and still provide
an accidental solution to another question. On the
same archive classify every regression and gain by
whether the resulting program reads a previous answer
and whether every such direct donor was itself correct.
Report the role of wrong donors as an association only.
A parent's own tests need not cover its child's inputs.
Also distinguish searches that never chose a donated
answer but were changed by its presence in the chart.

* Use the independent answer in place of a donated
  solution whenever one of the called donors was wrong.
  This hypothetical choice knows hidden grades and
  both searches. It bounds the scope of that specific
  replacement. Compare with a visible criterion where
  every called donor must have returned in at most
  10% of its budget, and with no donor check.
  Pair by generating program.
* Expect mistakes to explain some but not all
  regressions. Require the grade-aware rule to gain at
  least half a point overall with a positive lower bound
  over independent search and the visible rule to keep
  half of this gain before pursuing an actual confidence
  rule. No timing or new searches, no dev. Prefix
  `ghd`. 2026-12-26 Pacific.

## Errors propagate, but useful answers can also mislead

**57.14% of the regressions** used a previous answer
that failed its own checks. Only **6.90% of gains** did.
A direct donor failed on 2.48% of requests overall.
Conditional on using such a donor, 89.54% of submissions
were wrong. With only correct donors 8.86% were wrong.
The sets of requests differ, so this is not a causal
estimate of the cost of a mistake.

| Choice between already computed answers | Solve | Wrong | Change vs independent [95%], points | 4+ change |
|---|---:|---:|---:|---:|
| Independent | 75.13% | 17.65% | — | — |
| Always use the new search | 75.16% | 18.02% | +0.03 [−0.42, 0.48] | +0.94 |
| Require early donors | 75.37% | 17.63% | +0.24 [−0.11, 0.63] | +1.12 |
| Require correct donors, hidden grades | 75.61% | 17.44% | +0.49 [0.08, 0.95] | +1.31 |

Even with correct donors the search breaks a correct
answer on 0.34% of all requests. A further 0.05% are
lost without reading an earlier answer. The grade-aware
choice missed the half-point requirement. Requiring
answers within the first 10% of the limit keeps exactly
half its unrounded gain. These choices use two complete
searches and would not measure the benefit of deciding
which donor to admit before searching. Stop this line.

See `launch/ghd.py`, `ghd-analysis.log`, `ghd-results.json`
and the original `ghv-results.json`. Training only,
2026-12-26 Pacific.

## Can the same search teach several solutions?

The [interactive teacher](traced-teaching-by-example.md#shared-search-saves-cpu-but-teaches-at-the-same-pace)
chose examples to let many lessons share a search.
How often does this happen on natural questions?
The analogue of [sharing work across database queries](https://www.cs.cmu.edu/~natassa/courses/15-721/papers/sellis88.pdf)
here is to enumerate a single sequence of programs,
watch for **every** requested result and let each
question stop at its own first hit. Unlike importing
a prior answer as an input this could preserve all
program choices. At deployment the sequence depends
on the goal. During the first practice pass with
fixed prices it is the same for all goals with the
same starting examples, up to screening.

* Look at the initial 100k verified pass on each
  training complement in `sfv`. Charge the largest
  forward effort among questions sharing inputs,
  then all backward work individually. Treat this
  as optimistic. One case failing the target test
  can also change early rejection of a malformed
  computation, so check parity before any use.
  Measure potential savings with the normal sort
  and grouping by sorted input strings alone.
* Use attempts, the corresponding projected search
  CPU saving with the backward fraction estimated
  by attempts and a greedy schedule on eight workers.
  Include unshareable fit and job costs when
  projecting practice savings. As a sensitivity,
  allow a group only if it would save work in
  practice even with every forward hit handled
  separately. For deployment check how much remains
  when the frozen 400k policy must give identical
  price vectors.
* Try a live implementation for at least 10% possible
  CPU savings in practice and 5% on scheduled search,
  allowing input-only ordering. Stop if dependence
  on the question or little overlap rules this out.
  Training only. `kma` under the same checkpoint
  directory. 2026-12-27 Pacific.

## The questions share data but rarely share expensive search

**Leave practice independent.** An exact match
of inputs exposes 42.04% of practice questions to
sharing. Even the optimistic projection saves only
7.85% of total practice CPU, including fitting.
Preserving the original ordering drops that to
4.86%. During deployment conditioning on the
requested outputs changes the program prices.
Only 0.88% of requests could share a chart even
after reordering inputs.

| Eligible groups | Attempts saved | Scheduled search saved | CPU saved including other job costs |
|---|---:|---:|---:|
| Practice, existing ordering | 8.35% | 7.13% | 4.86% |
| Practice, input ordering | 13.45% | 11.52% | 7.85% |
| Practice, only misses in forward search | 8.21% | 7.80% | 5.31% |
| Deployment, input ordering | 0.28% | 0.10% | 0.09% |
| Deployment, also ignore prices | 8.75% | 7.27% | 6.22% |

The last line ignores different search orders.
It cannot preserve the solver. Scheduled search
uses original CPU per request split in proportion
to attempts, assigning each group to the earliest
available worker. These figures project savings
before accounting for any overhead. No new
solver or grades. See `launch/kma.py`,
`kma-projection.log` and `kma-report.json`.
2026-12-27 Pacific.

## Before updating the cost of a shared search during learning

The [earlier projection](#the-questions-share-data-but-rarely-share-expensive-search)
put an optimistic 7.85% CPU saving below the 10%
threshold for changing the solver. The denominator
included expensive grading and fitting. Now we have
[selective verification](traced-selective-verification.md)
and a [faster fit](traced-fitting-search-prices.md).
Does this change the decision? The learner might also
use a single discovery to solve several different
problems on the same table. Keep this separate from
deployment where the questions change the order of
operations.

* Project the same upper limit on the verified
  one-pass learner with 100k attempts, from the
  actual training logs and PCG costs. Use full
  practice and the source complements. Check
  archive membership and prior grading. Look at
  identical sequences of inputs presented to
  the engine, at the original displayed order,
  and at the same input-only ordering as above.
  The latter two require changing the current
  order, which depends on output lengths.
  No hidden values or source IDs in the grouping.
* As before allocate the search CPU in proportion
  to forward and backward attempts. Charge one
  maximum forward cost per group plus every
  individual backward cost. Also estimate the
  benefit of sharing **only among forward misses**
  and of limiting sharing to expensive requests
  spending at least 50k forward attempts. Both
  are diagnostic. Misses and eventual cost are
  unknown at the start. Check schedule savings
  on eight workers, practice CPU including the fit
  and total CPU including a 100k deployment on the excluded
  training groups.
  No grades used to choose questions. Report
  medians over the archived timings. Assume no
  overhead, identical solution choices and
  unchanged costs after reordering.
* Predict a larger effect on practice CPU. Keep
  the old threshold for the input-only order of
  10% potential CPU and 5% on scheduled search.
  For live work require both on full practice
  and on the combined source complements. If the
  savings are comparable or the gain disappears
  on including the fit, leave searches independent.
  No changes to the measured solver or any new
  dev or test runs. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28eg`. 2026-12-29 Pacific.

## The new fit puts sharing near the cutoff

![How much work a shared search could save](../reports/learning-value-20261221/shared-practice-cost.png)

**Keep searches separate for now.** When several
questions ask for different computations on identical
inputs, the same forward search might answer all of
them. Under the most favorable ordering this could
save **9.98%** of practice CPU including fitting. On the training
complements used for source exclusion the projected
saving grows from 7.85% to 10.01%. Counting a 100k deployment reduces that
to 6.26%.

| Grouping on full practice | Eligible requests | Attempts saved | Scheduled search saved | Practice CPU saved |
|---|---:|---:|---:|---:|
| Keep current order | 29.42% | 8.44% | 7.09% | 6.40% |
| Keep displayed order | 41.79% | 13.21% | 10.87% | 9.81% |
| Sort by input only | 42.33% | 13.55% | 11.06% | 9.98% |
| Also require at least 50k forward attempts | 6.58% | 10.27% | 8.46% | 7.62% |
| Instead require a forward miss | 5.16% | 8.28% | 7.20% | 6.49% |

The median misses the 10% practice criterion for full
training. The order range of 9.95% to 10.05% spans
the threshold. This difference is too small to take
literally. The stronger reason to wait is that these
are already **optimistic**. They allow changing the
example order at no cost and assume sharing the search
is free. Keeping the actual order would leave much
less to save. The last two rows require knowledge of
how each search ended.

These projections use the recorded order timings and
the earlier allocation of search CPU by attempts.
Scheduled search assumes the longest jobs go first on
eight workers. Rechecked practice membership and
archived audits. No new deployment. See
`d28eg-results.json` and `launch/d28eggrid.py`.
2026-12-29 Pacific.

## Before sharing a final step in a batch of questions

When related questions arrive together, can a
learner prefer a short explanation that uses an
answer it has already computed? The [observation
study](traced-recognizing-computations.md#other-goals-predict-the-ending-better-than-the-whole-solution)
tested transfer to other sources. Here look at
**joint synthesis** within a batch. The previous
[reuse test](#reusing-earlier-answers-changes-which-problems-are-solved)
let an entire search access earlier answers.
Keep each search independent and look only for
a final step linking the requested functions.

* Use the audited 100k one-pass solver with
  10% indexed reserve on excluded training
  sources. Within a fold group questions by
  identical ordered displayed inputs. Retain
  every independent submission. Test a single
  action of the learner on operands consisting
  of original inputs and the outputs of other
  answered questions from this group. Require
  at least one other answer. Exclude operands
  already equal to this goal. Disallow chaining
  revisions. Only displayed examples are
  available. No source or difficulty features.
* Try the base vocabulary with lifting, then
  include learned actions from the solver for
  the same exclusion. Verify the proposed local
  relation everywhere shown. Resolve every
  borrowed result into its original stack
  program, including indexed solutions, then
  verify the entire program before eligibility.
  Count proposals lost in composition. No
  substitution of a peer's demonstrated result
  at execution time. Never use the grades of
  donors or recipients to make a choice.
* First screen. Estimate possible gains if a
  correct choice could be identified among
  these alternatives. Separate new answers,
  repairs and risk to correct submissions.
  Measure whether we still have room if donors
  must be found earlier than their recipients,
  treating a miss as spending the full cap.
  Also record earlier by a factor of four.
  Count ungrouped requests too.
* Compare a simple rule that accepts the
  cheapest matching relation between questions.
  For each candidate use the trained price of
  the last operation for the recipient plus
  three per operand read, whether it reads an
  argument or an earlier result. Prefer less
  total donor work and shorter expanded code
  on ties. Use the unmodified answer unless
  the price beats its reported cost, or the
  question has no answer. Primary requires
  earlier donors. Compare sharing only on
  misses, ignoring arrival order, charging
  the donor's entire cost in place of the
  read, and the stricter arrival rule. Record
  the limit of interpreting cost across
  different modes of the solver.
* Expect at least 0.50 points of potentially
  correct replacements, including blanks, with
  earlier donors and positive opportunity on
  4+. If so, examine selection with independent
  task evidence. Advance a simple choice to
  live timing with at least 0.25 points on
  excluded sources, positive 4+ and a positive
  paired lower bound against independent
  search. Charge for matching and coordination
  and compare to longer independent search.
  Only a batch comparison can use this form
  of sharing. Training data only, no dev or
  test. Evidence under the main checkout's
  `checkpoints/learning-value-20261221/`,
  prefix `d28fn`. 2026-12-29 Pacific.

## Sharing an earlier answer repairs more than it breaks

![Program sharing within a batch of requests](../reports/learning-value-20261221/sharing-the-final-step.png)

**Use the direction of sharing.** Requiring the
other program to have been found in fewer attempts
gave +0.73 points [0.34, 1.16], and +1.40
[0.56, 2.38] at 4+. Accepting a short relation
regardless of which program arrived first lost
0.29 points [−0.97, 0.34]. These are replays
before charging for matching and coordination.

| Reuse policy | Solved | 4+ | Wrong | Repairs | Spoils |
|---|---:|---:|---:|---:|---:|
| Independent | 76.38% | 63.06% | 17.68% | 0.00% | 0.00% |
| Fill blanks only | 76.47% | 63.20% | 17.97% | 0.00% | 0.00% |
| Either direction | 76.08% | 63.48% | 18.36% | 0.97% | 1.36% |
| Earlier donor | 77.11% | 64.47% | 17.24% | 0.97% | 0.24% |
| Under a quarter of the attempts | 76.96% | 64.19% | 17.19% | 0.78% | 0.19% |
| Charge full donor price | 76.96% | 64.33% | 17.39% | 0.63% | 0.05% |
| Earlier, base operations only | 76.96% | 64.04% | 17.34% | 0.83% | 0.24% |

* 41.65% of requests shared their input
  panel with another request. 40.23% had a
  peer answer eligible to use. With either
  direction permitted, 22.94% admit a new
  program. A perfect choice could repair
  1.61% and fill 0.10%. Choosing badly could
  spoil 3.46%.
* Requiring earlier donors leaves 12.47%
  with an option. Possible repairs are 1.36%,
  including 0.24% needing a learned operation.
  There are no possible fills at this cutoff
  and 0.93% at risk. Under a quarter leaves
  1.12% possible gains and 0.54% at risk.
  Earlier refers to actual attempts including
  any fallback, with misses charged the full
  limit. Indexed cost accumulates across
  subquestions. This is a heuristic for
  comparing independent and shared programs.
* No matches failed composition on the shown
  data. Every reported result was checked
  after expanding the donor into the program.
  Grades never selected donors, alternatives
  or substitutions. Questions in this batch
  may come from the same computation, so this
  opportunity depends on the work arriving
  together. Keep independent solves separate.
* Evidence `d28fn-frozen.json`, `d28fn-checked.json`,
  `d28fn-results.json`, `launch/d28fnshare.py`,
  `launch/d28fngrid.py`. Registration
  `4170c1b2`. 2026-12-29 Pacific.

## Before timing a joint solution on related inputs

* Keep the earlier-donor rule with the full
  learned vocabulary fixed. Run the original
  100k searches with a 10% indexed reserve.
  On the current batch, join visible questions
  by identical ordered inputs. Search the
  one-operation relations with a native matcher.
  Every donor must be an original independent
  answer. Match the earlier choice of program,
  including ties, and check every selected
  program on the shown examples. Keep the
  original on failure. Give the matcher no
  access to hidden data or correctness. Grade
  expanded submissions after selection and
  independently replay them. Verify the
  absence of changes on unrelated questions.
* Compare ordinary independent searches on
  the same inputs at 100k, 105k, 110k, 125k,
  150k and 200k, doubling further if needed,
  through the first rung that covers median
  CPU and elapsed. Rotate three repetitions.
  Charge for coordination, matching, ordinary
  verification and the common practice and
  fit. Print deployment costs separately.
  Report sensitivity to ordering and the
  next rung if the margin on either clock
  is under 2% of deployment. No timing claim
  from the earlier replay.
* Predict a gain of at least 0.25 points at
  covered cost with positive 4+ and a positive
  lower 95% bound by generating source. Verify
  whether the change reduces wrong submissions.
  Require those solve criteria before a public
  option and a separate preregistered **batch**
  dev trial. Time the ordinary independent
  solver, which has no access to other requests.
  A gain here would be specific to jobs which
  can wait for the batch and include related
  inputs. Keep the standalone result unchanged.
* Separately check an additional decision
  with no feedback. Does a relation still
  help when the donor must be judged at least
  as reliable as the recipient by a predictor
  trained on the original complementary
  practice? Compare this restriction to
  earlier arrival and to confidence alone
  on the frozen options. Use the previous
  simple predictor of mistakes, based on work
  and [visible information](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision).
  This is an offline control. No dev or locked
  test. Prefix `d28fp`. 2026-12-29 Pacific.

## Earlier answers also help at covered cost

![Whole-job cost of sharing an earlier answer](../reports/learning-value-20261221/paying-for-joint-search.png)

**Take the batch method to dev.** The first
independent search covering both medians was
125k. Sharing at 100k gained 0.58 points
[0.14, 1.07], gained 1.12 [0.14, 2.17] at 4+,
and reduced wrong submissions by 0.58
[0.10, 1.10]. All intervals resample generating
sources. Both methods used the same one-pass
learner and 10% indexed reserve.

| Method | Solved | 4+ | Wrong | Deploy CPU s | Elapsed s | Total CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent 100k | 76.38% | 63.06% | 17.68% | 76.03 | 10.99 | 204.87 | 32.31 |
| Independent 105k | 76.47% | 63.20% | 17.63% | 77.75 | 11.26 | 206.59 | 32.58 |
| Independent 110k | 76.52% | 63.48% | 17.63% | 78.97 | 11.41 | 207.80 | 32.73 |
| Shared 100k | 77.11% | 64.47% | 17.24% | 79.42 | 11.80 | 208.25 | 33.12 |
| Independent 125k | 76.52% | 63.34% | 17.83% | 83.46 | 12.00 | 212.29 | 33.32 |
| Independent 150k | 76.67% | 63.76% | 17.97% | 91.93 | 13.14 | 220.76 | 34.45 |

* Sharing saved 1.90% of total CPU and 0.60%
  of total elapsed at 125k. This crossing held
  in all rotations. The deployment elapsed
  margin was only 1.66%. At 150k the gain
  narrowed to 0.44 points [−0.05, 0.93].
  At equal independent limits the matcher
  added 0.48% to attempts and 0.72% to
  executions. Coordination, selection and
  verification are included in the times.
* In separate replay, requiring confidence
  at least as high as the recipient in
  addition to earlier arrival reduced spoils
  from 0.24% to 0.10% but also reduced gains
  from 0.97% to 0.83%. Net change 0.00 points
  [−0.20, 0.19]. Confidence alone gave
  76.62% with 17.83% wrong. Keep the simple
  rule. Confidence used attempts, output
  diversity and conditional compressed size.
* The first launches mishandled a worker
  iterator, then compared a tuple with a
  serialized list. Both failed before a
  complete job. The corrected run matched
  every recorded decision, unmodified request
  and independent grade in every rotation.
  The solver needs **other visible requests**
  and can wait for the whole batch. Independent
  evaluation remains separate.
* Registration `8b4677d6`. See `d28fpb-timing.json`,
  `d28fpb-results.json`, `d28fpc-frozen.json`,
  `d28fpc-results.json`, `launch/d28fpclock.py`,
  `launch/d28fpserve.py` and `launch/d28fpconf.py`.
  2026-12-29 Pacific.

## Before sharing earlier answers on dev

* Add an explicit batch switch for the earlier
  rule. First reproduce the original independent
  and shared programs, extra matching work and
  grades on every excluded source. Verify that
  identity, hidden data and grading cannot
  affect any choice. Keep the first attempt
  limit at 100k with a 10% indexed reserve.
  Each donor must be an original independent
  submission that took strictly fewer attempts.
  Inline it into a cheaper final operation and
  check the complete program on the shown pairs.
* Then run the frozen [one-pass policy on reused
  traced dev](traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain)
  with and without sharing. Increase the
  independent limit through 105k, 110k, 125k,
  150k, 200k then doubling through the first
  rung covering both median CPU and elapsed.
  If either deployment margin is under 2%
  report the next rung too. Rotate three
  repetitions. Include common practice and
  fit, whole job coordination, extra search
  and final grading. Exclude warm compilation
  and the independent replay. Require complete
  coverage and identical decisions across
  repeats.
* Predict +0.25 points or more at covered
  cost, positive on 4+ and no increase in
  wrong answers. Report source-paired 95%
  intervals and sensitivity to grouping
  sources connected by identical shown inputs.
  Report exposure to related requests and
  check the unaffected subset against the
  100k control. Keep an uncertain gain
  provisional. A miss on this workload ends
  this branch without changes tuned on dev.
  The separate independent result stands.
  Leave the locked test closed. Prefix
  `d28fq`. 2026-12-29 Pacific.

## Sharing misses the target on traced dev

![Sharing earlier answers in a batch on dev](../reports/learning-value-20261221/sharing-on-dev.png)

**Keep independent search as the reference.**
With the 10% indexed reserve on reused dev,
the batch method gained 0.17 points [−0.65,
1.07] at covered cost. This misses the predicted
0.25 points and is consistent with no benefit.
The gain at 4+ was 0.33 [−1.29, 2.24]. Wrong
submissions changed by −0.67 [−1.75, 0.33].

| Solver | Solved | 4+ | Wrong | Deploy CPU s | Elapsed s | Total CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent 100k | 66.33% | 41.67% | 19.83% | 36.95 | 5.18 | 98.31 | 15.07 |
| Independent 105k | 66.67% | 42.33% | 19.83% | 37.83 | 5.30 | 99.18 | 15.19 |
| Independent 110k | 66.67% | 42.33% | 19.83% | 38.94 | 5.49 | 100.29 | 15.37 |
| Shared 100k | 66.83% | 42.67% | 19.67% | 37.22 | 5.76 | 98.58 | 15.65 |
| Independent 125k | 66.67% | 42.33% | 20.33% | 42.32 | 5.86 | 103.68 | 15.75 |
| Independent 150k | 66.83% | 42.33% | 20.67% | 47.92 | 6.68 | 109.27 | 16.57 |

* The first covering independent limit of
  125k covered both clocks in every rotation.
  Sharing used 4.92% less total CPU and 0.64%
  less total elapsed. At 150k the difference
  in solve rate was 0.00 points [−0.87, 0.98].
  The matcher added 0.19% to attempts and
  0.20% to executions over independent 100k.
  Dispatching related groups together and
  waiting to grade all answers also cost time.
* 33.17% of requests had related inputs.
  None of these crossed generating sources,
  so combining connected sources left the
  intervals unchanged. 16.50% of all requests
  could use an earlier donor and 4.83%
  actually did. On related questions the
  solve rate at 100k went from 45.73% to
  47.24%. The rest stayed at 76.56%, with
  identical programs. The change overall was
  +0.50 points [0.00, 1.33] at equal limits.
* The explicit [batch option](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
  `--share-answers` uses [frozen independent
  programs](../experiments/traced_fragments/sharing.py)
  and the [same interpreter](../experiments/traced_fragments/sharing.hpp).
  On excluded training groups it reproduced
  every screened choice, operand, count of
  attempts and executions, and grade.
  On dev all repeats matched and submissions
  passed independent replay. A loop variable
  overwrote the table during aggregation.
  Reran the summary on the original timings
  and grades. No dev tuning or locked test.
* Registration `618428f4`, command `a0f7bb74`.
  See `d28fqc-checked.json`, `d28fq-frozen.json`,
  `d28fq-results.json`, `launch/d28fqcheck.py`,
  `launch/d28fqgrid.py` and `launch/d28fqreview.py`.
  2026-12-29 Pacific.

## Before trying independently selected goals on another machine

Does sharing reflect structure beyond a common
trace? Take the [two discovery streams on typed
lists](search-learning-across-machines.md#what-counting-alone-explains).
They use the smallest and largest task digests at
the same starting value. These are distinct
destinations, selected without asking for a
shared computation. Here success is equality on
a supplied list. There is no unseen-example test.
The answer to reuse is a path of unary functions.
A new path can fill a miss but cannot repair an
apparent success.

* Check the archived 512-call [independent
  learners](traced-compute-allocation.md#the-live-typed-learner-does-not-clear-both-controls).
  Keep each fit separate, including after the
  first search. Pair original and changed goals
  only by equal input state, and only within
  shuffle seed. Allow transfer to an unsolved
  request when its peer found a program in
  fewer calls. Try each type-compatible operation
  ending in the requested type, stopping at the
  first full match. Verify the complete path.
  Charge every execution, including failures.
* Separately try a short search of 64 calls
  starting from the other answer using
  uniform costs and the type bound, and a
  matched 64-call continuation of independent
  search. Report a full 576-call independent
  learner as a stronger control. Also use a
  path from a different root matched on input
  and destination types and path length, with
  cyclic shifts within those groups. Apply that
  path to the current input first. Measure how
  much depends on having the right peer.
* Pair by input across orders and directions.
  Retain the original workloads including
  unmatched requests. Check replay of every
  path, the archived fits and total calls.
  Separate certified distance 4+ and the two
  directions. Predict direct reuse adds less
  than 0.25 points here. Advance to live cost
  if either method improves by at least 0.25
  points overall with positive 4+, positive
  paired lower bound over no reuse and at
  least 0.10 points over its unrelated control.
  For the 64-call method require at least
  0.10 points over matched continuation too.
  These screens do not measure end-to-end
  time. No traced data, validation or test.
  Prefix `d28fr`. 2026-12-29 Pacific.

## Matching inputs alone does little on typed lists

![Combining answers across independently selected goals](../reports/learning-value-20261221/sharing-independent-goals.png)

**Continue the original search.** Starting from
a verified peer answer and searching another 64
calls lost 0.29 points [−0.43, −0.15] against
continuing the original search. On distance 4+
the loss was 0.40 [0.20, 0.61]. Both directions
agree. These goals were picked independently of
any shared path. The result is consistent with a
benefit on traced questions coming from *related
computations*, beyond merely seeing the same inputs.
The machines and success criteria also differ.

| After 512 calls | Original goals | Changed | Joint | 4+ | Extra calls |
|---|---:|---:|---:|---:|---:|
| No transfer | 40.07% | 39.63% | 39.85% | 8.63% | 0.00% |
| One step from peer | 40.07% | 39.66% | 39.87% | 8.66% | +0.54% |
| One step from unrelated path | 40.07% | 39.63% | 39.85% | 8.63% | +0.51% |
| 64 from peer | 40.12% | 39.70% | 39.91% | 8.70% | +4.71% |
| 64 from unrelated path | 40.07% | 39.66% | 39.87% | 8.64% | +4.40% |
| 64 more on same misses | 40.35% | 40.05% | 40.20% | 9.10% | +4.51% |
| Fresh independent learner at 576 | 40.98% | 40.34% | 40.66% | 9.56% | +11.11% |

* Eligible misses with a peer made up 24.35%
  of the workload. For 22.89% an unrelated
  donor was available after matching endpoint
  types and path length. Replaying the path
  on the present inputs worked without error
  on 22.75%. The one-step gain over independent
  was 0.02 points [0.00, 0.05]. With 64 calls
  the gain over an unrelated donor was 0.04
  [−0.02, 0.13]. Neither qualified for live
  timing.
* Checked all first passes, refit their updates,
  verified new paths with an independent executor
  and paired by starting state across streams
  and shuffles. Grouping used search keys, which
  preserve signed zeros. On eligible misses the
  full independent prefix was reconstructed at
  its original prices for the continuation.
  Counting just the additional calls and capping
  them at actual reuse work gave the same solve
  rate with 4.50% extra calls. This replay
  measures calls, excluding independent checks.
* Registration `09a8aedf`. See `d28fr-frozen.json`,
  `d28fr-results.json`, `launch/d28frpairs.py`,
  `launch/d28frsum.py`. 2026-12-29 Pacific.

## Before sharing a program between different tables

A function learned on a table with columns
a, b and c may use only b. Another question
about a different table might have the same
b in a different place, with rows reordered
or omitted. This is a route to sharing useful
work without identical input stacks. In
[relational program synthesis](https://www.cs.utexas.edu/~isil/relational-synthesis.pdf),
the specification constrains several programs
together. Here an apparent relationship is
itself a hypothesis. A match of observed
columns can be accidental.

* Use the previous 100k independent and
  shared solutions on excluded training sources.
  Never share across folds. For the new method
  require a donor with a different table of
  displayed inputs and fewer attempts. Project
  the recipient's columns in any order onto
  the donor's arguments. Try all arguments and
  just the ones read by the submitted expression
  when its expansion can be recovered. Require
  a one-to-one assignment, every projected input
  among the donor's displayed inputs, at least
  three distinct projected rows and a consistent,
  varying return value. Separate using all
  displayed inputs of the donor from a proper
  subset. No guessing at an unseen return.
* Rebuild the donor program to operate on the
  recipient's table. Synthesize only a direct
  call or one additional operation with a mapped
  donor, allowing other arguments as in the
  previous test. Do not use a revised program
  as a donor. Replay the entire expanded program
  on all displayed inputs. Freeze decisions
  before grading. Do not use task name, group,
  difficulty, grade or unshown examples in
  mapping, ranking or synthesis.
* Compare the previous earlier-donor rule to
  allowing new bindings with all arguments,
  then also allowing unused argument removal.
  Keep the same price and arrival rule with
  a mapped read costing three. Compare direct
  calls with extending by a step. Test whether
  insisting on the entire set of rows protects
  against accidental matches. Measure exposure
  and the potential with perfect choice over
  the existing sharing policy. Only after
  selection, check how often a new match
  crosses source boundaries.
* Predict at least half a point of extra
  opportunity from the new matches. For live
  timing require at least a quarter point of
  actual improvement over the exact-table
  control with positive change on 4+ and
  a positive paired lower 95% bound by source.
  Keep this on training only. No dev or test.
  Prefix `d28gb`. 2026-12-29 Pacific.

## Matching fewer columns adds little on excluded sources

![When a function can be carried between different tables](../reports/learning-value-20261221/transferring-columns.png)

**Stop before timing the broader matcher.**
The new matches gave the earlier-donor rule
a gain of 0.15 points [−0.05, 0.38] over
sharing within identical tables. Even a
perfect choice of whether and how to use
the new matches could add only 0.44 points.
They offered no correct answer to a question
previously left blank.

| Permitted new bindings | Solved | 4+ | Wrong | New option | Extra opportunity |
|---|---:|---:|---:|---:|---:|
| None, exact table control | 77.11% | 64.47% | 17.24% | — | — |
| Match all arguments | 77.06% | 64.47% | 17.29% | 1.36% | 0.00% |
| Also ignore unread arguments | 77.25% | 64.75% | 17.10% | 5.55% | 0.44% |
| Only direct reuse | 77.11% | 64.47% | 17.24% | 0.15% | 0.00% |
| Require another operation | 77.25% | 64.75% | 17.10% | 5.46% | 0.44% |
| Require every donor row | 77.11% | 64.47% | 17.24% | 1.36% | 0.15% |

* A different table offered a compatible
  program on 30.49% of requests, including
  7.26% still unsolved. A match across source
  programs was available on 30.39%. The
  unrestricted mapping changed the answer
  choice on 1.41%. A donor crossed sources
  on 1.17% of all requests that way. Correct
  replacements accounted for 0.19% and lost
  correct answers for 0.05%, with rounding.
  Every gain used fewer than all donor rows,
  dropped an unread argument and required
  another operation.
* Required that rebuilding the expression from
  its input reads and operations exactly recovered
  the submitted program before removing unused
  arguments. Supplied zeros at their stack slots.
  Replayed the donor and each complete candidate
  on the displayed table. Reproduced all choices
  of the earlier-donor control. Intervals pair by
  generating program. This is a batch diagnostic
  with search and matching costs omitted.
* Registration `9dc1f8c4`. See `d28gb-frozen.json`,
  `d28gb-checked.json`, `d28gb-results.json`,
  `launch/d28gbmap.py` and `launch/d28gbgrid.py`.
  2026-12-29 Pacific.
