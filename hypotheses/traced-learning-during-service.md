# Should a solver practise before answering its first request?

## Before comparing the same workload from a cold start, 2026-12-26 Pacific

**Can it spend the practice budget on the questions people
actually ask, and learn from its answers as it goes?**
[An online learner](traced-learning-without-requests.md#online-comparisons-including-discovery-2026-12-25-pacific)
already improves on its first encounters.
[Shallow practice](traced-choosing-questions.md#less-practice-per-question-beats-the-chooser-2026-12-26-pacific)
can buy time for better search. Try removing separate
practice altogether. Charge learning time as well as search,
motivated by [real-time continual learning](https://arxiv.org/abs/2302.01047).
Use [predict then learn](https://doi.org/10.1007/s10994-012-5320-9).
Here the next batch waits for the update. The learner
receives no grades or corrections.

* Work entirely on the mining portion of traced training.
  For each existing held-out fold treat its requests as the
  work to do, once each. Order by the same shuffled source
  groups, seeds 0, 1 and 2. A request and every copy of its
  generating program must be answered before any of its
  submissions can teach the learner. Never update from the
  current batch until all of its answers are committed.
  Use the first answer, including an incorrect one, or
  record a miss. No second chance or rescoring of old tasks.
  This is an online training study. Nothing learns on tune,
  dev or the locked test.
* For the main control, first pay for solving the disjoint
  complement of the fold at 50k. Learn from submissions
  only, with the [ungraded path](traced-practice-horizon.md#reproduction-in-the-shared-runner-before-measuring).
  Freeze and serve the workload at 50k per request. Also
  check forward practice with the same two-way deployment,
  and keep the earlier multipass result as context. Match
  the earlier `ro` fits and the first deployment trajectories.
  Include discovery, practice, updates, grading the served
  answers and startup. Use a common precomputed mapping of
  source IDs to ranks for scheduling. Exclude deriving that
  benchmark split from both bills. Report how much practice
  is charged. Never charge the offline baseline for grading
  practice it need not grade.
* The stream learner starts each held-out fold with an empty
  state. Use the same one-operation discovered inverses,
  uniform starting prices, lazy execution and call caching,
  lifted actions, 10% join reserve, ridge estimate, bounded
  function memory and doubling updates. No prior training
  on the complement. An external evaluator scores every
  attempt at service. Only the inputs, outputs and returned
  actions can affect the next update. Check the policy at
  each boundary. Freeze the estimate between updates.
* Begin at 50k, then give the online rule extra deployment
  work in increments of 25%, 50%, 100%, then double until
  both CPU and elapsed of the prepared learner are covered.
  Use the last affordable and first covering points, also
  against forward preparation. Sum the folds per order
  before taking medians. Expect a loss at 50k. Predict a
  gain of at least one point and better 4+ after reinvesting
  against the prepared two-way learner. Check first and last
  halves separately for evidence of a cold start.
* Compare also with no updates using equal prices and
  discovered backward steps, and with the given prices
  and handwritten steps. Include discovery only where
  used. Give fixed search the same opportunity to spend
  the available time. Attribute a gain to online learning
  only if it beats the fixed alternatives. Report paired
  95% intervals by generating program, keeping all orders
  together. Require a positive lower bound and better 4+
  at costs no higher for a solve claim. Because earlier
  tasks influence later ones, include the individual
  order results and treat the intervals as conditional.
  Do not use this result to justify training on evaluation
  requests.

Evidence goes under `checkpoints/learning-value-20261221/`
in the main checkout.

## Starting empty costs too many early answers

![Solve rates, keeping every first answer](../reports/learning-value-20261221/cold-starts.png)

**Keep some practice.** The prepared learner answers
73.63% correctly with a 50k limit. Its practice costs
59.97% of total CPU and 57.54% of elapsed time, using
ratios of medians. Even that much extra search cannot
replace what the learner knows when the first requests
arrive.

| Training and search | Solved | 4+ | CPU s | Elapsed s |
| --- | ---: | ---: | ---: | ---: |
| Practise both ways, serve at 50k | 73.63% | 57.96% | 185.50 | 28.77 |
| Practise forward, serve at 50k | 73.71% | 58.38% | 164.90 | 25.73 |
| Learn as requests arrive, 50k | 68.79% | 50.94% | 93.96 | 15.78 |
| Learn as requests arrive, 100k | 70.29% | 53.09% | 129.36 | 20.98 |
| Learn as requests arrive, 200k | 71.26% | 55.24% | 186.69 | 29.56 |
| Fixed equal prices, 200k | 66.83% | 48.17% | 206.13 | 29.46 |
| Given prices and rules, 200k | 71.26% | 54.07% | 127.01 | 17.18 |

At 100k, the last affordable limit, learning during service
trails two-way practice by 3.34 points [2.35, 4.37]. It
loses across orders by 2.83, 3.31 and 3.90 points. Relative
to forward practice it loses 3.43 [2.37, 4.50]. At 200k
it exceeds the two-way budget by 0.64% CPU and 2.74%
elapsed and still loses 2.37 [1.38, 3.39]. Even randomizing
between caps to spend the budget in expectation leaves
a 2.47 point deficit [1.49, 3.47].

### A smaller gap later in the stream

At 200k the first half loses 4.55 points [3.21, 5.90]
but the second half scores 73.09% against 73.29% for
two-way practice, −0.19 [−1.37, 0.98]. At the affordable
100k the gaps are 5.62 and 1.07 points respectively.
Halves refer to each fold and order. These are conditional
intervals by source. Earlier submissions can change later
predictions.

Learning online does beat the empty fixed learner at
100k vs 200k by 3.46 points [2.36, 4.57]. But handwritten
prices and joins at 200k cost less than online learning
at 100k and lead it by 0.97 [−0.23, 2.19]. At their
first covering limit of 400k they lead by 2.48 [1.31, 3.67].
This does not establish an advantage over all fixed rules.
The next useful comparison is to give practice a small
head start and compare with stopping learning there.
Start by checking the [shortened practice curves](traced-practice-horizon.md).

The practice weights and search decisions matched the
earlier ungraded runs. Reconstructed every online update
from preceding submissions and matched the first empty
batch to the equal-price control. All independent grades
agreed. The first analysis reused a local name for a label
and failed to save the report. Renamed it and replayed the
analysis. See `launch/{service.py,srvread.py,service-srv.sh}`,
`srv-prices.json`, `srv-verified{,-retry}.log`,
`srv-verified.json` and `audit-srv*.json`.

## Can practice end after one request group per operation?

Registered 2026-12-26 Pacific. The [prefix experiment](traced-practice-horizon.md#much-of-the-gain-arrives-early)
suggests early learning has a high return. Waiting for
service to start wastes too many early answers. Try a
small initial investment and then resume learning during
the work that already needs doing.

* Use the same groups and order as above. Starting from
  equal prices, practise forward at 50k until the ordinary
  doubling schedule reaches the size of the lifted
  vocabulary in source groups. That is the third update,
  with no need to know the length of the stream. Learn on
  submitted programs with no external grades. Stop there
  or continue from exactly the same training state. Include
  the cost of saving and restoring state, and report the
  cost of carrying the estimator. Retain no tasks or paths.
* Give both learners the ordinary discovered backward
  steps in service. In the continuing learner, apply the
  same doubling schedule to the cumulative stream. Start
  from the saved policy and update after the number of
  served groups equals the number used in practice, then
  double again. Keep groups intact. Score every first
  answer before the learner sees its own program. Learn
  only from its own submissions, including when wrong.
  Check that both variants give identical answers up to
  the first update and independently reconstruct each
  subsequent estimate. At the same cap, the difference
  is due to additional learning.
* Use the full forward preparation at 50k from the
  [cold comparison](#starting-empty-costs-too-many-early-answers)
  as cost reference. For each arm try 50k, 62.5k, 75k,
  100k and then double until both total clocks are covered.
  Include backward discovery, practice, inference, learning
  and grading. As before add across folds and take medians
  across the same orders. Compare the last affordable caps,
  then give freezing enough work to cover the continuing
  learner on both clocks. Compare against an empty start
  on the existing doubling grid.
* Screen on order zero. Proceed to the remaining orders
  if either learner comes within one point of full
  preparation overall and two on 4+ at an affordable
  limit, or if continuation adds at least half a point
  over freezing at the common affordable limit. Predict
  a gain of one point on the requests after the first
  update and a smaller gain overall. Require positive
  source-paired lower 95% bounds and a gain at 4+ at
  covered cost to credit a solve improvement. For a cost
  result require both clocks at least 10% lower and the
  interval to exclude a loss over one point. No training
  or decisions on tune, dev or locked test. Evidence
  prefix `warm` in the same directory.

### Continuing changes the later answers

For the first order, starting with **20.99% of practice**
and keeping the learner on beats freezing it by 1.12
points [0.39, 1.90] at the common affordable 100k,
71.21% to 72.33%. At 4+ this is 54.63% to 56.32%.
The continuing learner uses 1.89% less CPU and 0.54%
more elapsed time. On requests after the first update,
58.55% of the workload, the gain is 1.91 points
[0.66, 3.21]. Freezing and spending 200k reaches
72.33% too, costing more on both clocks. The continuing
learner still trails full preparation at 50k by 1.36
points [0.24, 2.53]. This qualifies for the repeat
across orders.

Rebuilt every estimate from its earlier submissions
without labels. Matched all weights, training digests
and decisions before the first update. Initially the
independent check restarted the doubling schedule at
zero, splitting the second resumed batch too soon. Its
digest comparison caught this. Recomputed boundaries
from the total work seen and reran only the audit.
See `launch/{warmcell.py,warmrunner.py,warmproof.py,practice-and-continue-warm.sh}`,
`warm0-{times,proof}.json`, `warm0-verify.log` and
`warm0-check.log`. 2026-12-26 Pacific.

## Which part of an update improves later answers?

The first order suggests that updating while serving
a request stream can pay even without an acceptance
signal. The solver can learn both **which operations to
try** and **which new functions to make available**.
In the first order at 100k, 1.07 points of the 1.12
point gain come from changes where the winning program
was never submitted earlier. This is a descriptive
decomposition. Count the winning expanded program
among all prior submissions before that update, whether
correct or wrong. Count gains positively and losses
negatively, always over the whole stream. This permits
new uses of old functions and answers to similar
questions. See `launch/warmdetail.py` and
`warm0-decomposition.json`.

* If the gain is at least half a point at the common
  affordable cap over all orders, repeat there on the
  exact same training streams. Keep the entire
  interaction up to the first service update unchanged.
  Each stream then has just one remaining batch.
  Take each request's rounded integer prices for the
  primitives as one block and the set of learned
  functions **with their own prices** as the other.
  Use old or refreshed versions of each, independently.
  Do not use a new normalization to reprice a frozen
  block. Verify that keeping both reproduces freezing,
  and that refreshing both reproduces continuation.
  Only submitted programs train the student.
* Predict the refreshed calls matter more. Average
  each block's improvement over updating it first or
  second. Comparing the two contributions then reduces
  to comparing calls alone with primitive prices alone.
  Report paired 95% intervals by source across the
  whole stream, later requests only, 4+ and order
  sensitivity. Require a positive lower bound on the
  difference and an advantage at 4+ to identify a
  stronger component. Check errors too. A gain from
  refreshing calls includes repricing retained calls.
* This is a diagnostic at fixed search limits. It
  computes both policies to isolate their effects.
  Do not infer a speed benefit from it. No dev or
  locked test. Evidence prefix `wmx`. 2026-12-26 Pacific.

## One update improves the remaining answers

![First responses with a short practice period or full preparation](../reports/learning-value-20261221/learning-during-use.png)

**Keep updating after a short start. Keep full practice
when it is affordable.** At 100k, after 20.95% of
the original practice, updating improves first answers
from 71.55% to 72.45%, +0.89 points [0.44, 1.36].
Wrong answers fall from 19.71% to 19.16%, −0.55
[−0.96, −0.15]. Gains in the separate orders are
+1.12, +0.73 and +0.83 points. Every order gets
one update during use. Grading is for measurement.
The learner simply uses its previous submissions,
including the errors.

| Limit | Freeze | Update | Change in points [95%] | Freeze 4+ | Update 4+ | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50k | 70.06% | 71.23% | +1.17 [0.70, 1.65] | 53.09% | 54.21% | −1.04% | −1.89% |
| 62.5k | 70.61% | 71.68% | +1.07 [0.62, 1.53] | 53.70% | 55.01% | −2.85% | −0.71% |
| 75k | 71.05% | 72.07% | +1.02 [0.59, 1.47] | 54.21% | 55.71% | −1.27% | +1.85% |
| 100k | 71.55% | 72.45% | +0.89 [0.44, 1.36] | 54.87% | 56.04% | −1.09% | +1.40% |
| 200k | 72.80% | 73.62% | +0.81 [0.39, 1.25] | 57.07% | 57.91% | −1.99% | +0.75% |

**Where does it help?** At 100k the first 42.44% of
answers are identical by design. After the update
71.20% becomes 72.75%, +1.55 points [0.76, 2.36].
Across the whole stream, winning programs absent from
all earlier submissions account for +0.86 points
[0.41, 1.32] of the net gain, versus +0.03 [−0.03,
0.10] from replays. The learner wins on 1.80% and loses
on 0.91%. On 0.91% it wins using a newly available
function. That last overlap need not be causal. Both
weights and functions change. The [block comparison](#which-part-of-an-update-improves-later-answers)
qualifies.

**What does it cost?** The median checkpoint is 1.00
MiB and takes about 3.5 ms to write and 7.0 ms to
load. The two shorter limits pass the solve comparison
against freezing on these timings. At the common
affordable 100k the closest covering frozen control
on the original grid gets 200k. Updating trails it by
0.36 points [−0.83, 0.13] but saves 28.44% CPU and
23.22% elapsed. That meets the registered cost criterion.
Against an empty start at 200k it leads by 1.19 points
[0.49, 1.92] and 0.80 on 4+, saving 23.65% CPU and
20.54% elapsed.

**The cost of starting early remains.** With full
forward preparation, 50k gets 73.71%. Updating at
100k saves 13.56% CPU and 8.73% elapsed but gives
up 1.27 points [0.45, 2.09] and 2.34 on 4+. Before
the first update the shorter learner gets 72.04%
against 74.90%. Afterwards it is nearly even, 72.75%
against 72.83%. This comparison includes the extra
search the shorter learner can buy.

Training sources only. For each order sum the folds
including discovery, preparation, saving, search,
learning, prediction and grading. Report medians across
orders. Costs move with order. At 100k updating takes
from 1.89% less to 5.99% more CPU, 0.54% to 7.38%
more elapsed than freezing. Grouped 95% intervals
condition on the observed trajectories and keep all
orders of a source together. Reconstructed all updates
and verified independent grades. Evidence as above
plus `launch/practice-and-continue-warmfull.sh`,
`practice-and-continue-warmfull.log`,
`warm012-{times,proof,decomposition}.json`,
`audit-warm*.json` and `launch/plot-learning-during-use.py`.
2026-12-26 Pacific.

### Before matching the small cost difference more closely

At the common affordable 100k, 1.40% more elapsed time
triggers a doubling of search for the control. Take new
timings in both directions. Repeat continuing and
freezing at 100k twice and include the original jobs.
Keep the identical earlier practice and discovery
charge. Rotate the order. Check outcome and work
parity on repeats. Give freezing 110k, 125k, 150k and
then 200k, in order until covered. Use both new timings
for each additional cap. Include the existing 200k
if that is needed. Sum folds, then take medians over
the same repeats per order and then over orders.
Also check whether the cost ordering holds for every
presentation order. I expect updating to lead by at
least half a point at the refined covering point. Keep
the registered solve criterion and scope. No dev.
Evidence prefix `wcost`.

## An update helps through both prices and functions

![Primitive prices and reusable functions both help the full stream](../reports/learning-value-20261221/two-parts-of-learning.png)

After the common service prefix, using the new
primitive prices and keeping the old functions helps
about as much as keeping the old primitive prices
and updating the functions. A function update includes
its definition and its own search price. These are
live interventions on excluded training sources with
100k search limits. The learner observes its first
submissions, including mistakes, with no access to
the grades. First answers count.

| Update | Whole stream | After update | 4+ | Wrong |
|---|---:|---:|---:|---:|
| Freeze | 71.55% | 71.20% | 54.87% | 19.71% |
| Primitive prices | 72.02% | 72.02% | 55.29% | 19.53% |
| Functions with prices | 72.06% | 72.07% | 55.76% | 19.29% |
| Both | 72.45% | 72.75% | 56.04% | 19.16% |

* Averaging each block's contribution over the two
  settings of the other, primitive prices add **0.43**
  points [0.08, 0.78] and functions **0.46** [0.20,
  0.74]. Their difference, +0.03 [−0.38, 0.46],
  does not resolve which matters more. In the later
  batch alone the contributions are +0.75 [0.14,
  1.35] and +0.80 [0.35, 1.28].
* On longer programs the function block adds +0.82
  [0.32, 1.35] and the primitive block adds +0.35
  [−0.26, 0.97]. Even there the difference is
  uncertain, +0.47 [−0.28, 1.21]. Orders differ by
  +0.70, +1.12 and −0.42 points on this contrast.
* Reconstructed estimates, integer prices on every
  request, definitions and alignment of inverse
  rules. Checked parity with both policies before
  mixing them and independently graded all answers.
  The first reconstruction used the default numerical
  library thread count and failed an array digest.
  Matching the training job's single-thread setting
  reproduced the saved arrays exactly. Retained the
  original search output. Both predictions run on
  each later request, so these timings have no
  operational interpretation.

See `launch/{warmmix.py,warmmix_test.py,wmxtrial.py,plot-two-parts-of-learning.py}`,
`components-of-change-wmx.log`,
`components-of-change-wmx-check.log`,
`wmx-diagnostic.json` and `audit-wmx*.json`
in `checkpoints/learning-value-20261221/`.

### Is the library gain due to inventing new functions?

Every previous definition survives this update,
matched by the underlying operation pattern. Depending
on the fold and order, retained definitions occupy
11.11% to 34.78% of the refreshed library. Their
positions usually change. A reused name need not
denote the same program.

Split the previous function intervention into successive
changes. Starting from the old calls in the old order,
substitute only their refreshed integer prices. Then
reorder them to match the subsequence they occupy in
the new library. Finally insert the newly learned calls.
Align inverses to the active menu. Always compute prices
using the same complete estimators before restricting
either menu. This isolates the value of **being allowed
to execute** the new programs at the refreshed prices.
Any effect of new functions on normalization is already
in the prices of the retained ones.

Use both frozen and refreshed primitive prices, averaging
the effects as before. Reuse the earlier endpoints,
verify the same first batch and reconstruct the price
maps, active definitions and training histories. Predict
that adding functions contributes over half the 0.46
point gain. For a claim that it dominates, require a
positive lower paired 95% bound for that step over the
sum of the two earlier steps and a positive effect
at 4+. Report the changes in wrong answers too. Keep
the same folds and orders, search limits and bootstrap
by source. This is a conditional attribution along a
particular path. No speed or dev claim. Evidence prefix
`wrt`. 2026-12-26 Pacific.

## Continued learning beats a longer frozen search

![After a short start the update improves answers and reduces mistakes at lower cost](../reports/learning-value-20261221/learning-or-more-search.png)

**Keep updating when there was little time to prepare.**
On the [same streams](#one-update-improves-the-remaining-answers)
of excluded training sources, the frozen solver with
10% more attempts is the first to spend at least the
continuing learner's CPU and elapsed time. Both pay for
20.95% of the usual initial practice. The continuing
learner uses 5.82% less CPU and 2.70% less elapsed.
It improves first-answer solve rate by **0.73 points**
[0.27, 1.19] and lowers wrong answers by 0.57 points
[0.16, 0.97]. Per-order gains are +0.97, +0.44,
+0.78. Both clocks fit in every order.

| Requests | Freeze 110k | Update 100k | Change in points, 95% |
|---|---:|---:|---:|
| Whole stream | 71.72% | 72.45% | +0.73 [0.27, 1.19] |
| Before update | 72.23% | 72.04% | −0.19 [−0.38, −0.04] |
| After update | 71.34% | 72.75% | +1.41 [0.64, 2.20] |
| 4+ throughout | 55.15% | 56.04% | +0.89 [0.05, 1.76] |
| 4+ after update | 55.21% | 56.99% | +1.78 [0.38, 3.25] |
| Wrong throughout | 19.73% | 19.16% | −0.57 [−0.97, −0.16] |

The initial loss is expected because freezing gets
more search even before the update. Afterward the
continuing learner uses earlier submissions including
incorrect programs. It never revises those answers.
This passes the registered **solve** criterion. The
savings miss the 10% cost criterion. At equal 100k
limits freezing still costs 1.16% more CPU but
uses less elapsed time (updating takes 1.50% more).
Full forward preparation remains ahead on overall
accuracy at 73.71% with more preparation time.

The refined comparison replaces the coarse 200k
covering point for this question. Repeated serving
and grading, including any online learning, from the
same prepared states. Used the original plus two
new timings at 100k, two new timings at 110k,
summed folds within a run, then took medians within
each order and across orders. Reproduced submitted
programs, grades, work and refreshed weights at 100k.
Source-paired 95% intervals condition on the observed
trajectories. Different early requests could change
the update. No dev or locked test.

See `launch/{wcost.py,wcerr.py,plot-learning-or-more-search.py}`,
`matching-freeze-wcost.log`, `wcost-proof.json`,
`wcost-detail.json` and `audit-wcost*.json` in
`checkpoints/learning-value-20261221/`.

## New functions account for most of the library gain

![Holding earlier prices fixed while introducing new functions adds 0.41 points](../reports/learning-value-20261221/new-functions.png)

**Making new functions executable accounts for
89.47% of the improvement from refreshing the
library** in this intervention. The library accounts
for about half of the whole update's gain. The other
half comes from repricing basic operations. The
fraction is a point estimate conditional on the path
through the interventions. All search limits are
100k. This comparison runs multiple estimates and
says nothing about timing.

| Change to the library | Solve before | Solve after | Points, paired 95% | Change at 4+ |
|---|---:|---:|---:|---:|
| Reprice existing functions | 71.79% | 71.84% | +0.05 [−0.06, 0.16] | +0.14 |
| Refresh their relative order | 71.84% | 71.84% | 0.00 [−0.02, 0.02] | 0.00 |
| Allow the new functions | 71.84% | 72.25% | +0.41 [0.15, 0.69] | +0.68 |

* Adding the functions beats the earlier steps
  combined by 0.37 points [0.07, 0.67]. The gain
  from additions is positive in every order and
  on 4+ [0.19, 1.19]. It lowers wrong answers
  by 0.41 points [0.20, 0.64]. Conditional on
  frozen primitive prices the gain is 0.57 points,
  versus 0.26 with refreshed primitive prices.
* After the shared first batch the new functions
  improve 71.69% to 72.41%, +0.72 [0.27, 1.18],
  and lower errors from 19.59% to 18.87%. Longer
  programs gain 1.17 [0.33, 2.07].
* Each row averages equally over the original
  and refreshed primitive prices. The first two
  steps explicitly match original functions by
  pattern regardless of recycled names. Validated
  the ordering, integer prices and inverse indices
  in the active menus. Checked original prefix,
  final model arrays from the submitted programs
  and independent grades. Intervals by source across
  all presentation orders on the same training folds.

See `launch/{warmretain.py,warmretain_test.py,wrttrial.py,plot-new-functions.py}`,
`adding-functions-wrt.log`, `wrt-diagnostic.json`
and `audit-wrt*.json` in `checkpoints/learning-value-20261221/`.

## Continuing from a bounded checkpoint

The [run guide](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
shows `--save-stream-state` and `--resume-stream` for
the doubling learner. This stores feature sums and
products, candidate counters, the number of groups
served and training metadata. It does not keep
requests or their action histories. Supply disjoint
streams. The separate price snapshot remains usable
with `--model`.

The original prefix, an ungraded continuation and
a scored continuation reproduced the archived order
zero trajectory on the first training fold. Checked
the decisions, costs in attempts, update histories
and saved numeric arrays including the next state.
The private check first imported the wrong checkout
and later tried to read a private digest field from
the public output. Fixed the checker and compared
the arrays directly, then ran it in the shared tree.
See `launch/resumecheck.py`, `recmirror2-check.json`,
`recprod-check.json` and `recprod-parity.log`.
2026-12-26 Pacific.
