# Can a batch of unsolved problems teach its own solution?

## Before returning to the misses, 2026-12-26 Pacific

**Let the easy questions teach the solver while the hard
questions wait.** A request can arrive before the system
has learned a useful function. If a client wants a whole
batch finished, an unanswered question could benefit from
what the solver learns **later in that same batch**. Unlike
[online service](traced-learning-during-service.md), the
system can defer an answer. Unlike a
[retry with the same frozen policy](traced-compute-allocation.md),
the second attempt uses the experience of solving the other
problems. Unlike practice for a separate evaluation, every
solution used for learning here earns its own credit.

* Use only the full mining portion of traced training,
  with the same observed input-output pairs, ID shuffle,
  three seeds and doubling schedule as the
  [ungraded pass](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev).
  No dev deployment, evaluation-only groups or locked test.
  Start from equal prices with the discovered backward
  rules. Begin with the existing 25k search. Let the
  learner form up to 96 functions and update prices
  between batches. Every submission, including a mistake,
  is final and may teach the next batch. Use **no
  feedback on correctness**.
* Collect only questions the learner could not answer.
  Solve them once with the new frozen policy at 25k.
  Also try 50k. Compare 25k with removing the learned
  calls from the same snapshot and leaving other prices
  unchanged. This tests whether the calls matter during
  the retry. Compare the result to leaving the misses
  unanswered and to giving the first attempt more time.
  Count a missing answer after the retry as a miss. Grade
  only after submission and independently replay programs.
* For the two-part job pay once for discovery and the
  original preparation, then for all search, learning and
  preparation to retry. Include startup and export.
  Compare to a one-pass learner with 50k, 62.5k, 75k,
  100k and then doubling until both median CPU and
  elapsed cover. Keep the complete job as unit of cost,
  and check order sensitivity. Report solves, wrong
  answers, misses, 4+, first vs later arrivals and use
  of inventions. Bootstrap generating programs, keeping
  the orders together. This is learning during a training
  workload. It measures neither first-encounter accuracy
  nor generalization to a disjoint workload.
* Predict the 25k retry will help most on early arrivals.
  For a useful method require half a point over the first
  covering longer pass, positive 4+ and a positive lower
  95% bound. For a claim that learned functions cause the
  gain require this lower bound vs masking the calls.
  A retry that loses mainly by duplicating work would
  motivate a **brief first search** before attempting the
  hard questions. A loss due to wrong early submissions
  would argue against it. Before testing an effect on a
  later workload require a separate comparison with equal
  total teaching costs on excluded training groups.
  Private evidence prefix `ub` in
  `checkpoints/learning-value-20261221/`.

## Early arrivals benefit most from the rest of the batch

![Deferring unanswered requests](../reports/learning-value-20261221/teach-the-batch.png)

**For a batch that can wait, a second chance pays for itself.**
The short pass solved 70.37% and deferred 12.18%. With the
final policy, retrying at the same limit solved 19.07% of
the deferred requests and got 8.80% wrong. Across the whole
batch this produced **72.69%**, ahead of **72.04%** with a
single longer pass, using **11.54% less CPU and 6.81% less
elapsed**. This compares two learning schedules on the same
ungraded training workload. The only extra information at
retry was what the solver had learned by answering the
other requests, including possible relatives of the misses.

| Attempts on the first pass and on misses | Solve | Wrong | 4+ | Covering pass | Solve on that pass | Change in points, paired 95% |
|---|---:|---:|---:|---:|---:|---:|
| 25k then 25k | 72.69% | 18.53% | 56.51% | 50k | 72.04% | +0.65 [0.06, 1.24] |
| 25k then 50k | 73.44% | 18.92% | 57.58% | 62.5k | 72.58% | +0.86 [0.21, 1.54] |

* Both gains held in every order with both clocks covered.
  The longer retry saved 5.48% CPU and 2.79% elapsed, with
  as little as 0.10% elapsed margin in one order. Against
  75k it gained 0.54 points [−0.10, 1.20]. For the short
  retry, 4+ gained 0.84 [−0.36, 2.10]. Wrong answers
  increased from 18.40% to 18.53% [−0.35, 0.62 points].
* Early arrivals gained 1.95 points [1.10, 2.83] against
  50k. The second half lost 0.65 [−1.37, 0.06]. They had
  already benefited from most of the learning by the time
  they reached the solver. The split is by arrival in each
  shuffle, keeping source groups together for uncertainty.
* Of the new solves at the short retry, 64.34% used
  learned functions. Removing the functions still got
  72.40%. **Usage overstates necessity.** Their marginal
  +0.29 points [−0.02, 0.62] missed the requirement.
* This result differs from the earlier
  [cheap fixed first pass](traced-self-paced-search.md#does-the-restart-saving-replicate).
  Here the solver learns during the first pass too, and
  the comparison matches whole-job cost. The client waits
  until the end for some answers. These rates imply
  neither better immediate service nor better transfer.

Used the first passes from `ard00-short.json`,
`ard10-short.json` and `ard20-short.json`. The fresh 50k
passes reproduced the earlier longer passes. All returned
programs passed visible replay. The frozen ungraded logger
does not grade or count the retries in its score summary.
The separate audits checked every missing ID and submission
in the row files. See `launch/unfinished.py`, `ub-grid.json`,
`ub-audit0.json`, `ub-audit1.json`, `ub-audit2.json`,
`ub-results.json` and `launch/plot-teach-the-batch.py`.
No dev or test.

## Before isolating the benefit of later experience

Keep the **same** first pass and queue. Some questions
may simply need more search. For each deferred request,
reconstruct the exact policy available at its arrival from
the visible trajectory. Retry under that policy at 25k
to verify deterministic failure, then at 50k and 75k.
Compare to retrying at 25k and 50k with the final policy.
The extra 25k for the old policy tests whether one could
instead continue the first search for the total allowance.
A fresh longer run has a different join reserve and search
order, so it only approximates continuation.

Predict a gain of at least half a point on the whole
batch for final vs original at a 50k retry with a positive
paired lower bound and a larger gain on early requests.
Report the difference conditional on deferral too, as
well as wrong submissions, 4+, learned calls and the
sensitivity to extra work. If the original policy can
recover the gain at the same attempts, prefer investigating
how to allocate work over developing another learner.
This is a mechanism test on the same mining streams,
with no use of grades in search. No clock claim. Private
prefix `ua` in the same directory.

## The same retry solves more after learning

![Early and late policies on the same requests](../reports/learning-value-20261221/later-experience.png)

**Later experience matters even when the old policy gets
more attempts.** For each originally deferred question
restore the prices and functions from when it arrived.
Rerunning that learner at 25k reproduced the original
decision, attempts and execution counts. The same requests
with the same 50k retry went from **9.87%** with that
learner to **25.20%** with the final one. That is +15.33
points [11.50, 19.39] on the deferred questions.

| Policy on retry | Retry cap | Solve among deferred | Wrong among deferred | Solve overall | Wrong overall |
|---|---:|---:|---:|---:|---:|
| At arrival | 25k | 0.00% | 0.00% | 70.37% | 17.45% |
| At arrival | 50k | 9.87% | 8.80% | 71.57% | 18.53% |
| At arrival | 75k | 15.73% | 11.73% | 72.28% | 18.88% |
| After learning | 25k | 19.07% | 8.80% | 72.69% | 18.53% |
| After learning | 50k | 25.20% | 12.00% | 73.44% | 18.92% |

* Across the job, 50k vs 50k gave +1.87 points
  [1.37, 2.40] overall and +3.32 [2.22, 4.52] on 4+.
  Gains by order were +2.34, +1.70 and +1.56.
  The first half gained 2.63 [1.86, 3.45] and the last
  half 1.10 [0.67, 1.58]. Calls to learned functions
  appeared in 28.38% of new solves before and 61.90%
  after learning.
* Giving the original policy an extra 25k still leaves
  +1.12 [0.69, 1.57] for the 25k final retry and +1.15
  [0.70, 1.62] for 50k. This measures the effect of
  learning with the first pass and deferral decisions
  fixed. Use the live comparison above for time savings.
* Only first submissions updated the model. Checked
  update histories and final arrays. Audited programs
  after sealing the runs. See `launch/arrival_retry.py`,
  `ua-grid.json`, `ua-results.json`, `ua-replay.log`,
  `ua-audit0.json`, `ua-audit1.json`, `ua-audit2.json`
  and `launch/plot-later-experience.py`.

## Before limiting the batch to unrelated requests

Only 52.80% of the full workload had no other request
from the same generating program. Earlier answers can
also have a relative arrive later. Test for transfer
**within the batch without these relatives**.

* Take one request per group in the mining split of
  training. Choose the smallest SHA-256 digest of its
  behavior ID. Keep file order, dropping later repeats
  of a source ID if necessary. The split uses source
  information only for evaluation design. The learner
  receives just visible requests and their IDs.
* Repeat the 25k practice, 25k and 50k final retries
  and one-pass controls from 50k upward as in the
  original design. Charge projection, selection and
  discovery too. Use the same seeds, seeded ID shuffle,
  grade isolation, disjoint generator bootstrap and
  cost rule as above. Check the snapshot at arrival
  on the same deferrals at 25k and 50k. Report gains
  and errors, early vs late arrivals, and 4+.
* Predict smaller gains. For evidence of transfer
  require at least half a point overall with a positive
  paired lower bound for the **same 50k retry** and a
  positive change on 4+. Separately require the original
  fixed-cost criterion vs a live learner for the 25k
  retry. Treat 50k as a sensitivity. Only consider a
  general-purpose schedule if the matched comparison
  survives. Keep any change of task family separate.
  Prefix `uq` in the same directory. No dev or test.
  2026-12-26 Pacific.

## Does delaying hard requests transfer to another machine?

Before testing on typed lists, 2026-12-26 Pacific.
One reason to expect transfer is that a failed search
cannot teach itself a successful path. Other requests
can teach a policy how to make better use of a second
chance. A reason for doubt is the frequency of failures.
When many requests remain open, restarting them can
consume most of the budget.

* Test both [typed list discovery streams](search-learning-across-machines.md#what-counting-alone-explains)
  with one request per root, on original and changed
  goals. They share the same root distribution. These
  are distinct goals with complete checks. There is no
  ambiguity about a submitted answer, no stack machine,
  no learned functions and no backward steps. Keep
  the native types, lower bounds and standard learner
  using both types and anonymous relations. Start with
  equal prices. Use the doubling rule on seeds zero
  through two. Learn from each first submission once,
  including the last batch in the final estimate.
* Primary schedule is 256 calls per request then 1024 on
  failures using the final policy. As a sensitivity try
  512 then 512. Retry from scratch. As before every
  answer is final. Replay the same initial trajectory
  but use the policy at original arrival for each
  retry, matching the limit and requests. At 512 this
  should reproduce each miss. Check the first passes
  and independently execute the witnesses.
* Compare whole batches with learning as usual at 1024,
  1280, 1536, 2048 calls then doubling until the median
  CPU and elapsed costs cover. Always include 1024 and
  1280 for the equal total allowances. Count startup,
  learning, final fit and search through export. Check
  every order and report full and conditional changes,
  4+ and halves by arrival. Pair by root across orders.
* Predict a gain on both streams comparing 1024 retries
  at final vs original prices. Require half a point on
  the full batch and a positive paired lower 95% bound
  on each before crediting transfer of the learning
  effect. Separately require those criteria vs the
  first covering learner and a positive change on 4+
  on both streams before recommending delay as a
  general scheduling rule. No dev or test. Prefix
  `ut` under `checkpoints/learning-value-20261221/`.

## Can a learner tell which failed searches have become affordable?

Before ordering the second pass, 2026-12-26 Pacific.
[Progress-driven curricula](https://arxiv.org/abs/1704.03003)
can measure how much is learned from a sample.
[Teacher-student search](https://levilelis.github.io/papers/2024/pendurkarLSS24.pdf)
seeks problems of suitable difficulty. Here a learner
has a queue of failures and would like to know which
ones it can now solve. It can estimate **how much its
own behavior would change** on a question, without
trying the question again. That can be misleading if
its new decisions are just as bad.

* Use the full ungraded training batch above, then check
  separately on the reduced batch with relatives removed.
  Keep the first pass fixed. Take the same deferred
  questions. Allow half the queue by number of requests,
  rounding down. Rank by squared Hellinger distance
  between the predicted distribution over operations at
  arrival and the one after the batch. Normalize exp of
  minus half the actual rounded prices. Identify each
  invention by its definition, since its name can be
  reassigned. Break ties by original arrival. Select
  without grades, and check against actual outcomes
  at 25k and 50k on those same deferred questions.
* Compare to oldest first, random selection in
  expectation and most recent first. Try measuring
  change on the original vocabulary alone, the mass
  on newly available functions and low final entropy.
  Age is a strong simple baseline given the observed
  first-half gain. This asks about additional value
  beyond [the failed search itself](traced-compute-allocation.md#learn-which-misses-deserve-another-try-from-earlier-rounds).
* Predict that change beats random. For a useful
  scheduler require at least 0.20 points more solved
  on the entire batch than oldest first, averaged
  across the retry caps, with a gain on 4+ and a
  positive paired lower bound on both workloads.
  They overlap. Keep the orders and both caps together
  by generating group. Include the share of actual
  retries' work chosen. Conditional intervals hold
  selections fixed. Only after this screen time a
  paying scheduler and compare against simply retrying
  more questions. No dev or test. Prefix `ug` under
  the same evidence directory.

## How many updates is it worth waiting?

Before measuring delay, 2026-12-26 Pacific. The final
batch need not be available when an answer is wanted.
When experience doubles, the solver can reconsider
earlier misses. It might also have learned a useful
idea halfway through and lost it by the final update.

* Reconstruct each intermediate snapshot on the same
  25k trajectories, first for the full batch, then
  one request per generating group. At each checkpoint,
  retry every deferred question seen to date at 25k,
  using only original submissions for subsequent updates.
  Check native attempts and decisions against the
  previous final retry and the recorded arrival control.
  Freeze selections before independent grading.
* Compare one retry at the next, second or third update
  with waiting for the end. Clamp to the final update
  including the last partial batch. Also measure taking
  the first fit when trying again at **every** update.
  Report total work in attempts, the share of misses
  ever solved, incorrect early fits, and which solves
  disappear by the end. Report 4+ and early vs late
  requests. Pair by source and keep orders together.
* Predict the next update retains half the gain and
  the second at least 75%. To try a live schedule with
  limited delay require at least 75% retained and a
  positive paired lower bound vs no retry on both
  workloads. For trying every update require an extra
  half a point overall against waiting to the end
  and at most 10% extra whole-job attempts on both
  workloads. Before recommending a method measure both
  clocks against the other live learners. Evidence
  prefix `aging` in the same directory. No dev or test.

## Can the work that finishes one batch also teach the next?

Before using the delayed answers for learning, 2026-12-26
Pacific. A solver could do a cheap first pass, reserving
most of its effort for the moment when it is better
prepared. It could then **learn from the answers it found
only on the second try**. The [earlier curriculum](traced-self-paced-search.md#does-the-restart-saving-replicate)
learned once per pass. The [first delay test](#early-arrivals-benefit-most-from-the-rest-of-the-batch)
learned during the first pass and did not teach the
learner the resulting answers. Here each submission is
both a final answer and a training example for later use.

* Use the same ID shuffle, orders, candidate budget,
  doubling updates, visible practice, discovered backward
  rules and 96 functions as above. Try 2.5k first and
  25k on any unanswered request, once. Freeze the
  intermediate policy while doing the retries. Use
  their submissions in order, then export the final fit.
  One process pays for the whole job. Also try 10k or
  25k first instead. Check the last against the earlier
  completed batch. Keep ordinary one-pass learners at
  2.5k, 25k and 50k. In all cases **every** fitting
  program teaches, including mistakes. No hidden
  grades or source programs in the updates.
* Screen on the mine workload with post hoc grading,
  and on tune as a separate future workload with 10k
  and 100k deployments given equal weight. Compare to
  25k practice. Verify deployment independently and
  check the model at each update. Track practice solves,
  wrong answers, long programs, incoming and deferred
  work, CPU and elapsed. Keep the caps and orders
  together in source-paired intervals. Report the time
  of both phases together, plus deployment. Compare
  the 2.5k first pass alone to see the effect of
  teaching with the harder answers.
* Predict an improvement in batch solve rate, and
  a small loss on future work. For a useful dual
  purpose learner require a gain of half a point
  on either workload, no loss above half a point
  on the other, better 4+ on the improved workload,
  and whole-job CPU and elapsed each at most 10%
  over the reference. For a cheaper learner require
  a 10% saving on both with neither rate declining
  more than half a point. Consider the shortest
  first pass first. To look for pure practice value,
  also advance a schedule that gains at least one
  point on future requests with both caps nonnegative
  at any practice cost. Require a separate paid test
  on excluded training groups for any promoted
  schedule. Give the cheaper policy more attempts
  to cover both clocks including training before
  claiming a gain. No dev or test. Prefix `uf` in
  the same directory.

## Transfer survives removing relatives, the scheduling win does not

![Learning and retry costs with and without related requests](../reports/learning-value-20261221/unrelated-retries.png)

**Do not recommend always retrying a short search.**
Keep one request per generating program. On deferred
requests a 50k retry improves from 8.78% to **18.24%**
when it uses what the solver learned later. Yet a single
longer first pass now does about as well as the full
schedule. The effect of changing the model and the
return on paying for a restart are different questions.

| Reduced workload | Solve | Wrong | 4+ | First pass covering both clocks | Solve on that pass | Difference in points, paired 95% |
|---|---:|---:|---:|---:|---:|---:|
| 25k then 25k | 72.03% | 17.10% | 54.24% | 62.5k | 72.85% | −0.82 [−1.52, −0.11] |
| 25k then 50k | 73.01% | 17.87% | 56.48% | 75k | 72.98% | +0.02 [−0.66, 0.70] |

* The initial pass solved 70.61% and deferred 13.16%.
  With the **same 50k retry**, later experience adds
  9.47 points [6.15, 13.08] among deferrals and 1.25
  [0.79, 1.74] to the whole batch. All orders gain.
  For 4+ the gain is 2.72 [1.56, 4.01]. The first half
  gains 1.63 [0.91, 2.43] and the last 0.86 [0.32, 1.44].
  The whole batch also incurs 0.45 points more wrong
  answers [0.11, 0.82].
* The short retry saves 16.75% CPU and 12.12% elapsed
  against 62.5k but trails even a 50k first pass by 0.75
  points [−1.36, −0.14]. The 50k pass covered both
  clocks only for order zero. With the longer retry
  the savings are 7.55% and 5.19% against 75k, with
  both clocks covered in all orders. Interval endpoints
  and differences use the unrounded rates.
* The reduced batch is also shorter and changes the
  sequence of updates. The contrast with the full batch
  does not isolate relatedness. No source-ID collisions
  needed removal. Checked reconstruction, first-pass
  parity, the frozen deferral set and independent grades.
  See `launch/unique_retry.py`, `uq-input.json`,
  `uq-grid.json`, `uq-results.json` and
  `launch/plot-unrelated-retries.py`.

## Oldest first captures most of the benefit of measuring change

The distance between the old and new action distributions
beats a random ordering. It adds almost nothing over trying
earlier misses first. Keep the simple rule if only half the
queue can be addressed. This screen budgets by requests and
does not charge for the ranking.

| Which half to retry | Full batch | Unrelated | Full retry work used | Unrelated retry work used |
|---|---:|---:|---:|---:|
| Largest policy change | 72.10% | 71.81% | 45.67% | 48.11% |
| Oldest | 72.07% | 71.76% | 46.13% | 48.34% |
| Latest | 71.33% | 71.34% | 53.58% | 51.49% |
| Largest change on primitives | 72.06% | 71.80% | 45.85% | 48.25% |
| Most mass on newly available calls | 72.10% | 71.74% | 47.07% | 48.47% |
| Lowest final entropy | 71.98% | 71.91% | 47.81% | 48.39% |
| Random in expectation | 71.71% | 71.56% | 49.87% | 49.91% |
| Retry everyone | 73.06% | 72.52% | 100.00% | 100.00% |

Solve rates include the first pass and average both
retry limits equally. Work is the share of actual retry
attempts used across both limits. Measuring change gains
0.39 points [0.17, 0.61] and 0.25 [0.06, 0.44] over
random. The gains over oldest first are +0.03
[−0.12, 0.19] and +0.05 [−0.11, 0.20] with respective
4+ changes of +0.30 and −0.10. Stop before charging
the predictor. Rebuilt the update histories and compared
the final arrays exactly before replaying selections.
`launch/ugscore.py`, `ug-ub.json`, `ug-uq.json`.
2026-12-26 Pacific.

## Learning helps on the second machine but the restart costs too much

![Typed-list opportunity and cost](../reports/learning-value-20261221/another-machine-retries.png)

**Use one pass on typed lists.** Later prices improved
the same retry on both streams, even without any new
functions. But giving the one-pass learner the same
total allowance solved more on both streams and cost
less. Each result below scores the whole discovery
stream. Intervals pair by input root, keeping the
orders together.

| Typed list goals | Retry with original prices | Retry with final prices | Improvement, points (95%) | One 1280-call pass | First covering pass, 1536 calls |
|---|---:|---:|---:|---:|---:|
| Original | 44.91% | 45.96% | +1.05 [0.44, 1.65] | 46.67% | 48.21% |
| Changed | 43.83% | 45.30% | +1.47 [0.89, 2.07] | 46.22% | 47.62% |

* After 256 calls, 64.89% and 65.46% of requests went
  to the 1024-call retry. Among those, the new prices
  improved 15.11% to 16.72% and 14.19% to 16.44%.
  The first halves of the full workloads gained 2.06
  and 2.27 points, the last halves 0.04 and 0.67.
  The gains on 4+ were 1.74 and 2.49 points.
* Against the 1280-call learner the two passes cost
  8.12% more CPU and 0.57% more elapsed on original
  goals, 6.42% and 0.22% more on changed goals. Against
  the first covering learner they lost 2.25 points
  [−2.98, −1.56] and 2.32 [−3.03, −1.65].
* With 512 calls each way, retrying with unchanged
  prices reproduced every initial miss. Using new
  prices improved whole-job solve rate by 2.73 and
  2.06 points, to 42.80% and 41.68%. A single 1024-call
  pass still solved 45.20% and 44.38%.
* Identical first passes, update digests, work limits
  and independent witness replay checked. These are
  two choices of goal on the same distribution of
  roots. See `launch/utlive.py`, `launch/utgrid.py`,
  `launch/utcheck.py`, `list-retry.log`,
  `ut-results.json` and
  `launch/plot-another-machine-retries.py`.
  2026-12-26 Pacific.

## Can an unsuccessful search tell us what to try less often?

Before changing the second search, 2026-12-26 Pacific.
The learner knows both how it approached a problem it
could not solve and what it would do now. A [change in
the whole distribution](#oldest-first-captures-most-of-the-benefit-of-measuring-change)
was of limited use for ranking the queue. Can we use
the change **within** a request to choose where to
search? This draws on [contrastive decoding](https://arxiv.org/abs/2210.15097)
and [classifier-free guidance](https://arxiv.org/abs/2207.12598).
Here the negative reference is the solver's own
earlier distribution on a failed request.

* Write p for the price model's action probabilities
  at arrival and q for those after the batch. For each
  deferred request, multiply each q by **2q/(p+q)**
  and normalize. The factor is one if the predictions
  agree. If an operation is new it gets a bounded factor
  of two. If it was more probable on the earlier search
  its price increases. Use probabilities before rounding
  and align functions by definition. Use the original
  equal distribution before any update.
* Hold the first pass and final menu fixed. On each
  workload above retry with the usual 25k and 50k limits,
  both equally weighted for the primary result. Verify
  ordinary parity. Also compare to a uniform reference
  on the final vocabulary, doubling only newly available
  functions, and raising the factor to 0.5 or 2. Compare
  solve rate, 4+ and wrong submissions, on both the
  deferred subset and the whole job. Pair by source,
  keeping orders and budgets together.
* Predict that highlighting new computations will help
  most at the short limit. Require an improvement in
  whole-job score averaging 0.20 points over ordinary
  prices on both workloads, 4+ improvement and an
  advantage over both controls before testing paid
  learning and generalization on both typed streams.
  Favor the simpler rule if doubling only new functions
  meets the same criteria against stock and uniform and
  the primary method does not. If no rule qualifies
  leave prices alone. This is an offline comparison.
  No dev or test. Evidence prefix `uc`.

### Which new computations are used in the first place?

Before classifying retry answers, 2026-12-26 Pacific.
On the original 25k trajectories and the final 25k
and 50k retries, count how much of the gain **uses
a function unavailable on arrival**. The definitions
can change at every update. Classify shown fits as
using no learned function, using only old ones,
directly applying one new function to inputs, or
using at least one new function in a composition.
Measure the share of solves with a new function at
the root, as well as the share with only one or two
non-copy operations in the whole answer. Compare
both workloads and use post hoc grades.

If at least 25% of deferred solves on both workloads
use a new function in a program with at most two
operations, try an inexpensive search that tests new
functions on pending requests. Otherwise favor ordinary
composition. This estimates the opportunity among
programs the solver found. It cannot rule out shorter
answers or prove a function was essential. Prefix `uh`.
