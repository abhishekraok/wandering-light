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

## New functions help inside larger expressions

**A newly available function on its own never supplied
a correct retry answer in these searches.** Pooling
successful retries across limits and orders, 48.80%
in the full batch and 56.80% with relatives removed
used a function unavailable at the first attempt.
Every such use combined it with another operation.

| Among successful retries | Full | One per generator |
|---|---:|---:|
| Only the original language | 37.05% | 31.36% |
| Uses learned calls, all available at arrival | 14.16% | 11.83% |
| A new call directly on inputs | 0.00% | 0.00% |
| A new call within a composition | 48.80% | 56.80% |

At 25k, new calls appear on 51.75% and 61.90% of the
respective successful retries. At 50k the shares are
46.56% and 53.77%. With the limits pooled, a new
function is the outermost operation in only 6.33%
and 13.02% of successes. Restricting the entire answer
to at most two non-copy operations leaves 7.23% and
9.47% using a new function anywhere. Do not build
the proposed short search. Classifying the witnesses
cannot tell us which functions were necessary. See
`launch/later_calls.py`, `uh-read.log` and
`uh-results.json` for the tree checks and classifications.
2026-12-26 Pacific.

## Emphasizing changes in the policy buys little

The failed search was a poor negative reference.
Multiplying the probabilities by the proposed factor
gained 0.08 points [−0.04, 0.21] across the full
batch and 0.02 [−0.11, 0.16] without relatives.
It raised the rate of incorrect answers more than
the rate of correct ones. Doubling new calls did
worse. Keep ordinary prices on both workloads.

Each entry is a change in percentage points over
ordinary prices, averaging the retry budgets.
The last three columns condition on deferral.

| Batch and reference | Solve | 4+ | Wrong | Retry solve | Retry 4+ | Retry wrong |
|---|---:|---:|---:|---:|---:|---:|
| Full, arrival | +0.08 | −0.14 | +0.16 | +0.67 | −0.61 | +1.33 |
| Full, uniform | +0.02 | −0.12 | +0.15 | +0.20 | −0.51 | +1.27 |
| Full, double new calls | −0.02 | −0.16 | +0.06 | −0.13 | −0.72 | +0.47 |
| One per generator, arrival | +0.02 | −0.03 | +0.08 | +0.17 | −0.13 | +0.60 |
| One per generator, uniform | +0.16 | +0.31 | −0.07 | +1.20 | +1.20 | −0.52 |
| One per generator, double new calls | −0.10 | −0.27 | −0.09 | −0.77 | −1.07 | −0.69 |

The primary change was larger at 25k (+0.11 and
+0.16 points) than at 50k (+0.05 and −0.11). The
square root of the factor gave +0.09 and +0.06 on
average. Squaring it gave 0.00 and +0.01. Nothing
qualified for a paid test. Ordinary attempts and
programs matched before independent grading. See
`launch/price_change.py`, `launch/afterprice.py`,
`uc-seal.json`, `uc-pilot.log` and `uc-results.json`.
2026-12-26 Pacific.

## Waiting two updates retains most of the improvement

**A retry after two updates retained 85.31% and
85.71% of the eventual gain.** Waiting for more
examples was particularly useful near the start.
On the full workload a retry two updates later added
2.70 points for the early half and 1.27 for the late
half. With relatives removed the gains were 1.59
and 0.86. Late requests may have to wait only until
the last partial update.

![How much of the gain remains at each wait](../reports/learning-value-20261221/how-long-to-wait.png)

Both passes allow 25k. Each cell in the last columns
compares total attempts with one retry at the end.

| Retry policy | Full solve | Full wrong | One per generator solve | Wrong | Full attempts | One per generator attempts |
|---|---:|---:|---:|---:|---:|---:|
| No retry | 70.37% | 17.45% | 70.61% | 16.24% | −26.94% | −29.57% |
| Next update | 72.04% | 18.02% | 71.51% | 16.80% | +1.70% | +1.08% |
| Second update | 72.35% | 18.27% | 71.83% | 16.96% | +1.02% | +0.52% |
| Third update | 72.54% | 18.48% | 72.01% | 17.07% | +0.48% | +0.18% |
| End | 72.69% | 18.53% | 72.03% | 17.10% | reference | reference |
| Every update until a fit | 72.89% | 18.59% | 72.12% | 17.16% | +28.30% | +28.34% |

The second update added 1.98 points [1.55, 2.45]
and 1.22 [0.88, 1.59] over leaving the requests
unanswered, with 4+ gains of 3.46 and 2.24.
The next update alone retained 72.03% and 63.49%.
Only the second meets the retention bar that early.
Carry a two-update limit to a live learner.

A hidden grader choosing the best retry would have
solved 20.93% and 11.70% of the deferred requests.
Of those, 8.92% and 7.35% were lost by the final
policy. Accepting the first visible fit was wrong
on 9.33% and 7.06% of the deferred requests. Only
0.27% and 0.17% of all deferrals had a wrong fit
followed by a correct one. Trying every time misses
both the gain and cost thresholds.

No deferred answer fed back during this reconstruction.
The policies were sealed before grading. Check
`launch/age_curve.py`, `aging-ub-seal.json`,
`aging-uq-seal.json`, `aging-ub-results.json`
and `aging-uq-results.json`. 2026-12-26 Pacific.

## The middle first pass is worth checking at equal cost

**10k followed by 25k on unanswered requests improves
the current batch.** Its effect on later requests is
promising but uncertain. It charges a little more on
both clocks. Starting at 2.5k leaves too much for the
second pass. It spends 80.08% of attempts on retries
compared with 48.64% for the 10k start, averaging
over orders.

| Practice | Batch solve | Batch wrong | Future 10k | Future 100k | Future mean vs 25k, points | Future wrong | Batch CPU | Batch elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5k | 56.86% | 12.65% | 65.18% | 70.22% | −2.52 [−4.24, −0.91] | 19.24% | −68.32% | −47.81% |
| 2.5k then 25k | 69.85% | 18.04% | 67.35% | 71.94% | −0.57 [−1.90, 0.80] | 19.19% | −5.73% | +1.27% |
| 10k then 25k | 71.57% | 18.54% | 69.19% | 73.08% | +0.92 [−0.06, 1.94] | 18.79% | +4.58% | +5.58% |
| 25k | 70.37% | 17.45% | 67.93% | 72.51% | reference | 19.42% | reference | reference |
| 25k then 25k | 72.69% | 18.53% | 68.61% | 72.85% | +0.52 [−0.41, 1.59] | 19.07% | +33.88% | +25.91% |
| 50k | 72.04% | 18.40% | 68.96% | 73.88% | +1.20 [−0.23, 2.82] | 18.16% | +54.89% | +42.51% |

Teaching the harder answers after 2.5k improved
future solve by 1.95 points [0.39, 3.63] relative to
that first pass. Against 25k the 10k start gained
1.20 [0.50, 1.91] on the batch and 2.29 on 4+,
with a rise in wrong answers. It revisited 17.06%
of requests. On tune, mean 4+ solve rose from
57.08% to 59.88%. Including deployment, CPU rose
5.21% at 10k and 4.13% at 100k. Elapsed rose 5.69%
and 5.92%. Only this schedule met the cost and gain
criteria. No pure practice candidate gained a point.

The first-pass and final retry controls reproduced
the archived searches. All intermediate and final
estimates replayed. No submission failed the visible
checks in the batch audit. See `launch/follow_misses.py`,
`launch/ufgrid.py`, `uf-measure.log` and
`uf-results.json`. 2026-12-26 Pacific.

## Before paying for the second pass on fresh generators

A solution to a request that was too hard initially
may be a valuable example, yet the budget could
instead be spent learning more per request on the
first try. Compare these uses of training compute.

* Keep the 10k start and 25k retry above. Take one
  retry at the end on every unanswered request. Also
  try the limited delay. For batch i, retry just
  after arrivals in batch i+1, using the model updated
  on those arrivals. Flush the remaining queue at
  the end. Let all retry submissions teach later
  batches, including wrong but visibly fitting answers.
  Charge extra updates and worker starts. Compare
  also with training on the initial 10k pass alone.
* Use the original three folds and orders. Practice
  one stream per training complement. Score those
  answers afterwards and independently grade frozen
  10k and 100k deployments on the excluded generators.
  Weight both deployments equally for the primary
  future-work statistic. Count each practice answer
  in both training complements, pair by source
  keeping orders and repetitions together, replay
  every update and check direct 25k practice against
  the earlier run.
* Start the ordinary one-pass control at 25k. Increase
  to 27.5k, 30k, 35k, 40k, 50k, 65k, 80k or 100k as
  needed. For each candidate use the first setting
  covering median total CPU and elapsed separately
  on practice, practice plus 10k, and practice plus
  100k. Use one control covering all three jobs.
  Sum across folds before taking medians. Do not
  choose settings by solve rate. Report any gaps
  by order. No dev or locked test.
* Predict some batch benefit survives and the future
  gain shrinks. For a better teacher require at least
  half a point on future work with a positive 95%
  paired lower bound, neither deployment declining,
  positive 4+ and no loss over half a point in the
  practice batch. For batch value reverse the roles
  of batch and mean future solve, require positive
  4+ on the batch and check whether wrong answers
  offset the gain. Require the pattern on unrelated
  requests before considering a general recommendation.
  For an earlier answer alone check whether the
  limited delay loses less than half a point on
  each workload while costing at most 10% extra on
  both clocks versus the final retry. Evidence
  prefix `ur`. 2026-12-26 Pacific.

## Spending the budget later helps the current batch

**A 10k pass and one final retry are useful when
the practice answers matter.** With CPU and elapsed
covered in every order, the gain on the current batch
was 1.19 points [0.59, 1.81]. On future work the
change was −0.12 [−0.54, 0.30]. The earlier gain on
tune did not hold up on excluded generators.

| Work scored | One 27.5k pass | 10k then 25k | Change in points | 4+ change | Wrong change | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Practice batch | 69.18% | 70.38% | +1.19 [0.59, 1.81] | +2.67 | +0.84 | −1.78% | −0.81% |
| Future 10k | 70.34% | 70.30% | −0.03 [−0.54, 0.47] | +0.19 | +0.23 | −1.46% | −0.77% |
| Future 100k | 75.08% | 74.87% | −0.21 [−0.69, 0.26] | −0.56 | +0.28 | −2.54% | −1.77% |

* Batch gains by order were 0.83, 1.24 and 1.51
  points. On 4+ the solve rate rose from 50.37%
  to 53.04%. Overall wrong answers rose from
  18.00% to 18.84%. If an error costs as much as
  a solve is worth, and declining costs nothing,
  the net gain is 0.35 points [−0.62, 1.31].
  The evidence supports a solve gain. With that
  penalty it leaves the net benefit uncertain.
* Against stopping after 10k the final retry taught
  something. It added 0.54 points [0.16, 0.92] on
  later work and 1.47 [0.74, 2.23] on 4+. Against
  the paid control the pooled future scores were
  72.58% vs 72.71%, with an extra 0.25 points
  [−0.11, 0.62] of wrong answers.
* Limiting the delay scored 69.97% on the batch
  and 72.54% on future work. That is −0.41
  [−0.75, −0.07] and −0.05 [−0.39, 0.30] versus
  waiting to the end. It meets the point thresholds
  for earlier service, with 2.68% extra CPU and
  7.19% extra elapsed for the batch. The interval
  permits a batch loss over half a point. At 30k
  a single pass still took less elapsed time on
  all three jobs. Against the covering 35k control
  the limited delay changed the batch by +0.06
  [−0.49, 0.62] and future work by −0.27
  [−0.70, 0.16]. Keep the simpler final retry
  where waiting is possible.

Replayed all updates and 25k practice, verified model
arrays and independently checked both phases. No
visible replay failed. Times include the training
complement and, on future rows, one deployment.
Source intervals keep all repetitions together. See
`launch/urgrid.py`, `launch/limited_delay.py`,
`ur-paid.log`, `ur-results.json`,
`launch/retry_net.py` and `ur-net.json`.
2026-12-26 Pacific.

## Before testing the shorter start without relatives

Repeat only the promising 10k plus 25k final retry.
In the older [25k first-pass comparison](#transfer-survives-removing-relatives-the-scheduling-win-does-not)
the batch gain disappeared without related requests.

* Start with that same one-per-generator stream.
  Within each of the same training folds retain
  only the selected IDs which belong to its practice
  complement. Charge selection and slicing, rule
  discovery, learning and search. No generating
  programs or grades in the updates. Regrade this
  new batch on its own. For deployment keep exactly
  the same excluded generators and **all** their
  variants, frozen at 10k and 100k. No requests
  within a deployment can teach each other.
* Retain the paid control grid and the combined
  CPU and elapsed criterion, and measure the 35k
  single pass even if an earlier setting covers.
  Use the same orders, score and audit rules.
  Include net benefit when an error and a success
  have opposite, equal value.
* Predict a smaller batch gain. Require at least
  half a point on this batch, a positive paired
  lower bound and 4+ gain, with mean future score
  declining by at most half a point. If it passes,
  compare the same retry with the policy available
  at arrival to isolate learning. A worse future
  score or uncertain net benefit should qualify
  any recommendation. No dev or test. Prefix
  `us`. 2026-12-26 Pacific.

## No clear gain from delaying unrelated work

![Practising on misses and applying the result later](../reports/learning-value-20261221/timing-a-retry.png)

**Keep one pass as the default.** With one practice
request per generator, the current batch gain fell
to 0.46 points [−0.12, 1.05], below the threshold.
By order the differences were +0.82, +1.05 and
−0.48. The shorter stream changes both relatedness
and how much there is to learn from. This comparison
cannot isolate either effect.

| Work scored | One 35k pass | 10k then 25k | Change in points | 4+ change | Wrong change | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Practice batch | 70.86% | 71.32% | +0.46 [−0.12, 1.05] | +0.61 | −0.02 | −8.31% | −4.14% |
| Future 10k | 69.54% | 69.70% | +0.16 [−0.32, 0.66] | −0.70 | −0.23 | −4.25% | −1.92% |
| Future 100k | 74.54% | 75.03% | +0.49 [−0.05, 1.03] | +0.51 | −0.57 | −4.26% | −3.08% |

* Against 30k (70.57% solved), retry used 0.82%
  less CPU and 0.65% more elapsed on the batch.
  The next scheduled control covered both clocks
  on every workload in each order.
* At equal reward and penalty the gain on the batch
  was 0.49 points [−0.49, 1.46]. Mean future solves
  improved by 0.32 [−0.09, 0.76] and net value by
  0.72 [−0.03, 1.50]. At 100k alone net value rose
  1.06 [0.11, 2.02]. This secondary signal is worth
  remembering if the error cost changes the goal.
* Stopping after the first 10k was worse on future
  requests by 0.98 [0.61, 1.37]. Some learning
  transfers. The question was whether another pass
  was a better way to spend that time. Stop before
  the additional policy swap.

Every practice update and deployment was checked.
No visible replay failed. See `launch/usfilter.py`,
`launch/usgrid.py`, `us-paid.log`, `us-results.json`
and `launch/plot-timing-a-retry.py`. 2026-12-26 Pacific.

## Before keeping the work of the first search

A retry can exploit a better policy. It may also
repeat expensive work. **Would it help to keep the
results of executing functions, without preserving
the old search order?** This would allow the search
policy to change between attempts, including the
definitions of invented functions.

* First measure the opportunity under favorable
  conditions. Replay the earlier unrelated 10k then
  25k training job, first shuffle across the same
  folds, only on deferred requests. Recover each
  original policy by learning from the exact earlier
  submissions. Prepare both policies in advance.
  Search the same request twice back to back, once
  with a new interpreter each time and once carrying
  the values and call results across the boundary.
  Discard the enumeration state. Require parity of
  all answers, attempt counts and terminations with
  the archived run. No new grades or tuning.
* Use fresh processes with warmed native code,
  reverse the ordering for a repeat, record direct
  search CPU and elapsed, and include creating and
  releasing the retained state in the pair. Count
  the reduction in interpreter executions separately.
  Estimate how much memory retaining many requests
  would require. This deliberately leaves out the
  cost of keeping a real queue alive.
* Predict a clear reduction in repeated execution
  but a smaller time saving. Require at least 10%
  less combined search CPU on the deferred requests
  on average with lower elapsed, or at least 5%
  projected savings for the whole job on both clocks,
  before testing an actual queue. Otherwise leave
  this as a diagnostic and revisit the learning
  question. Prefix `uw`. 2026-12-26 Pacific.

## A changed policy repeats substantial execution

**Keeping the results of function calls saved 21.63%
of search CPU on deferred requests.** The gain came
almost entirely from the second search. Its interpreter
executions fell by 32.09% and CPU fell by 32.96%.
The CPU saving for the pair in the two run orders
was 21.71% and 21.55%. This clears the diagnostic.

| Direct search on deferred work | New VM CPU s | Retain CPU s | New elapsed s | Retain elapsed s |
|---|---:|---:|---:|---:|
| First attempt | 9.74 | 9.77 | 9.97 | 10.00 |
| Retry | 18.81 | 12.61 | 19.25 | 12.91 |
| Combined | 28.55 | 22.38 | 29.22 | 22.90 |

Each attempt reconstructs its own search order,
columns and joins. The second search inherits the
interned values and memoized forward transitions.
Match calls by exact argument signature, instruction
body and occurrence among identical entries. The same
local name may refer to a different invention after
learning. Inverse calls and nested evaluations have
their own fresh caches. Both searches share the same
arena limit.

* Every program, action sequence, stopping reason,
  attempted count and retained column count matched
  the original job under both schedules. No grades
  were used. Warm rows also track retained capacity.
  Summed over pending requests in each fold these
  arrays alone would use 374.77, 391.67 and 444.83 MiB.
  A real queue will also need allocators, scratch
  space and the process serving the request.
* Serial, one CPU, mean of reversed orders. The two
  policies were already prepared and memory needed
  to survive only an immediate retry. See
  `launch/warmcache.py`, `launch/retained-src/`,
  `launch/uwbench.py`, `uw0-fresh.json`, `uw1-keep.json`,
  `uw2-keep.json`, `uw3-fresh.json`. 2026-12-26 Pacific.

## Before paying for retained work during learning

The learner should be free to reorganize its search
when new knowledge arrives. Can an answer that was
out of reach earlier become affordable by keeping
only the reusable executions?

* Replay the unrelated workload above, one question
  per generator, all three orders and folds. Learn
  on ungraded submissions. Spend 10k on first arrival
  and 25k on unanswered questions after learning
  from the intervening requests. Keep workers alive
  across updates, returning pending requests to the
  same workers. Compare retaining VM values and
  call results, rebuilding both in the same persistent
  workers and the original fresh pools. Repeat the
  original learner in this timing window. Expect
  program and price model parity with the archive.
* Charge the complete job through final model export,
  including preparation, discovery, training, search,
  memory handling and cleanup. Compare both persistent
  and original single-pass workers, giving each 25k,
  27.5k, 30k, 32.5k, 35k, 40k, 50k then doubling if
  needed. Take the first cap covering both medians
  of the sums across folds **for each implementation**.
  Check the next rung if the margin on either clock
  is below 1%. Report timing by order and memory.
  Exclude offline replay from the cost for all arms.
* Predict at least 5% less total CPU for retention
  than **both** fresh retry implementations with
  lower elapsed. Require exact answers, and report
  any implementation overhead separately from the
  retention effect. For a scheduling improvement
  require a half point solved over each covering
  single pass, positive paired lower bounds by source
  and 4+ ahead. Report errors and the effect on
  solves minus errors. The answer differences on
  this training batch at several of the caps are
  already known. The new test concerns **cost**.
  Stop before larger runs if retention itself
  fails. No dev or test. Prefix `ux`. 2026-12-26 Pacific.

## Reusing executions pays for the retry

![The cost of keeping old executions and learning a new policy](../reports/learning-value-20261221/keeping-prior-executions.png)

**Keep work that remains valid after learning.** On
unrelated training requests the new schedule cleared
both registered comparisons. A first 10k search left
18.74% of requests unanswered. Their retry used the
knowledge acquired since they arrived. Reusing the
previous executions **did not change any answer**.
It changed how much search a single pass could afford.

| Complete job | Solve | 4+ | Wrong | CPU s | Elapsed s | Median peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Original one pass 25k | 69.85% | 50.58% | 16.11% | 59.13 | 13.01 | 156 |
| Original one pass 27.5k | 70.34% | 51.26% | 16.12% | 63.13 | 13.57 | 161 |
| Persistent one pass 25k | 69.85% | 50.58% | 16.11% | 56.78 | 14.23 | 188 |
| Original retry | 71.32% | 53.16% | 16.58% | 64.74 | 13.89 | 177 |
| Persistent retry | 71.32% | 53.16% | 16.58% | 62.20 | 14.66 | 238 |
| Persistent retry and retain | 71.32% | 53.16% | 16.58% | 54.74 | 13.36 | 614 |

* Compared to resetting memory in the same persistent
  workers, executions fell 17.27%, whole CPU 11.99% and
  elapsed 8.89%. Both times fell on every order.
  Relative to fresh worker pools CPU fell 15.45%
  and elapsed 3.81%. Peak memory is the scope high
  water mark per run over a training fold and order.
  It reached 636.16 MiB with retention. At most
  459.25 MiB went into the pending evaluation tables
  and interned values. This memory grows with the queue.
* With the original scheduling the first single pass
  to cover both clocks took 27.5k. Retention gained
  **0.99 points [0.40, 1.56]** and 1.90 on 4+ while
  using 13.29% less CPU and 1.57% less elapsed.
  The changes in solves by order were +1.05,
  +1.46 and +0.44. Wrong rose 0.45 points. The
  change in solves minus errors was +0.53
  [−0.38, 1.45]. Against the persistent 25k
  equivalent the solve change was +1.47 [0.89, 2.05],
  with net +1.01 [0.11, 1.90].
* The timing margin matters. On the last order
  retention took 5.57% more elapsed than the original
  27.5k pass and 6.20% more CPU than persistent 25k.
  This passes on medians. Assignment by position
  leaves some workers idle while others are still
  searching. Check the result with dynamic assignment.

Independently reconstructed practice, verified the
exported models against the earlier runs and replayed
all submissions. The comparisons concern solving
the current batch, not future deployment. See
`launch/carry_work.py`, `launch/uxentry.py`,
`launch/uxgrid.py`, `launch/uxcheck.py`,
`bill-work-kept.log`, `ux-replay.log`, `ux-paid.json`,
`ux-results.json` and `launch/plot-keeping-prior-executions.py`.
2026-12-26 Pacific.

## Before isolating what learning adds with a live queue

Reusing calculations makes it cheaper to run a new
policy. It should make it cheaper still to keep the
old one. **Could the learner just continue working
with the prices and definitions it had at the time
of each request?**

* Assign new work from each batch to available
  workers, in place of the previous fixed stripes.
  Keep the same order for learning and return
  deferred requests to their owners. Work on the
  same unrelated requests, folds and orders. The
  objective is now strictly to answer this batch.
  No learning from the retry. Make the model update
  at the end of the first sweep common to both retry
  policies. Preserve ordinary ungraded price and
  function learning between batches in each case.
* Keep the 10k first attempts, 25k retry and cache.
  Retry with the updated prices and functions or
  those from the original arrival. Repeat both
  without a cache. Require the same decisions
  and the earlier parity with the learned policy.
  Check the cost of learning against an extension
  of the original-policy retry with retained work, against a
  dynamic one-pass solver and against the ordinary
  fresh-pool single pass. Use 25k, 27.5k, 30k,
  32.5k, 35k, 40k, 50k then doubling on the retry
  or one-pass limit to cover both median clocks.
  Extend up to coverage on **every order** as a
  sensitivity. Charge the full jobs consistently
  through the last answer and any export.
* Expect the new policy to pay for its cost with
  at least half a point over using the old policy,
  with a positive paired lower bound and 4+ ahead.
  Require the same comparison with both single
  passes for recommending this schedule. Report
  both margins, wrong answers, net at equal penalty
  and worker idle time estimated from each wave's
  search times. Require retention to save 5% CPU
  and lower elapsed against the same live schedule.
  Initial solve rates are known. The new questions
  are changes caused by the policy and sensitivity
  to timing. No dev or test. Prefix `uy`.
  2026-12-26 Pacific.

## Updating the retry policy beats working longer with the old one

![Learning during a wait versus continuing the same policy](../reports/learning-value-20261221/learning-while-waiting.png)

**The benefit comes from learning as well as reuse.**
Give the old policy enough extra search to cover
both clocks in each order. Updating still buys
**1.57 points [1.10, 2.06]** and 2.82 on 4+.
Both solvers keep the same function evaluations,
learn from the same first submissions and export
the same model. They differ in whether the retry
uses what was learned since that request first
arrived. Neither sees a grade.

| Policy and schedule | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Old retry 25k | 69.30% | 49.59% | 16.38% | 50.50 | 12.21 |
| Old retry 27.5k | 69.53% | 49.86% | 16.62% | 52.50 | 12.85 |
| Old retry 30k | 69.75% | 50.34% | 16.77% | 55.29 | 13.16 |
| Updated retry 25k | 71.32% | 53.16% | 16.58% | 51.39 | 12.45 |
| Updated, no retention | 71.32% | 53.16% | 16.58% | 58.57 | 13.57 |
| One pass 25k, original | 69.85% | 50.58% | 16.11% | 56.71 | 12.66 |
| One pass 25k, dynamic | 69.85% | 50.58% | 16.11% | 53.89 | 12.48 |
| One pass 27.5k, dynamic | 70.34% | 51.26% | 16.12% | 57.48 | 12.99 |

* At equal attempts the updated policy gains 2.02
  points [1.53, 2.52] with 1.77% more CPU and
  1.97% more elapsed. At the first median cost
  comparison, 27.5k, it gains 1.79 [1.31, 2.30].
  At 30k the savings are 7.04% CPU and 5.38%
  elapsed with 0.19 points fewer wrong. Net value
  with equal penalties gains 1.77 [1.15, 2.39].
* Against one pass the median comparison gains 1.47
  [0.89, 2.05], with 0.46 more wrong. The dynamic
  one-pass worker costs only 0.24% more elapsed.
  Requiring both clocks in each order raises that
  control to 27.5k. The gain is 0.99 [0.40, 1.56],
  with 10.59% less CPU and 4.16% less elapsed.
  Its net change of +0.53 [−0.38, 1.45] is less
  certain. For the original worker pools 25k already
  covers every order.
* With the policy held fixed, retaining evaluations
  saves 12.25% CPU and 8.22% elapsed on the updated
  retry. Median peak memory rises from 244 to 622 MiB.
  Estimate time spent waiting within a batch by adding
  the longest worker's time at each update, then
  comparing the average worker to that sum. On
  retained retries this imbalance fell from 22.79%
  with fixed assignments to 12.65% with dynamic
  first attempts. This omits dispatch and update
  time. The earlier schedule also trained on retries,
  so the difference in whole jobs cannot be attributed
  to scheduling alone.

Checked original and changed menu identities, reproduced
first-pass fits, compared cached and ordinary decisions
and replayed all submissions. See `launch/balanced_work.py`,
`launch/uyentry.py`, `launch/uygrid.py`, `launch/uycheck.py`,
`uy-paid.json`, `uy-results.json`, `uy-replay.log`,
`updating-the-menu.log` and `launch/plot-learning-while-waiting.py`.
2026-12-26 Pacific.

## Before replaying the live queue through the public command

Promote the updated retry and the optional
[answer review](traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers)
as opt-in options in the experiment CLI. Reproduce
the same one-request-per-generator folds and arrival
orders. Use the new native memory and worker pool
for retry at 25k after first attempts at 10k, with
no reviews, early reviews and all reviews. Replay
final submissions and compare the actual first,
retry and review paths, attempt counts, actions,
learned arrays and grades to the pilots. Require
identical decisions and unchanged ordinary single-pass
results at 25k. Different assignments of requests
to workers are fine.

Repeat whole-job CPU and elapsed measurements including
preparation, practice and export in fresh processes
after warming the compiler cache. For a comparison
with the public one-pass command, use 25k, 27.5k, 30k,
35k, 40k, 50k, 65k, 80k, 100k, then double until
both clocks cover **in each order**. Report first
median coverage too. Predict at least 0.50 points
on solves with a positive paired 95% lower bound
and 4+ ahead for the plain retry. Look for a gain
in solves minus errors on the reviewed runs. If
the costs diverge from the pilot, give priority to
the end-to-end replication. Prefix `uz`. Training
queue only. 2026-12-26 Pacific.

## Public retry reproduces the decisions and pays its way

![Live queue solve rates, errors, costs and memory](../reports/learning-value-20261221/public-live-queue.png)

Use the [retry option](../docs/GUIDE.md#resume-the-traced-learning-experiments)
when a queue can wait. On the training workload with
one request per generating program, **69.85% becomes
71.32%**. The gain is 1.47 points [0.89, 2.05] over
one 25k pass with the original workers. CPU falls
14.90% and elapsed 5.40%. Errors rise from 16.11% to
16.58%. Solves minus errors still gains 1.01 [0.11,
1.90]. On requests requiring at least four steps the
gain is 2.58 points. This measures answers to the queue
itself, with ungraded training on first submissions only.

| Option after a 10k start | Solved | 4+ | Wrong | Matching one pass | Solve gain | Net gain | Less CPU | Less elapsed |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Retry declines at 25k | 71.32% | 53.16% | 16.58% | 25k, 69.85% | +1.47 | +1.01 | 14.90% | 5.40% |
| Also review early | 71.98% | 54.04% | 15.92% | 27.5k, 70.34% | +1.64 | +1.85 | 14.52% | 4.19% |
| Also review all | 72.19% | 54.41% | 15.70% | 30k, 70.57% | +1.62 | +2.22 | 15.12% | 4.90% |

* Gains are percentage points at the first single-pass
  budget covering both clocks **in each order**. Net
  subtracts wrong from solved. The paired 95% intervals
  for early review are [1.06, 2.22] and [0.93, 2.76],
  for full review [1.06, 2.19] and [1.30, 3.15]. Both
  clocks at the median are already covered at 25k and
  27.5k for early and full review. Gains there are
  2.13 and 1.86 points. See the [longer retry control](traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers)
  before choosing whether to pay for review.
* Median peak memory rises from 156 MiB at 25k to
  570 MiB with retries, 797 MiB with early review
  and 1,007 MiB with full review. At the boundary
  between passes, the selected requests hold 436,
  685 and 903 MiB of native capacity respectively.
  Longer queues can cost much more. The single-pass
  comparison includes scheduling. The [policy swap](#updating-the-retry-policy-beats-working-longer-with-the-old-one)
  isolates the value of learning during the wait.
* The implementation keeps per-request value IDs
  and pure function evaluations across a change of
  policy. Each retry rebuilds its search chart. The
  public command matched all pilot paths, attempts,
  executions, learned arrays and grades for shared
  budgets. Workers and timings can change. An early
  synthetic test compared execution counts across
  different menus. It now uses the same new menu
  with and without retained calls. The regression
  suite passed apart from existing skips for empty
  lists and external corpus files.

Public code in [run](../experiments/traced_fragments/run.py),
[workers](../experiments/traced_fragments/deferred.py)
and [native memory](../experiments/traced_fragments/search.py)
at `e1e98be`. See `launch/uzgrid.py`, `launch/uzcheck.py`,
`launch/jrentry.py`, `uz-cli-tests.log`, `uz-command-tests.log`,
`uz-paid.json`, `uz-results.json`, `uz-replay.log`,
`repeating-live-requests.log` and `launch/plot-public-live-queue.py`.
2026-12-26 Pacific.

## Before putting a limit on how long a request can wait

The [public](#public-retry-reproduces-the-decisions-and-pays-its-way)
command holds evaluations across the queue. This
improves decisions but the memory and delay grow
with the workload. Can a solver with a **fixed
working set of open questions** get most of that
benefit? The earlier [wait comparison](#waiting-two-updates-retains-most-of-the-improvement)
counted updates whose size grew during learning.
The [limited delay](#spending-the-budget-later-helps-the-current-batch)
also trained on retries and ran without persistent
workers or memoized evaluations between passes.

* Use the same training workload with one request per
  generator, orders and folds. Start at 10k and learn
  only from ungraded first answers. Keep the early
  doubling updates. After a base vocabulary's worth
  of requests, stop growing the interval. Use four
  times the first batch, 204 groups, a width fixed
  without looking at later arrivals. At each multiple
  of this width and at the end, retry declines at
  25k and review all first submissions at 10k with
  the latest learner. Accept a review only if found
  sooner. Use persistent workers and the same reuse
  of evaluations between passes. Compare to deferring
  through the whole queue with **the same updates**.
* Include a single pass with this update schedule
  and the ordinary doubling single pass. Try 25k,
  27.5k, 30k, 35k, 40k, 50k, 65k, 80k, 100k and
  double until both median clocks are covered for
  each. Also check coverage in each order. Charge
  the entire job through model export, as above.
  Verify the first attempts, fits, selection, menus
  and final submissions independently.
* Measure memory in the waiting queue and peak
  memory of each job. Also report when decisions
  become final, from the start of service with all
  requests available at time zero. This is a batch
  latency measure. Files, input buffers and logs
  can still grow with the workload.
* Predict a loss of at most half a point versus
  waiting for the whole queue, with at least 30%
  lower median peak memory and 20% less time to
  the median final decision. Seek at least 0.50
  points on solves with positive paired 95% lower
  bound, positive 4+ and positive net gain against
  both covering one-pass controls. No dev or locked
  test. Prefix `bq`. 2026-12-26 Pacific.

## Before resuming the actual frontier on typed lists

[Learning while a request waits](#public-retry-reproduces-the-decisions-and-pays-its-way)
helped the stack machine. [On typed lists](#learning-helps-on-the-second-machine-but-the-restart-costs-too-much)
the new policy helped the retry, but the restart
gave away too much work. The simpler state space
suggests another way to update an unfinished
computation. Retain a representative path for each
reached state, together with the operations already
attempted from it. Recompute priorities for the
remaining edges under the new policy. This lets the
learner benefit from the answers to later questions
without redoing any completed edge.

* Use the same two typed-list training streams,
  three orders and archived 256-call first passes.
  Only those first answers teach the final policy.
  For each deferred request reconstruct the visited
  states in discovery order. Use their actual values,
  paths and used moves. Reprice each path and the
  untried outgoing moves under the final policy,
  including the relaxed type bound. Keep the first
  path to each state even if new prices would have
  preferred a later path. Continue for 1,024 more
  calls with fresh states treated as usual. No
  backward moves. Replay every new solution.
* First, check that rebuilding with unchanged prices
  reproduces the uninterrupted search with that
  policy, including tie order, solutions and calls.
  Compare repricing with this continuation, the
  archived restart and the stronger single-pass
  learner which uses its own deeper successes on
  subsequent questions. Test the same comparisons
  at 512 then 512. Freeze both schedules in advance.
  Report first and last halves, 4+, and paired
  95% intervals by input root across orders.
* This is an opportunity test with free retention
  and reordering, comparing the same maximum total
  function calls per request. Predict a gain from
  repricing over the restart, but a narrow margin
  over simply continuing. Only time and store
  frontiers live if we gain at least 0.50 points
  over both unchanged continuation and the stronger
  one-pass learner with 4+ positive, on both goal
  streams, with a positive lower bound versus
  unchanged continuation. Prefix `tq`.
  2026-12-26 Pacific.

## Closing the queue early loses much of the gain

![The cost of finishing before the final policy](../reports/learning-value-20261221/bounding-the-wait.png)

**Wait for later evidence when possible.** Holding
the learning schedule and first attempts fixed,
settling blocks early lowered solve rate from
72.10% to 70.74%, **−1.36 points [−1.73, −1.01]**.
Wrong answers rose from 15.67% to 15.92%. The final
learner was identical. On 4+ the loss is 2.38 points,
and at equal penalties net value fell 1.61 points
[−2.19, −1.04].

| Schedule | Solved | 4+ | Wrong | CPU s | Elapsed s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Close each block | 70.74% | 51.80% | 15.92% | 54.89 | 13.95 | 433 |
| Wait until end | 72.10% | 54.18% | 15.67% | 56.61 | 13.65 | 1,034 |
| One pass 30k, same updates | 70.82% | 52.24% | 16.16% | 64.06 | 13.87 | 215 |
| One pass 35k, same updates | 70.99% | 52.65% | 16.53% | 69.47 | 14.73 | 238 |
| One pass 30k, doubling | 70.57% | 51.87% | 16.30% | 64.40 | 13.86 | 222 |
| One pass 35k, doubling | 70.86% | 52.55% | 16.60% | 68.92 | 14.42 | 231 |

* Releasing after each block did save 58.12% of
  peak memory. Median retained capacity at the
  busiest boundary went from 897 to 216 MiB.
  Median decisions became final 28.95% earlier,
  at 2.16 s instead of 3.04 s. The last decisions
  took 3.58% longer. These are medians over
  individual jobs, with the entire batch available
  at entry. They include solver setup and grouping,
  and exclude earlier preparation and later writing.
  Both passes still wrote the complete answer file
  at the end.
* The early schedule needed the 35k comparison on
  both median and individual order costs. Differences
  were −0.25 points [−0.75, 0.25] against the same
  updates and −0.11 [−0.62, 0.40] against doubling.
  The full queue beats the same controls by 1.11
  [0.55, 1.68] and 1.25 [0.68, 1.82]. It also wins
  by 1.28 and 1.53 at its first median matches, 30k.
  Both clocks include preparation and export.
* A block was 204 groups, about 20.8% of a stream.
  Early decisions and delayed decisions use the
  same selection rule. Verified the first passes,
  action expansions, models and final grades.
  See `launch/bounded_queue.py`, `launch/bqentry.py`,
  `launch/bqgrid.py`, `launch/bqcheck.py`,
  `bq-paid.json`, `bq-results.json`,
  `bq-replay.log`, `learning-with-bounded-delay.log`
  and `launch/plot-bounding-the-wait.py`.
  2026-12-26 Pacific.

## Before separating the memory of the request from the work done on it

A cheap solution could be returned immediately. For a
harder question, can the learner discard the execution
cache and still wait for enough useful experience?

* Use the original doubling schedule and the same
  training folds and orders with one request per
  generator. Keep first attempts at 10k, retries
  for unanswered questions at 25k. No review as
  training data. Compare the public retained queue
  reviewing all submissions to **no retention of
  native evaluations**. Keep the request and first
  path for evidence. Recompute the second search
  from scratch with the final model.
* The primary schedule also makes a submission final
  immediately if it was found within **10% of the
  initial search budget**. All other submissions
  receive the same 10k review as in the public full
  queue. Keep only strictly earlier answers. Compare
  to full review with no retention to measure what
  the immediate decisions lose. Require identical
  decisions between full reviews, and for every
  shared first or second attempt, ignoring cache
  hits and worker assignments. Measure the time to
  final decisions as in the block experiment.
* Compare to the ordinary single pass at 25k, 27.5k,
  30k, 35k, 40k, 50k, 65k, 80k, 100k then doubling
  until both whole-job clocks cover at the median
  and in each order. Look for at least 0.50 points
  better than the covering comparison with a positive
  paired 95% lower bound, 4+ and net ahead. Require
  at least 50% less peak memory and 20% earlier
  median decisions than the retained queue for
  the primary rule. Predict memory savings and a
  loss under half a point relative to full review.
  This bounds memory devoted to execution. Inputs
  and outputs still scale with work. No dev or test.
  Prefix `bcq`. 2026-12-26 Pacific.

## The pending moves can be worth more than a restart

![Changing the order of the remaining calls on typed lists](../reports/learning-value-20261221/repricing-the-frontier.png)

**Advance both schedules.** The biggest change is
at 512 calls followed by 512 more. Continuing the
original work with new prices gains **3.48 points**
on the original goals and **3.72** on the changed
goals over restarting with the same updated prices.
It also gains about a point over each uninterrupted
control. These comparisons charge calls only.

| Goals and call limits | Restart | Continue unchanged | One pass | Reprice | Gain over one pass [95%] | Gain on 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Original, 256 + 1024 | 45.96% | 46.31% | 46.67% | 47.46% | +0.80 [0.16, 1.45] | +1.32 |
| Changed, 256 + 1024 | 45.30% | 45.55% | 46.22% | 46.74% | +0.51 [−0.07, 1.10] | +0.91 |
| Original, 512 + 512 | 42.80% | 45.21% | 45.20% | 46.28% | +1.08 [0.46, 1.70] | +1.71 |
| Changed, 512 + 512 | 41.68% | 44.34% | 44.38% | 45.41% | +1.03 [0.48, 1.58] | +1.58 |

* Rebuilding the pending queue with unchanged
  prices reproduced uninterrupted search with the
  same learner, including path and call count. At
  256, updating prices gains 1.15 [0.55, 1.77] and
  1.19 [0.59, 1.81]. At 512 the gains are 1.06
  [0.48, 1.67] and 1.06 [0.48, 1.65].
* The separate one-pass learner gets to learn from
  its deeper first answers throughout practice.
  Against it, first-half gains were 1.88 and 1.24
  points at 256, 2.16 and 1.81 at 512. Later
  changes were −0.28, −0.21, 0.00 and +0.25.
  The two choices of goals use the same input
  distribution. Paired intervals keep orders
  together by input root.
* Reconstructed policies from first submissions,
  matched training digests and model fingerprints
  and executed the answers independently. See
  `launch/reprice_edges.py`, `launch/tqgrid.py`,
  `tq-results.json`, `tq-open.log` and
  `launch/plot-repricing-the-frontier.py`.
  2026-12-26 Pacific.

## Before paying for the open frontier

Can the typed learner afford to keep the search
open? Run the same two training streams and orders
with live workers. Work stays with its owner. At
the end of practice, continue each unfinished
search with the remaining calls and new prices.
Carry each starting budget forward with its own
remaining limit. Require the same first updates,
final policy and decisions as in the diagnostic.
Also run the unchanged-price continuation live.

* Compare with a single uninterrupted learner
  using the same worker arrangement. Each job
  includes startup, fitting, work distribution,
  answer checks, export and cleanup. Time each
  separately and record peak memory. Audit all
  submissions and updates outside that interval.
* Compare at equal total call limits, then give
  the one-pass control 1,024 through 1,536 calls
  in steps of 64, then 1,664, 1,792, 2,048 and
  doubling if necessary. Start each comparison
  at its original total. Use the first cap covering
  both median CPU and elapsed for each stream and
  schedule. Also check each order. Rotate order
  and interleave the first common budgets with
  live cells. Pair as in the opportunity test.
* Predict extra storage and queue rebuilding will
  cost most of the gain, especially at 512. Require
  at least half a point with positive paired 95%
  lower bound and 4+ ahead on both streams for
  the same schedule against the median covering
  comparisons. If overhead dominates, consider
  deferring only early requests, where the price
  change helped. Keep the two goal sets distinct.
  Prefix `tql`. 2026-12-26 Pacific.

## Before trying to predict the value of waiting

There is little reason to delay a decision if the
learner will reach the same one later. Can the
change between its most recent policies forecast
which requests benefit from waiting? The earlier
[progress experiment](traced-learning-progress.md)
weighted training examples by improved search cost.
Here only the decision to wait changes. Do updates
provide evidence beyond how early a request arrived?

* Use the [live queue policy swap](#updating-the-retry-policy-beats-working-longer-with-the-old-one)
  at the same limits, plus both goal streams and
  budgets in the [typed continuation](#the-pending-moves-can-be-worth-more-than-a-restart).
  Focus on unanswered first attempts. Their eventual
  answers under the arrival and final policies are
  known. These alternatives cannot alter practice
  because only first submissions teach. Compare whole
  stream solve rates under different assignments
  of the later policy. On stack also report errors.
* Consider room to wait on **half** of the outstanding
  requests. For each, compute the variation distance
  between action probabilities on that same input
  under the two latest fits, from actual rounded search
  prices. Align invented functions by signature and
  body, using zero for an unavailable action. Give
  requests before the first fit maximum priority.
  Give the top half the later policy, breaking ties
  by a fixed shuffle. Compare with taking the first
  half in arrival order, delaying half at random
  in expectation, waiting on every problem and
  waiting on none.
* Also rank within each arrival batch, and
  compare with the same share at random there.
  As a diagnostic only, try the actual change
  from the arrival policy to the final one. It
  uses future information. This is a ranking
  test. Choosing a cutoff from the whole queue
  does too. No claim on latency or elapsed time.
* Expect early arrival to account for most of
  the gain. Require an improvement of 0.25 points
  over earliest first and positive lift within
  batches before testing live adaptive selection,
  with a positive paired lower bound on stack
  or on both typed goal sets for one schedule.
  If early selection preserves at least 80% of
  the full gain on a machine, prefer testing it
  first. Resample by source or root. Training
  streams only. Prefix `tlp`. 2026-12-26 Pacific.

## Retaining the question is sometimes enough

![Recomputing calls when the queue cannot keep them](../reports/learning-value-20261221/remembering-the-request.png)

**Waiting for new knowledge matters more for accuracy
than saving evaluations.** Full review with and
without the cache returned identical programs on
this workload. Recomputing cut peak memory by 74.07%
while costing 15.89% more CPU and 11.04% more
elapsed. It still beat one 40k pass at covering
cost, **72.19% vs 71.26%**, +0.93 points [0.34,
1.53]. On 4+ the gain was 1.32. Wrong answers
fell from 16.76% to 15.70%. The net gain was
1.98 [0.99, 3.00]. The solve gain by order
was +1.56, +1.22 and 0.00.

| Decision | Solved | Wrong | CPU s | Elapsed s | Peak MiB | Median final s |
|---|---:|---:|---:|---:|---:|---:|
| Full review retaining calls | 72.19% | 15.70% | 56.45 | 13.37 | 1,038 | 2.88 |
| Full review recomputing calls | 72.19% | 15.70% | 65.41 | 14.84 | 269 | 3.55 |
| Recompute, accept easy | 72.03% | 15.86% | 63.53 | 14.42 | 266 | 3.28 |
| One pass 35k | 70.86% | 16.60% | 71.11 | 14.77 | 206 | 2.11 |
| One pass 40k | 71.26% | 16.76% | 76.80 | 15.57 | 203 | 2.27 |

* Making early decisions on submissions found within
  10% of the initial limit finalized 46.53% of
  requests at their first answer. This missed the
  latency criterion. The median fell in the final
  batch, 13.96% later than with retained calls.
  It cost 0.16 points [0.07, 0.26] of accuracy.
  The 90th percentile was also in that
  batch. These times measure final decisions in
  the implementation, which waits for the whole
  review batch. The answer file is written later.
* Against the one-pass 35k control, early acceptance
  gains 1.18 points [0.61, 1.75], with 1.77 on
  4+ and net +1.91 [0.97, 2.86]. It saves 10.65%
  CPU and 2.35% elapsed. The 35k and 40k controls
  for the two recomputation schedules cover both
  clocks at the median and in every order. The
  retained implementation needed only 27.5k as
  its control in this run.
* This is a memory tradeoff for a training queue.
  The learner still reads and logs each request.
  Search timing, exhaustion of native arenas and
  calls made can differ when recomputing. On these
  attempt budgets matching searches produced the
  same decisions. All final models and submissions
  checked. See `launch/bcqentry.py`, `launch/bcqgrid.py`,
  `launch/bcqcheck.py`, `bcq-paid.json`,
  `bcq-results.json`, `bcq-replay.log`,
  `reconsidering-without-storage.log` and
  `launch/plot-remembering-the-request.py`.
  2026-12-26 Pacific.

## Before exposing recomputation in the public solver

Add an optional switch to retry and review without
retaining native state. Repeat full review on the
same training streams with original doubling
updates and the same limits. Require no memory
carried across attempts, identical decisions,
all 4+ grades and identical final model arrays
compared with the retained run. Require at least
half the peak memory saved. Check this against
both the public and private retained jobs.
This is a reproducibility test on training.
No new benchmark claim. Prefix `cqpub`.
2026-12-26 Pacific.

## Accounting for the cost of keeping a search open

![Live typed search at equal calls and covered cost](../reports/learning-value-20261221/cost-of-open-search.png)

**Use an uninterrupted search on typed lists for now.**
The same changes in call order still give a better answer
at equal call limits. Keeping open work, assigning it back
to its owner and changing the queue cost more than the
extra work a single pass needs to catch up.

| Goals and limits | Extra CPU at equal calls | Extra elapsed | Reprice | One pass covering both clocks | Change in points [95%] | Change on 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Original, 512 + 512 | +39.00% | +33.02% | 46.28% | 48.92% | −2.64 [−3.33, −1.97] | −3.36 |
| Changed, 512 + 512 | +40.27% | +30.81% | 45.41% | 48.37% | −2.96 [−3.65, −2.29] | −3.99 |
| Original, 256 + 1024 | +22.15% | +16.01% | 47.46% | 49.38% | −1.91 [−2.61, −1.24] | −2.57 |
| Changed, 256 + 1024 | +20.23% | +6.51% | 46.74% | 48.81% | −2.07 [−2.75, −1.42] | −2.77 |

The first covering caps were 1,664 and 1,792 respectively,
also covering each order. The conclusion holds inside the
budget. At 1,344 calls the uninterrupted learner solves
47.22% and 46.72%, using less CPU and elapsed than the
512 pause. At 1,408 it solves 47.62% and 46.93%, using
less of both than the 256 pause.

For 512 on original goals, peak memory grew from 236
to 824 MiB. Even reopening without changing the order
took 62.00 CPU seconds, against 63.84 for new prices
and 45.93 for one pass. Almost all the overhead was
already present before using the new policy.

All paths, calls, pending work, policies and grades
matched the earlier reconstruction where comparable.
Replayed first submissions and completions, checked
updates, model arrays and timing receipts. See
`launch/tqlive.py`, `launch/tlgrid.py`,
`launch/tlcheck.py`, `tql-results.json`, `tql-replay.log`
and `launch/plot-cost-of-open-search.py` in
`checkpoints/learning-value-20261221/`. 2026-12-26 Pacific.

## Earlier requests benefit most from waiting

![Select by arrival or recent policy change](../reports/learning-value-20261221/which-requests-can-wait.png)

**Use arrival order.** Allowing the earliest half of
unanswered stack requests to use the final policy retains
77.53% of the benefit of updating on every miss. The
proposed measure of recent change does worse in every
comparison. Even knowing how far the policy will move
by the end of the queue buys only 0.03 points on stack
[−0.09, 0.16] over picking the earliest.

| Machine | Never wait | Random half | Earliest half | Recent change | Always wait | Change vs earliest in points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 69.30% | 70.31% | 70.87% | 70.26% | 71.32% | −0.61 [−0.92, −0.32] |
| Original, 512 | 45.21% | 45.74% | 46.29% | 45.87% | 46.28% | −0.43 [−0.80, −0.05] |
| Changed, 512 | 44.34% | 44.88% | 45.35% | 45.20% | 45.41% | −0.16 [−0.50, 0.20] |
| Original, 256 | 46.31% | 46.89% | 47.36% | 47.00% | 47.46% | −0.35 [−0.69, −0.04] |
| Changed, 256 | 45.55% | 46.14% | 46.47% | 46.37% | 46.74% | −0.11 [−0.46, 0.25] |

* Stack errors are 16.38% if none wait, 16.46% for
  earliest, 16.59% with recent change and 16.58% for
  all. Selecting by change **within** a batch shifts
  solves −0.12 points [−0.31, 0.07] vs random on stack.
  On typed lists these shifts range from +0.08 to +0.24.
  Each interval includes zero.
* At 512 both typed streams keep at least 95% of the
  gain with earliest first. At 256 retention is 90.77%
  and 77.61%. So try the earlier requests live at 512
  first. Stack falls just below the 80% retention goal.
* Every unanswered request still gets a second search.
  Waiting only determines which policy that search can use.
  Holding first submissions and training fixed gives an
  estimate of the information gained, with no claim about
  memory, latency, or the performance of learning from
  longer initial searches on later requests. The halfway
  point of the unanswered queue is known only in hindsight.

Rebuilt all policy fits from ungraded first submissions.
The endpoints match the original comparisons. The random
column is an expectation. Intervals pair orders by generating
program or input root. See `launch/tlp.py`, `tlp-results.json`,
`tlp-analysis.log` and `launch/plot-which-requests-can-wait.py`.
2026-12-26 Pacific.

## Recomputing through the public command

**Use `--recompute-retries` when memory is scarce.**
The [public retry command](../docs/GUIDE.md#resume-the-traced-learning-experiments)
with `--review-answers all` and recomputation solved
72.19% with 15.70% wrong and 54.41% solved on 4+.
All first, candidate and final decisions, final grades
and model arrays matched the earlier jobs with saved
work. The public command carried no native evaluations
between passes.

| Full review on the training queues | Median peak MiB | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|
| Public, retained | 1,007 | 54.00 | 12.92 |
| Public, recomputed | 258 | 62.27 | 14.34 |
| Pilot, retained | 1,038 | 56.45 | 13.37 |
| Pilot, recomputed | 269 | 65.41 | 14.84 |

Recomputation cut peak memory by 74.34% vs the public
original and 75.11% vs the retained pilot. It took
15.32% more CPU and 11.02% more elapsed than the
public original. These are separate reproduced jobs,
not rotated timing trials. Peak is the median across
jobs. Time includes input preparation and combines
the fold jobs before taking the median across orders.

See `launch/cqpubgrid.py`, `launch/cqpubcheck.py`,
`cqpub-results.json`, `cqpub-replay.log`,
`cqpub-tests.log` and the [implementation](../experiments/traced_fragments/deferred.py).
2026-12-26 Pacific.

## Before reserving continuations for early arrivals

Can earlier requests afford to wait if we keep a compact
representation of unfinished work? Fix **512 first calls
and 512 more** for the first half of the input stream.
Here the cutoff is known from queue length, independent
of the outcomes. Give later requests the entire budget
on arrival. They teach with the full answer. Check
256 + 1024 separately. Also keep the earlier all-wait
schedule with the same implementation.

* Each state's attempted moves form a prefix in the
  original priority order. Store its length and use it
  to schedule just the remaining moves after the update.
  Use the same queue implementation on uninterrupted
  controls. Check path, calls and policies against
  the previous live jobs where they should coincide.
* On the same training streams and orders compare with
  a single pass under this implementation and the earlier
  single pass. Start at the equal total limit, advance in
  steps of 64 through 1,536, then 1,664, 1,792, 2,048
  and doubling if needed. Cover median CPU and elapsed
  and check order by order. Report memory and later
  scores separately. Pair by input root.
* Predict a smaller timing gap. Require at least half a
  point gain, positive paired 95% lower bound, and 4+
  ahead on both goals at the primary schedule against
  both covering comparisons. Stop optimizing this
  representation if neither schedule pays for itself.
  Prefix `tll`. 2026-12-26 Pacific.

## Sharing the faster queue with the control changes the conclusion

![Waiting on the first half of arrivals with a smaller queue](../reports/learning-value-20261221/who-can-afford-to-wait.png)

**Stop here for typed lists.** Waiting on early arrivals
solved 46.42% on original goals and 45.39% on changed
goals at 512 + 512. Against the earlier implementation
that looks like a clear improvement on both goals at
lower cost. Both solvers can use the faster queue. The
remaining gain at covered cost is small and uncertain.

| Early wait | One pass, equal calls | One pass, covering | Wait | Change vs covering in points [95%] | 4+ change |
|---|---:|---:|---:|---:|---:|
| Original, 512 | 45.20% | 46.19% | 46.42% | +0.23 [−0.30, 0.76] | +0.34 |
| Changed, 512 | 44.38% | 45.28% | 45.39% | +0.11 [−0.35, 0.57] | +0.39 |
| Original, 256 | 46.67% | 47.62% | 47.59% | −0.04 [−0.60, 0.53] | −0.03 |
| Changed, 256 | 46.22% | 47.54% | 46.70% | −0.83 [−1.40, −0.27] | −1.08 |

* Each state queues only the next group of actions with the same priority.
  At a pause, states sharing an action order and the
  same tried prefix share one record of the actions
  already taken. At 512, holding only early requests cut peak
  memory on the original goals from 744 MiB to 501 MiB.
  An uninterrupted run with the compact queue used
  232 MiB. The extra CPU was 6.39% and 6.78% on the
  two goal sets. With everyone waiting it was 11.43%
  and 14.57%. The original queue cost about 40% extra.
* At 512 the faster uninterrupted control covers median
  CPU and elapsed at 1,152. The first half changes
  +1.52 and +0.57 points, the second −1.06 and −0.35.
  Covering each shuffle on changed goals takes 1,216,
  giving −0.34 overall [−0.82, 0.14]. For 256 the
  median covering caps are 1,408 and 1,472. Waiting
  on everyone loses at covered cost for both budgets.
* With the previous implementation as control, both
  early schedules fit at equal calls on median clocks.
  The 512 gains are +1.22 [0.67, 1.77] and +1.01
  [0.53, 1.49] and fit each order. These gains reflect
  both changes together. The earlier timings were
  reused. Hold input roots together when interpreting
  these training results.

Checked answer replay, fits, every previous call count,
path and pending count on unchanged searches, and the
shared first stages on mixed schedules. Evidence in
`launch/tqlight.py`, `launch/tllgrid.py`, `launch/tllcheck.py`,
`tll-paid.json`, `tll-results.json`, `tll-replay.log` and
`launch/plot-who-can-afford-to-wait.py`. 2026-12-26 Pacific.
