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
