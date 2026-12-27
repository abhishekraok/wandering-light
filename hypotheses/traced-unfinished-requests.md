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
