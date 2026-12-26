# Can one learn deep search by practising only shallow search?

## Before restricting the teacher, 2026-12-26 Pacific

The [early bootstrap](traced-fast-bootstrap.md) struggled
to pay for even a cheap fit. Today a [one-pass
learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search)
can learn from ungraded requests. What if the only
skills it practises cost about as much as enumerating
actions on the starting state? Can it learn enough
to help on requests that require much more search?
This is a test of transfer across the scale of the
computation used to teach the learner.

* Let V be the initial vocabulary size, including
  lifted actions and excluding reads. Cap practice
  at **4V** attempts on each request. Use V and 16V
  as sensitivity checks. These allowances are not
  restrictions on program length. Keep doubling
  updates, growing up to 96 functions, visible pairs
  only, order by first occurrence before shuffling,
  equal initial prices, discoveries from self-generated
  examples, 10% joins, lazy evaluation and caching.
  No practice grades or known programs even for
  ordering. Hold out entire program sources, picked
  externally as usual.
* Screening on tune only. Order zero on the full
  practice split. Compare with 25k practice and no
  practice with the same discovered rules. Compare
  frozen models at 10k and 100k. Also try 4V with
  prices alone. Measure 4+, wrong answers, actual
  practice cost and the fraction of the net
  improvement over no practice retained by each
  shallower learner. Verify every fit, control and
  grade independently. No locked test.
* Predict 4V preserves 70% of the 25k improvement
  at 100k for 25% lower practice CPU and 15% lower
  elapsed. Advance if at least 60% survives with
  both savings and 4+ also improves over no practice.
  Require at least one point of improvement by the
  reference for the ratio. Advance 16V if the primary
  misses and 16V preserves at least 85% with both
  costs down at least 10%. Do not choose V on scores.
* If advancing, use all orders on excluded sources.
  Charge every cost from preparing inputs to grading.
  Compare against 25k practice at **10k deployment**,
  giving the cheaper learner the last affordable
  deployment on both clocks. Repeat at 100k. Separately
  compare to no practice, including a handcrafted
  search, and to the same practice without inventions.
  Require a positive lower paired 95% bound, improvement
  on 4+ and consistent direction across orders before
  claiming a solve improvement or testing it on dev.
  To check how much transfers to expensive requests,
  also report scores where neither control solves
  within the shallow practice budget used on the new
  task. That partition depends on the controls and
  is only descriptive. Prefix `shd` under
  `checkpoints/learning-value-20261221/`.
