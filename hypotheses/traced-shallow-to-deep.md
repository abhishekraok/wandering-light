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

## Shallow practice saves work but misses the transfer target

![Learning with different practice allowances](../reports/learning-value-20261221/shallow-to-deep.png)

**The cheap solutions helped on tune. The gain on
longer problems faded first.** At 4V the frozen learner
kept 56.52% of the 25k solve gain at 100k. At 16V
it kept 82.61%. Neither reached the registered transfer
threshold (60% and 85%). Stop before the cost comparison
on excluded groups.

| Practice cap | Submitted in practice | Practice CPU | Elapsed | Solve at 10k | At 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|---:|---:|---:|
| No practice | — | — | — | 56.70% | 64.26% | 50.44% | 22.68% |
| V | 34.49% | −82.82% | −57.99% | 55.33% | 65.29% | 47.79% | 24.05% |
| 4V, prices only | 55.48% | −78.93% | −56.33% | 63.92% | 69.76% | 52.21% | 20.62% |
| 4V | 55.09% | −76.78% | −51.45% | 64.26% | 68.73% | 53.98% | 21.31% |
| 16V | 73.02% | −66.15% | −45.84% | 65.64% | 70.79% | 59.29% | 20.27% |
| 25k | 87.29% | — | — | 67.70% | 72.16% | 61.95% | 20.96% |

* Practice costs include preparation and rule discovery,
  relative to 25k. V is 204 operations. Every solver
  gets the same discovered inverses at deployment.
  Without any practice on requests the solver still
  pays for discovery. With 4V the learning pass itself
  took 78.55% less CPU and 60.04% less elapsed, and
  the entire job including deployment at 100k took
  51.01% and 34.39% less.
* The 4V learner kept 68.75% of the gain at 10k and
  46.15% of the 4+ gain. At 100k the 4+ share fell to
  **30.77%**. Even though 4V filled its library, prices
  alone solved more overall at 100k. One order. The
  value of reinvesting those savings remains unmeasured.

Replayed every ungraded update and checked all exported
arrays. At 25k, full parity with the original practice
programs, work and weights. Independent grading passed.
See `launch/{cheap-practice.sh,shdlib.py,plot-shallow-to-deep.py}`,
`cheap-practice.log`, `shd-results.json` and
`audit-shd*.json` in the same directory. 2026-12-26 Pacific.
