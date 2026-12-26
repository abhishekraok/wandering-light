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
