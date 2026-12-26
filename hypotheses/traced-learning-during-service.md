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
