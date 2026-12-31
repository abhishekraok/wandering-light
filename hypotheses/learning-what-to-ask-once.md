# What should a learner ask for once and remember?

[Choosing which names to ask about](learning-a-plan-before-its-functions.md#a-plan-can-tell-the-learner-which-names-to-ask-about)
helped a planner starting from scratch on
each request. A learner that keeps answers
cannot spend its whole allowance on every
request. Should it acquire a general library
once, or wait until a problem needs a function?

## Before spending a single allowance across a stream

* Keep the same training-only exclusions,
  independent frozen planners, learned
  assignments including mistakes and graded
  search. Allow a total of 25% of the names
  per stream, rounding up. Answers persist,
  no refund. The mapping provider already
  learned the assignments. This measures
  communication and search work, excluding
  its training cost. No dev or locked test.
* Form short streams with capacity eight.
  Randomly pack whole generating sources,
  largest first. Keep related requests
  together and order sources randomly.
  Resample streams for paired 95% intervals
  after averaging the same observation draws.
  Randomly interleave the same requests as
  a secondary check.
* Estimate the demand for each name on this
  request including calls inside templates,
  as in the cold test. Learn a threshold by
  replaying shuffled blocks of eight earlier
  practice requests. In each block rank names
  by maximum demand across requests. Use the
  median across blocks of the last affordable
  score. Buy every new name above that price
  in priority order while budget remains.
  Compare to buying by rank with the same
  calibration, an even allowance per step,
  buying half of the remaining supply each
  step, buying once for the first request,
  and buying once by the prior. Include a
  calibrated threshold ignoring templates.
  The planner sees no future requests, grades
  or replies before freezing questions. Check
  against unrestricted replies and separately
  charged per-request purchases.
* Predict the threshold improves over the
  prior by at least a point at 100k with a
  positive lower bound, no loss on long
  tasks and at most 2% extra proposals.
  Require the same bound against buying for
  the first request to credit saving budget.
  To credit score calibration, require a
  positive lower bound over calibrated rank
  and both simple schedules. Otherwise prefer
  the simpler rule. Report the first and
  second halves and 10k. Separate a gain
  from a reduction in average communication.
  Prefix `d28uo`, 2026-12-30 Pacific.

## Remembering replies narrows the advantage of choosing questions

![One library across a stream](../reports/learning-value-20261221/a-library-for-a-stream.png)

**The advantage over a fixed list was
uncertain at 100k.** Demand above the learned
threshold solved 72.37% vs 71.67% for the
fixed prior, up 0.70 points [−0.21, +1.60].
Long programs fell 0.70 [−2.18, +0.76].
The rule missed the primary target despite
5.05% fewer attempts, 3.08% fewer executions
and 11.11% fewer replies.

| How to ask | Names at end | 10k solved | 100k solved | 100k long | 100k wrong |
|---|---:|---:|---:|---:|---:|
| Prior | 25.06% | 64.54% | 71.67% | 56.32% | 18.85% |
| First request | 25.06% | 64.59% | 71.85% | 56.51% | 18.53% |
| Even | 24.93% | 65.16% | 71.89% | 53.46% | 19.09% |
| Half remaining | 25.05% | 65.50% | 72.19% | 55.38% | 18.96% |
| Direct calls | 21.98% | 63.05% | 70.35% | 52.62% | 20.17% |
| Rank | 22.83% | 65.61% | 72.32% | 55.24% | 18.95% |
| Score | 22.28% | 65.84% | 72.37% | 55.62% | 18.96% |
| All | 100.00% | 69.05% | 74.78% | 60.07% | 18.05% |

* At 100k, scoring by demand including
  templates gained 2.01 points [1.22, 2.86]
  over looking at direct calls alone. It
  gained only 0.05 [−0.26, +0.36] over
  calibrated rank and 0.18 [−0.42, +0.80]
  over halving. Choice based only on the
  first request started well at 73.48%
  in the first half but fell to 70.19% in
  the second, vs 72.77% and 71.96% for
  score. Interleaving requests preserved
  its overall 72.37%. At 10k the score
  gained 1.30 points [0.26, 2.36] over
  prior but again lost on long tasks.
* The score asked about 2.80% of names
  per request on average and exhausted
  the budget on 33.72% of streams. In
  a subsequent accounting check, charging
  the earlier cold 12.5% policy only for
  distinct names gave 29.92% per stream.
  That exceeded the cap on 85.14% of
  streams. Score saved 25.55% of those
  replies and lost 0.21 points [−0.75,
  +0.34] against its 72.58%.
* Regenerated all requests and thresholds.
  Verified incremental purchases, replies
  and activated libraries. Regraded all
  programs, including the previous controls.
  Intervals pair entire streams. Purchase
  rates per stream weight streams equally.
  Scores weight requests equally. The
  sender still learned everything in advance.
  Registration `41374779`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28uo-questions.json`, `d28uo-answers.json`,
`d28uo-frozen.json`, `d28uo-results.json`
and `d28uo-unions.json`. Under `launch/`
see `d28uoask.py`, `d28uoanswer.py`,
`d28uogrid.py`, `d28uoscore.py` and
`d28uocost.py`.

## Before paying to identify the functions

Remove the sender. The only evidence about
meaning is the same archive of anonymous
practice programs with a noisy desired input
and output per program. Can the planner learn
the names it will actually need by running a
few tests? A test can identify a function when
all its other functions have been identified.
A new answer makes more tests usable.

* Use the same grouped streams and observation
  draws. Allow 2k actual candidate applications
  per request, unused balance carried forward.
  Never see later requests. Keep the archive
  and frozen policy. Start every stream with
  no assignments. At a test with exactly one
  distinct unknown name, try every compatible
  function at all occurrences of that name.
  One vote for each that passes, no vote for
  an inconsistent test. Combine votes across
  tests and accept a unique leader with at
  least one vote. Freeze that name, even if
  mistaken. Continue from the new assignments.
  Burn incomplete test work without a vote.
* For each accessible name use its shortest
  available test, ties in seeded order. Prioritize
  names by predicted demand, compared to demand
  from direct calls only, the practice prior,
  shortest test regardless of name, random
  names and demand per estimated application.
  For the last divide by test length times the
  number of compatible functions. Count the
  work to identify each name once, even when a
  physical cache speeds up repeated simulations.
* Freeze assignments before consulting names
  and grades. First ask what share of the
  independently **solved** original practice
  programs on excluded requests have *every*
  operation correctly identified at time of use.
  This is coverage of an existing solution,
  distinct from generating a new one. Compare
  to learning the full language in advance
  and report the share of its work. Verify
  the focused test against all replacements
  on sampled traces. Use paired 95% intervals
  by entire stream, averaging draws first.
* Expect two points over prior and shortest
  test with positive lower bounds at 2k. Run
  actual synthesis if either demand rule passes
  or covers 65% of independent solutions with
  at most 15% of full identification work.
  Require a positive lower bound over direct
  calls to credit template information. Keep
  silent on elapsed time. No tune, dev or
  test. Prefix `d28uq`, 2026-12-30 Pacific.

## Demand per cost learns useful names early

![Identifying all operations at the time of use](../reports/learning-value-20261221/learning-on-demand-from-callers.png)

**The planner can guide the experiment that
teaches it how to execute its own plans.**
With 8.55% of full identification work per
stream, prioritizing demand divided by cost
identified every required call on 64.78% of
independently solved training programs. This
gained 9.26 points [7.79, 10.77] over the
prior and 12.24 [10.54, 13.98] over choosing
the cheapest looking test by length. The next
question is whether it helps synthesis.

| Priority | First half | Second half | Identified | Long | Work vs full |
|---|---:|---:|---:|---:|---:|
| Random name | 17.51% | 54.18% | 35.47% | 30.53% | 8.60% |
| Shortest test | 34.84% | 70.99% | 52.55% | 45.80% | 8.57% |
| Practice prior | 41.31% | 70.32% | 55.52% | 45.35% | 8.53% |
| Predicted direct use | 53.90% | 69.71% | 61.64% | 49.05% | 8.57% |
| Include uses in templates | 56.73% | 70.80% | 63.62% | 52.30% | 8.56% |
| Divide that by estimated cost | 58.82% | 70.99% | 64.78% | 54.38% | 8.55% |
| Learn in advance with leads | 95.90% | 95.87% | 95.88% | 91.15% | 100.00% |

* Accounting for templates added 1.98 points
  [1.06, 2.90] over direct use. Accounting
  for costs on top of this added 1.16
  [0.40, 1.96]. With both, 81.30% had
  assignments for all calls. Wrong guesses
  cost the difference to 64.78%. Incomplete
  tests used 1.95% of the work. They were
  discarded. A wrong commitment can affect
  choices throughout the stream.
* Scores refer to correct original ordinary
  practice solutions on excluded requests,
  with at least one non-read call. Including
  erroneous submissions too gave 62.35%
  identification for demand per cost vs
  53.51% for prior. Checked the masking,
  recomputed tests against the full replacement
  engine for every distinct selected context,
  and checked every sequential vote and bill.
  The simulator could reuse identical test
  results between streams but charged in full.
  Work counts actual uncached applications
  inside a test. It excludes generating the
  archive, learning the policy, choosing the
  tests and searching for new programs.
  The full control trains once per stream,
  which matters for a long-lived service.
  Paired by stream, 95% intervals.
  Registration `0cb5aa4a`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28uq-frozen.json`, `d28uq-results.json`
and `d28uq-*-chosen.json`. Under `launch/`
see `d28uqone.cpp`, `d28uqgrid.py` and
`d28uqscore.py`.

## Before using the new assignments in search

* Use the same frozen public planner, upper
  limits and grouped streams. Recover the
  guesses at each step and bind the known
  functions. Include every request and all
  ordinary operations. Use the same distribution
  over unassigned operations as before.
  Never reveal a correct name to the solver.
  No training on the stream answers.
* Compare all previous rules. Add dividing
  direct use, the prior and constant demand
  by estimated cost. Cross-check previous
  answers with all replies and with fixed
  and verified search. Freeze all guesses
  before use. Regrade programs independently.
  Measure attempts and executions as well as
  application costs. Count the cost of asking
  again in a different stream. Intervals by
  entire stream after averaging draws.
* At 100k expect demand per cost to beat
  prior by at least a point with a positive
  lower bound, no loss at 4+, and at most
  2% extra attempts. Check at 10k and across
  the halves. Require positive lower bounds
  against the corresponding cost controls
  before crediting the effect of templates
  or the cost estimate. Compare to the
  unrestricted language as well. This is a
  search and learning work test. Whole-job
  time is a separate question. No dev or
  test. Prefix `d28ur`, 2026-12-30 Pacific.

## Before transferring to ordinary Python functions

Does learning on demand depend on the stack,
its learned expressions or the native probe?
Try [the Python function tests](learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them).
Use the typed list searches and the original
training exclusions. In this language the
learner often knows the meaning of a name
for free because only one implementation has
its type. Give everyone those answers.

* From the first stream use noisy callers
  with one coordinate as the primary teacher
  and all clean coordinates as a replication.
  Include tests that mention one name. Hide the
  implementations and target programs. Supply
  only a Boolean predicate and the sequence of
  names each test can call, and give each
  name all compatible implementations. Count
  applications including refusals with caching
  inside a single test. Solve one unknown at
  a time. Accept a unique leader after each
  test and keep it. Charge for discarded
  incomplete trials.
* Fit the same conditional operation model
  to the anonymous paths using the public
  typed input and goal features with relations,
  PCG regularization 16 and an add-one prior.
  No learned functions in this test. Predict
  demand on second-stream requests from
  unseen roots. Also fit with endpoint types
  alone. Use shuffled streams with capacity
  eight within each exclusion, drawn once
  with seed 4526.
* Give each stream a new learner and 64 new
  applications per request, carrying unused
  work. Check 128 as well. Compare demand
  per estimated cost and demand alone with
  both encoders, prior per cost and prior
  alone, cheapest test by estimated cost,
  shortest test and random names. Use the
  same choices and tie breaking as for the
  stack. Include certainty from types alone
  and paying to learn the whole mapping with
  the earlier iterative learner.
* Freeze all assignments before checking
  complete programs and actual outputs on
  new inputs. Treat missing assignments as
  misses. Pair by stream after averaging
  observation draws. Expect two points
  in identification over both the prior per
  cost and the cheapest test with positive
  lower bounds, also positive for execution
  and on clean lessons. Require a separate
  gain over type-only predictions to credit
  relations. Check demand without costs as
  a simpler alternative. This tests learning
  across languages. No timing, stack dev or
  locked test. Prefix `d28us`, 2026-12-30
  Pacific.

## Learning on demand transfers to Python functions

![Which tests teach useful operations on typed lists](../reports/learning-value-20261221/which-python-functions-to-test.png)

**A learner can choose the tests by predicting
which calls a new program may need.** With
noisy lessons and 64 new applications per
request, predicted demand per estimated cost
identified 24.45% vs 17.85% by practice
frequency per cost. This gained 6.59 points
[4.85, 8.39]. Actual execution on new inputs
gained 6.63 [4.89, 8.43] to 24.57%.
Using only input and output types to predict
demand sufficed here. The clean teacher gave
a larger improvement and showed a benefit
from relations between examples.

| What to test | Noisy 64 | Noisy 128 | Clean 64 | Clean 128 |
|---|---:|---:|---:|---:|
| Free assignments from types | 5.67% | 5.67% | 5.91% | 5.91% |
| Random name | 10.74% | 15.52% | 21.31% | 40.57% |
| Shortest test | 13.71% | 22.52% | 32.81% | 62.24% |
| Cheapest test | 13.27% | 21.87% | 32.21% | 61.24% |
| Prior | 12.79% | 20.31% | 33.29% | 55.65% |
| Prior per cost | 17.85% | 26.94% | 50.18% | 70.21% |
| Use from types | 22.36% | 32.25% | 59.79% | 77.40% |
| Use from types per cost | 24.49% | 33.41% | 63.73% | 79.86% |
| Use from examples | 24.17% | 33.90% | 64.17% | 82.39% |
| Use from examples per cost | 24.45% | 33.74% | 66.39% | 82.87% |
| Full iterative learning | 76.04% | 76.04% | 98.07% | 98.07% |

* Scores require every call to have the
  correct implementation when the request
  arrives. Under the noisy teacher at 64
  the main rule gained 11.18 points [9.32,
  13.09] over cheapest first. The estimated
  cost itself added 0.28 [−0.99, +1.53]
  vs using demand alone. With clean lessons,
  the effect of richer features at fixed
  cost weighting was +2.65 [0.36, 5.00],
  vs −0.04 [−1.20, +1.18] with noisy ones.
* The smaller budget used 1.38% of full
  iterative learning calls for noisy lessons,
  1.72% for clean. In the simulator each
  test was charged up to the remaining
  allowance and discarded if incomplete.
  Identical calls shared work within a test.
  A separate cache across simulations had
  no effect on the charges. A real deployment
  needs to stop before executing more than
  the allowance.
* Verified the held inputs, tests, choices,
  per-test work and operator identities by
  independent replay after freezing. Verified
  the previous full control. The clean
  observations match across draws. Resampled
  entire streams, 95% intervals. This asks
  about identifying a previously found chain,
  distinct from solving a new problem.
  Registration `7930af9f`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28us-shown.json`, `d28us-frozen.json` and
`d28us-results.json`. Under `launch/` see
`d28usteach.py`, `d28usactive.py`,
`d28uslearn.py` and `d28usscore.py`.

## Before making the learner reusable

Keep a small implementation with explicit
test dependencies, arbitrary pure Python
functions, fixed choices after acceptance
and a real cap on uncached applications.
Allow a prior or a forecast to set demand.
Use the same shortest eligible test and
demand per cost by default. Carry any balance
to the next request. The caller can shuffle
tests once to vary tie breaks. Infer free
singletons at initialization.

* Repeat the Python clean and noisy streams
  under both limits for predicted demand per
  cost and prior per cost. Require identical
  choices and bills at every request, including
  incomplete trials. Verify the actual count
  by wrapping the operations. Also check on
  small examples with repeated calls, refusals
  and wrong guesses. No new performance claim.
  Prefix `d28ut`, 2026-12-30 Pacific.

## Learning the requested functions helps search early

![Live searches with a common allowance for identification](../reports/learning-value-20261221/how-learning-functions-helps-search.png)

**The forecast helped, but the primary gain
fell short of one point.** At 100k, prioritizing
predicted use per estimated cost raised solves
from 70.29% by prior to 70.99%, up 0.70 points
[0.08, 1.33]. It gained 1.58 [0.48, 2.71] in
the first half of streams and lost 0.20 [−0.69,
+0.26] later. On long programs it gained 0.94
[−0.05, +1.99]. Search used 4.05% fewer
attempts and 5.49% fewer executions.

| Rule for deciding which test to run | 10k solved | 100k solved | 100k long | 100k wrong |
|---|---:|---:|---:|---:|
| Random name | 60.01% | 68.52% | 51.08% | 21.17% |
| Shortest test | 62.41% | 69.88% | 53.18% | 20.51% |
| Cheapest test | 61.73% | 69.61% | 51.69% | 20.54% |
| Prior | 62.74% | 70.29% | 53.75% | 20.39% |
| Prior per cost | 63.18% | 70.17% | 53.51% | 20.44% |
| Direct use | 63.73% | 70.74% | 54.54% | 20.59% |
| Direct use per cost | 63.70% | 70.40% | 53.75% | 20.56% |
| Predicted use | 64.21% | 70.86% | 54.35% | 20.54% |
| Predicted use per cost | 64.26% | 70.99% | 54.68% | 20.54% |
| Full identification up front | 69.05% | 74.78% | 60.07% | 18.05% |
| Fixed search | 60.20% | 69.80% | 51.83% | 18.36% |
| Named verified training | 70.87% | 75.74% | 61.52% | 17.29% |

* The short search gained 1.53 points
  [0.84, 2.24] over prior. At 100k with cost
  adjustment on both sides, predicted use
  gained 0.81 [0.28, 1.38] over prior and
  0.58 [0.19, 1.01] over counting only direct
  calls. The cost adjustment itself gave
  0.13 [−0.15, +0.42] vs predicted use alone.
* The main rule used 8.55% of the full
  learner's identification work per stream,
  but 17.14% more proposals and 22.92% more
  executions at 100k. Its wrong answers were
  also higher. **Use the full learner when
  possible.** No end-to-end timing claim.
  These are the training exclusions with
  anonymous operations. Keep the ordinary
  named solver for traced dev.
* Checked every assignment and budget,
  independently verified tests for the added
  controls, verified available templates and
  regraded all programs including the old
  references. Intervals resample streams
  after averaging draws. Registration
  `b54988a4`, 2026-12-30 Pacific.

In `checkpoints/learning-value-20261221/` see
`d28ur-extra.json`, `d28ur-answers.json`,
`d28ur-frozen.json` and `d28ur-results.json`.
Under `launch/` see `d28urmore.py`,
`d28urasks.py`, `d28urgrid.py` and
`d28urscore.py`.

## The public learner enforces the actual call budget

[DemandLearner](../docs/GUIDE.md#learn-the-functions-a-request-is-likely-to-use)
in [function_tests.py](../experiments/function_tests.py)
reproduced **100% of choices and charges**
on the Python streams. Replayed demand per
cost and prior per cost under both budgets
for the noisy and clean teachers. The code
stops before an application that would exceed
the remaining balance. Wrapped every operation
to check the counter and checked every
request's remaining balance.

Single implementations are assigned for
free. A test declares all names it could call.
A bad binding can persist, and the algorithm
cannot start if every test depends on several
unknown names. See [tests](../tests/test_function_tests.py)
for partial trials, ties, repeated calls,
refusals, blocked tests and incorrect choices.
Code `8d328287`, registration `e314ad04`,
2026-12-30 Pacific. Evidence in
`checkpoints/learning-value-20261221/` under
`d28ut-results.json` and `launch/d28utrun.py`.

## Before concentrating new tests on the leaders

A first unique match is unreliable. Only
64.78% of programs were identified even
though 81.30% had every name filled in
[on the stack](#demand-per-cost-learns-useful-names-early).
Try spending a little more effort confirming
a choice and much less effort retesting the
alternatives. This follows the broad idea of
[concentrating work on surviving competitors](https://papers.nips.cc/paper_files/paper/1993/file/02a32ad2669e6fe298e607fe7cc0e1a0-Paper.pdf).
These votes have no confidence guarantee.
Even a wrong leader can recover or propagate
to other programs.

* Use the same noisy stack lessons, streams,
  masking draws, tie order, 2k allowance and
  demand per cost. Test the implementations
  tied for the highest positive vote total.
  If none has any votes or none of the leaders
  pass, run the entire menu, reusing calls
  within this test. Give each passing candidate
  tested one vote. Pay actual applications
  even for a test that runs out of budget.
  Estimate the next cost using just the
  number of leaders when testing those first.
* Commit a unique leader once it has passed
  at least twice or there is no further ready
  test for this name. Keep committed choices.
  Compare testing all, focusing on leaders
  only, confirming only, doing both, requiring
  the extra vote even on the last test and
  doing both with the practice prior in place
  of demand. Freeze before scoring. Verify
  every distinct result against the full
  replacement engine and reproduce the old
  choices and charges.
* Expect both together to gain two points
  on identifying all calls in independently
  solved programs at time of use, with positive
  paired 95% lower bound over the original
  and the prior, and no loss at 4+. Pair by
  stream after averaging masks. Also compare
  coverage, the correctness of assigned names,
  and the early and late halves. Test transfer
  if a rule passes, separately credit each
  ingredient only against its removal. No
  timing, tune, dev or locked test.
  Prefix `d28uv`, 2026-12-30 Pacific.

## Concentrating tests on leaders improves identification

![Checking the leaders saves work and identifies more programs](../reports/learning-value-20261221/checking-the-leaders.png)

**Save work on the alternatives and spend it
on confirmation.** Testing the leaders first
and checking a unique match again when possible
raised identification from 64.78% to 75.85%,
a gain of 11.07 points [9.52, 12.69]. The
strongest variant, requiring a second vote
even if no further test was available,
reached 79.39% while cutting application
costs by 32.97% relative to the original rule.

| Demand per cost unless marked | Identified | Covered | 4+ | Correct assignments at end | Work vs full |
|---|---:|---:|---:|---:|---:|
| First unique leader | 64.78% | 81.30% | 54.38% | 93.98% | 8.55% |
| Test leaders first | 67.97% | 85.72% | 59.89% | 93.96% | 5.99% |
| Confirm when possible | 68.60% | 77.51% | 54.65% | 96.92% | 8.68% |
| Both, practice prior per cost | 70.85% | 82.34% | 63.23% | 97.17% | 6.17% |
| Both | 75.85% | 85.72% | 66.76% | 96.96% | 6.03% |
| Both, always require confirmation | 79.39% | 85.14% | 70.91% | 97.92% | 5.73% |
| Full iterative learning | 95.88% | 98.53% | 91.15% | 84.77% | 100.00% |

* Among independently solved practice programs
  from excluded sources, **covered** requires
  a guess for every operation, **identified**
  requires all the guesses to be correct.
  Assess both at time of use. Correctness at
  the end weights the names assigned by then,
  including names absent from the requests.
  Work counts actual function applications
  within tests. Each stream starts over.
* With both changes, removing the narrower
  test lost 7.26 points [6.12, 8.42], skipping
  confirmation lost 7.89 [6.43, 9.41] and
  ignoring the request lost 5.00 [3.58, 6.44].
  Always requiring confirmation gained another
  3.54 [2.43, 4.68] while reducing coverage
  by 0.58 points. It identified 75.47% in the
  first half and 83.48% in the second half.
  Intervals pair whole streams after averaging
  the observation draws.
* Reproduced the original trajectories and
  checked the votes against unrestricted
  replacements in every distinct test context.
  Calls in a clipped test were charged even
  though the test contributed no evidence.
  A leader can pass again just because its
  rivals were never tried on the new test.
  No new search or timing. Registration
  `2e58a40a`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28uv-frozen.json`, `d28uv-results.json`,
`d28uv-*-chosen.json`, `launch/d28uvgrid.py`,
`launch/d28uvone.cpp` and `launch/d28uvscore.py`.

## Before measuring the cost of a mistaken name in search

* Take all the frozen assignments from the
  [leader comparison](#concentrating-tests-on-leaders-improves-identification)
  into the [same synthesis test](#learning-the-requested-functions-helps-search-early).
  Use the public planner and unchanged 10k and
  100k limits on every excluded request. As
  before, all primitive functions remain
  available even if their names are unknown.
  Missing assignments can prevent a template
  from being available. Include the full
  learner, verified practice and fixed search.
  Reuse identical archived controls and check
  the programs with the independent grader.
* Primary is mandatory confirmation vs first
  unique leader at 100k. Expect a point with
  a positive paired 95% lower bound by stream,
  no loss at 4+, no more than 0.5 points more
  wrong and no growth in attempts or executions.
  Check both halves, 10k and comparison to the
  full learner. Credit an ingredient separately
  only if confirming when possible beats the
  corresponding ablation with positive lower
  bound. Check all frozen application bills.
  No clock claim. No tune, dev or locked test.
  Prefix `d28uw`, 2026-12-30 Pacific.

## Before trying confirmation with Python

* Repeat the same policies on the [typed Python
  streams](#learning-on-demand-transfers-to-python-functions)
  at both allowances. Include certainty from
  types for free. A known answer with no choice
  needs no confirmation. Check the unchanged
  baseline exactly and repeat with both clean
  and noisy lessons. Freeze before grading,
  compare tests to independent execution with
  the named Python functions, pair by stream
  and recheck work.
* Primary is always requiring confirmation on
  noisy lessons at 64 applications per request.
  Expect at least two points more programs fully
  identified with a positive lower bound over
  the original rule, positive gain on execution
  and no loss on clean problems. Check whether
  relaxing the rule on the last test beats
  requiring confirmation and compare to testing
  only the leaders with no confirmation. Include
  the prior in place of demand. Separate timing
  and synthesis from this test. No dev or
  locked test. Prefix `d28ux`, 2026-12-30 Pacific.

## Confirmation costs too much coverage in Python

![Coverage and identification for the Python tests](../reports/learning-value-20261221/confirmation-in-python.png)

**Keep the first unique match on these short
Python streams.** Mandatory confirmation lost
5.67 points [4.47, 6.92] on both identification
and execution for noisy lessons at 64 applications.
It also lost 7.80 [6.03, 9.65] on clean lessons.
Testing the leaders first without requiring
confirmation stayed within a point of the
original procedure throughout.

| Programs identified | Noisy 64 | Noisy 128 | Clean 64 | Clean 128 |
|---|---:|---:|---:|---:|
| First unique leader | 24.45% | 33.74% | 66.39% | 82.87% |
| Test leaders first | 24.37% | 33.66% | 66.91% | 83.72% |
| Confirm if possible | 15.52% | 23.24% | 35.22% | 62.65% |
| Both, using the prior | 13.15% | 20.91% | 37.35% | 65.42% |
| Both | 19.26% | 27.46% | 59.79% | 80.50% |
| Both, always require confirmation | 18.78% | 26.82% | 58.58% | 78.73% |

* On noisy lessons at 64, requiring confirmation
  reduced coverage of whole programs from 30.24%
  to 22.84%. Allowing an unconfirmed lead
  on the last test got back 0.48 points of
  identification [0.20, 0.84]. Both rules
  used 1.38% of full learning calls. With a
  clean teacher every covered program was
  correct, so confirmation could only help
  by changing which names become available.
* At 128 on clean lessons, testing leaders
  first alone gained 0.84 points [0.12, 1.64]
  and used 2.96% vs 3.44% of full learning
  work. With noise the corresponding change
  in identification was −0.08 [−0.88, 0.72].
  Intervals pair streams, averaging draws.
* Exact reproduction of the original test
  sequences, charges and choices. Independent
  execution confirmed the votes, clipped costs
  and final outcomes. No timing or new search.
  Registered in `c3473a20`, 2026-12-30 Pacific.
  See `checkpoints/learning-value-20261221/`
  for `d28ux-frozen.json`, `d28ux-results.json`,
  `launch/d28uxactive.py`, `launch/d28uxlearn.py`
  and `launch/d28uxscore.py`.

## Before separating a useful guess from a trusted lesson

A learner can use its best guess in a new
program and still require more evidence
before using the guess as a premise in the
next test. A candidate with one vote can
fail a follow-up and make the test expensive.
Can we learn how much to spend on checking
these guesses from earlier tests?

* Repeat the [stack streams](#concentrating-tests-on-leaders-improves-identification)
  and the [Python comparison](#confirmation-costs-too-much-coverage-in-python).
  Keep testing leaders first, opening the
  whole menu on failure. Use unique guesses
  as soon as available. Only a unique leader
  with at least two votes can unlock another
  test. Compare to withholding guesses
  entirely until confirmed and to the
  original immediate commitment.
* A single leader can be challenged by the
  next test. Use the observed rate p at
  which these challenges fail, adding one
  pass and one failure at the start of each
  stream. Estimate its gain by p times
  demand and its cost by length times
  (one plus p times the number of remaining
  alternatives). Keep the same priority
  as before for new names and ties. This
  estimates the chance the current guess
  fails a test, which can differ from its
  chance of being wrong.
* Compare the new readout alone, estimating
  cost alone with that readout, both
  adjustments with p fixed at 50%, and
  both with the observed p. Freeze before
  looking up answers. Check all votes and
  charges and the previous mandatory rule.
  Pair by stream. Use the mandatory and
  immediate rules as the strong controls
  on stack and Python respectively. Expect
  a point over mandatory on stack and a
  recovery to within one point of immediate
  for both teachers at 64 on Python. Check
  128 on Python and 4+ on stack separately. Require a positive lower
  bound against fixed p to favor adaptation.
  Prefer the simpler readout if it passes
  without the adjustment. Measure the work
  on each stream and do not claim a search
  or timing benefit. Training only.
  Prefixes `d28uy` on stack and `d28uz` on
  Python, 2026-12-30 Pacific.

## Confirming guessed functions improves search on the stack

![The effect of retesting on program synthesis](../reports/learning-value-20261221/solving-with-confirmed-names.png)

**For noisy stack tests, check the leaders
first and always require confirmation.** At
100k on excluded training sources, this gained
1.83 points [1.22, 2.48] over committing the
first unique lead. Attempts fell 5.96%, VM
executions fell 7.74% and identification
work fell 32.97%. Full identification in
advance was still better by 1.96 points
[1.32, 2.64]. These are separate budgets for
learning and search. The public solver with
ordinary verified practice remains preferable
where available.

| Rule | 10k | 100k | 100k at 4+ | Wrong at 100k |
|---|---:|---:|---:|---:|
| Fixed | 60.20% | 69.80% | 51.83% | 18.36% |
| First unique leader | 64.26% | 70.99% | 54.68% | 20.54% |
| Test leaders first | 64.43% | 71.25% | 55.48% | 20.38% |
| Confirm if possible | 64.93% | 71.57% | 54.96% | 19.56% |
| Both with the practice prior | 64.05% | 70.95% | 55.06% | 20.15% |
| Both | 65.51% | 72.17% | 56.51% | 19.61% |
| Both, always require confirmation | 66.24% | 72.82% | 57.40% | 19.13% |
| Full identification in advance | 69.05% | 74.78% | 60.07% | 18.05% |
| Verified, named practice | 70.87% | 75.74% | 61.52% | 17.29% |

* At 100k the mandatory rule gained 2.72
  points [1.61, 3.93] at 4+, 2.03 [1.13, 3.00]
  in the first half and 1.63 [0.88, 2.45]
  in the second over the first lead. At
  10k the gain was 1.98 [1.29, 2.72].
* At 100k with confirmation when possible,
  removing the focus on leaders lost 0.60
  [0.16, 1.05], removing confirmation lost
  0.93 [0.49, 1.39] and ignoring the request
  lost 1.22 [0.65, 1.85]. Requiring a second
  vote even when no other test was available
  gained 0.65 [0.29, 1.05]. It used 5.73% of
  full identification work per stream, with
  10.15% more attempts and 13.41% more VM
  executions than the full learner.
* Checked the eligibility, test bills,
  template availability and independent
  grades. Reproduced the previous controls.
  Paired by whole stream after averaging
  masking draws. No timing, dev or locked
  test. Registration `c3473a20`, 2026-12-30
  Pacific. See `checkpoints/learning-value-20261221/`
  for `d28uw-answers.json`, `d28uw-frozen.json`,
  `d28uw-merged-frozen.json`, `d28uw-results.json`,
  `launch/d28uwasks.py`, `launch/d28uwgrid.py`
  and `launch/d28uwscore.py`.

## Before measuring search and learning in the same units on Python

It can be better to run the search a little
longer than to learn the real names of the
functions. Here both learning and search can
pay for applications of ordinary Python calls.

* Take **all** questions of the second typed
  discovery workload, including those where
  the old search had no solution. Keep the
  earlier exclusions by input root. Shuffle
  within folds with seed 4526 and use consecutive
  streams of capacity eight. As in the
  [identification comparison](#learning-on-demand-transfers-to-python-functions),
  use anonymous programs obtained by
  first-workload searches on the other roots.
  Use noisy tests primarily. Repeat with clean
  demonstrations. Retain the frozen anonymous
  logistic policy, type hints, known operations
  and the original first-lead learner.
* Bind each named price to its implementation.
  Sum probabilities of aliases. Spread the
  mass of each unassigned name uniformly over
  unused implementations with its signature,
  falling back to all compatible implementations
  if those are exhausted. Distribute mass without
  a hint among unused operations or all if
  necessary. Round twice the negative log to
  [3, 24]. Use the public forward search with
  the type bound and conflict pruning in every
  arm. Count every attempted function on a
  typed list including errors as one application,
  even for a single coordinate. Independently
  execute submissions.
* At 256 applications per request, compare
  64 reserved for learning and 192 for search
  to all 256 spent on search with no paid
  identification. Carry unused learning
  allowance between requests, never borrowing
  ahead. Try demand per cost, type demand
  per cost, practice prior per cost and testing
  leaders first. Compare at both search limits
  to free singleton assignments only, the
  fixed equal price search and the full
  iterative learner as an expensive reference.
  Report actual application use as well as caps.
  No time claim. The common archive, policy fit
  and independent evaluation are outside this
  budget.
* Pair by stream over averaged observation
  draws. Expect at least a point more solves
  from demand per cost over the prior per
  cost and a positive paired lower bound
  over the best free assignment control
  at the larger limit. Check 4+ and both
  halves. Report any gain on clean problems
  separately. Keep the named recommendation
  unchanged. No dev or locked test.
  Prefix `d28va`, 2026-12-30 Pacific.

## Using tentative guesses helps a little on both machines

![How serving a guess differs from trusting it as a premise](../reports/learning-value-20261221/a-guess-and-a-lesson.png)

**A useful guess can make a bad lesson.**
On the stack, using tentative guesses for
the answer while requiring confirmation
before teaching another name improved
identification by 0.79 points [0.42, 1.22]
to 80.18%. On noisy Python tests at 64 it
improved by 0.97 [0.60, 1.37] to 19.74%.
This falls short of a point on stack and
still loses 4.70 points [3.65, 5.79] to
immediate commitment in Python.

| All calls correct | Stack 2k | Stack 4+ | Noisy 64 | Noisy 128 | Clean 64 | Clean 128 |
|---|---:|---:|---:|---:|---:|---:|
| First unique lead | 64.78% | 54.38% | 24.45% | 33.74% | 66.39% | 82.87% |
| Mandatory confirmation | 79.39% | 70.91% | 18.78% | 26.82% | 58.58% | 78.73% |
| Allow tentative answers | 80.18% | 71.91% | 19.74% | 27.78% | 60.07% | 80.58% |
| Also learn checking cost | 80.18% | 71.91% | 19.86% | 28.07% | 59.95% | 80.62% |
| Adjust cost and value at 50% | 79.88% | 71.45% | 21.15% | 28.83% | 62.69% | 81.22% |
| Fit both using observed failures | 79.76% | 71.36% | 21.23% | 28.91% | 63.73% | 81.83% |

* Learning a failure rate instead of using
  50% lost 0.12 points [0.02, 0.23] on stack
  and gained 0.08 [−0.24, 0.44] and 1.05
  [−0.12, 2.19] at 64 on noisy and clean
  Python respectively. Skip the estimator.
  The simple readout used 5.73% of full
  learning work on stack, 1.38% and 1.72%
  respectively on Python at 64.
* Checked test results, budgets, provisional
  choices and time of use. Reproduced the
  earlier first and mandatory rules. Same
  excluded streams and paired intervals. No
  new search. Registration `454c69c3`,
  2026-12-30 Pacific. Evidence under
  `checkpoints/learning-value-20261221/`
  in `d28uy-frozen.json`, `d28uy-results.json`,
  `d28uz-frozen.json` and `d28uz-results.json`.
  Under `launch/` see `d28uygrid.py`,
  `d28uyscore.py`, `d28uzactive.py`,
  `d28uzlearn.py` and `d28uzscore.py`.

## Spending the calls on Python search beats learning names

![When learning and search both cost applications](../reports/learning-value-20261221/spend-the-calls-on-search.png)

**Keep the anonymous policy and the types.**
On the whole second workload, using these
with all 256 applications for search beat
reserving 64 for identification by 1.56 points
[0.89, 2.26] with noisy teaching and by 0.99
[0.09, 1.92] with clean teaching. The
[identification advantage](#learning-on-demand-transfers-to-python-functions)
over the prior did not transfer to search.

| Policy and search allowance | Noisy | Noisy 4+ | Clean | Clean 4+ |
|---|---:|---:|---:|---:|
| Equal prices, 192 | 32.23% | 0.91% | 32.23% | 0.91% |
| Equal prices, 256 | 33.56% | 1.58% | 33.56% | 1.58% |
| Types, 192 | 35.11% | 3.96% | 35.74% | 4.98% |
| Types, 256 | 36.70% | 5.70% | 37.71% | 6.89% |
| Learn by prior, 192 | 35.39% | 4.84% | 36.81% | 6.78% |
| Learn by type demand, 192 | 34.86% | 4.73% | 37.02% | 7.34% |
| Learn by demand, 192 | 35.14% | 5.18% | 36.72% | 6.89% |
| Test leaders first, 192 | 35.14% | 5.15% | 36.84% | 6.92% |
| Full learning, 192 | 34.65% | 6.78% | 37.61% | 7.89% |
| Full learning, 256 | 37.02% | 8.55% | 39.73% | 9.80% |

* With 192 for search, demand per cost vs
  prior per cost changed noisy solves by
  −0.25 points [−0.80, 0.29]. Against types
  alone, paid identification added 0.04
  [−0.62, 0.69] on noisy data and 0.98
  [0.02, 1.94] on clean data. Types alone
  distribute the probability of an unknown
  name among compatible implementations. The
  predictor still learned from anonymous
  solutions and request features.
* Demand with search used 79.21% of the total
  allowance with noisy lessons and 77.76%
  with clean ones. With types at 256 this
  fell to 70.09% and 69.54%. Full learning
  at 256 used 1874.89% and 1514.57% when
  repeated for each short stream. Applications
  are counted once per typed list even when
  the lengths differ. The archived lessons,
  policy fit and external checks are excluded.
  These percentages are not measures of time.
* Rebuilt all exclusions and checked the
  partial assignments, prices and actual
  charges. A live test stops at the cap.
  Every answer passed independent execution.
  We shared identical searches between
  simulations and charged each in full.
  Checked shorter prefixes on a deterministic
  subset. Paired by stream after averaging
  draws. No dev or locked test. Registration
  `a45049eb`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28va-shown.json`, `d28va-prepared.json`,
`d28va-frozen.json`, `d28va-results.json` and
under `launch/`, `d28vashow.py`, `d28vaactive.py`,
`d28valearn.py`, `d28vagrid.py` and `d28vascore.py`.

## Before exposing confirmation in the public learner

Keep the first unique lead as the default.
Add an option to try only current leaders,
reopen the remaining menu when they all fail,
and require a unique winner to have passed
two tests. Count each test once. A choice
without enough tests can remain open.
This is the rule called strict above.

* Verify both modes using the public
  `DemandLearner` and a wrapper that counts
  every application. Compare names, work,
  balances and interrupted tests after every
  request to the earlier frozen records.
  Use all stack streams with the public
  planner and VM, and both Python teachers
  at both budgets. May cache pure evaluations
  underneath the counter across streams.
  Require exact agreement. Keep the rules
  and task splits fixed. No new grading,
  timing, dev or locked test.
  Prefix `d28ve`, 2026-12-30 Pacific.

## Public confirmation matches both languages

**Use [`DemandLearner`](../docs/GUIDE.md#learn-the-functions-a-request-is-likely-to-use)
with `confirm=True` for the masked stack
study.** Keep the default for the Python
study. The public implementations matched
100% of the recorded decisions for each
language. This reproduces both rules,
including the one that performed worse in
each setting.

* Repeated every request in order. Compared
  each test, target, interruption, assigned
  implementation and charge. Counted actual
  calls above the VM cache, checked balances
  and matched the public planner's priorities
  to the original stack forecasts. On Python
  repeated both budgets and both teachers.
* This verifies the learner apart from
  search. A test can still be misleading
  and a commitment is permanent. The option
  has no effect on ordinary named search.

Code, examples and registration in `c1b95ea8`,
2026-12-30 Pacific. See
`checkpoints/learning-value-20261221/`,
`d28ve-results.json`, `d28ve-python.json`,
`launch/d28vegrid.py`, `launch/d28vepy.py`
and `launch/d28vetrace.py`.

## Before asking for joint evidence

The strict rule spent 66.05% of its
allowance. It used everything for the
first half of each full stream. By the
end it had no eligible test on any full
stream. A caller with several uncertain
names can still disambiguate them. For
example, each of two tests could leave a
tie between two functions. Running their
composition in a third test costs at most
four combinations. One passing combination
could settle both ties.

* Use the same stack streams, 2k allowance
  per request, frozen policy, single-name
  checks and voting as the
  [tentative answer study](#using-tentative-guesses-helps-a-little-on-both-machines).
  Expose every unique leading guess at
  answer time. A name becomes permanent when
  it is the unique leader with two or more
  votes. Keep the solo rule of reopening
  the menu if the leaders fail.
* For a test with multiple open names,
  try combinations of current leaders.
  A name without votes uses its full menu.
  Skip products larger than 1,024 until
  options narrow. Count every distinct call
  inside the test once, including work on
  an interrupted test. For each open name
  give one vote per candidate supported by
  any passing combination. Each test can
  contribute only once and only if complete.
  No reopening on a failed joint test.
* Add tests in descending order of summed
  demand on open names divided by test
  length times product size. Break ties as
  before. Compare to waiting until the solo
  tests have run out, to requiring all but
  one open name in a joint test to have a
  unique lead, and to the old readout.
  Compare to permanent assignments alone.
  Check the votes and costs independently
  and reproduce the earlier streams.
* Expect early joint tests to improve
  identification by one point over the
  tentative readout with a positive
  stream-paired 95% lower bound and no
  loss on 4+. Require the same for the
  late rule to favor using only the idle
  budget. Look at both halves separately.
  To continue to synthesis require at most
  10% of full learning calls and a passing
  rule. Charge application counts only.
  No timing, dev or test. Prefix `d28vf`,
  2026-12-30 Pacific.

## Joint tests help little even with the unused calls

![Testing combinations now or later](../reports/learning-value-20261221/when-to-test-in-combination.png)

**Keep testing one unknown at a time.**
Adding joint tests as soon as the estimated
cost looked attractive lost 2.88 points
[−3.86, −1.97] compared with using tentative
guesses in answers. Waiting for the solo
tests to run out gained 0.12 points
[0.00, 0.30]. Neither qualified for
synthesis.

| Evidence | Identified | 4+ | First half | Second half | Calls vs full |
|---|---:|---:|---:|---:|---:|
| Confirmed only | 79.39% | 70.91% | 75.47% | 83.48% | 5.73% |
| Allow tentative answers | 80.18% | 71.91% | 76.06% | 84.47% | 5.73% |
| Early joint tests | 77.30% | 68.29% | 73.37% | 81.39% | 6.31% |
| Early with at most one free choice | 77.04% | 67.57% | 73.28% | 80.96% | 5.89% |
| Late joint tests | 80.30% | 72.36% | 76.06% | 84.71% | 6.12% |

* With early tests the share of independent
  solutions with every call assigned moved
  from 86.02% to 85.74%. Most of the loss
  came from wrong assignments in covered
  programs. Later tests increased the share
  of names assigned at the end from 75.55%
  to 78.28%. The extra names rarely helped
  with these requests.
* Recomputed joint votes and application
  counts by enumerating settings in Python
  with the public VM. Matched solo tests
  and earlier trajectories. Estimates pair
  streams after averaging masking draws.
  Registration `80690a65`, 2026-12-30 Pacific.
  No timing, dev or locked test.

Under `checkpoints/learning-value-20261221/`
see `d28vf-frozen.json`, `d28vf-results.json`,
`launch/d28vfgrid.py`, `launch/d28vfcombo.cpp`
and `launch/d28vfscore.py`.
