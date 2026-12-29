# When has a search taught enough to stop practising?

## Before measuring what late discoveries teach

**The useful event in practice might be learning an operation
that shortens other solutions.** Counting new answers treats
all of them alike. Expensive tasks may supply the only evidence
for a new procedure. Or the learner may already know how to
express most of what future practice will find.

[Library learning](https://arxiv.org/abs/2006.08381) and
[compressing program collections](https://arxiv.org/abs/2211.16605)
suggest a simple transfer test. Measure how cheaply we can
describe programs discovered **elsewhere**, using the new
procedures and the frequencies learned with them.
[Optimizing compression on the training solutions](traced-choosing-reusable-functions.md)
and [trying to keep the submission rate in a target range](traced-practice-horizon.md#the-savings-were-real-but-the-shorter-practice-lost)
have not sufficed to improve search. The question here is how
much expensive practice a learner can do without.

* Use the [same 100k practice trajectories](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  and source folds. Take a snapshot of verified solutions
  whose recorded search work is at most 1k, 5k, 10k, 25k, 50k
  or 100k attempts. Per request clip the recorded work at that
  threshold to estimate a work fraction. This is a proxy.
  A shorter actual attempt cap also moves the switch to backward
  search, so it can yield different programs.
* From each snapshot induce the standard library with up
  to 96 definitions. Apply the same shortest-token rewrite to
  the held-out sources' verified **practice** programs written
  in the base language. Check parity for training rewrites
  and invert every held-out rewrite before counting it. Measure
  fractional savings in actions including reads, relative to
  the raw programs. Independently estimate a code length from
  unigram frequencies with add-one smoothing. Include end and
  copy symbols, with a uniform index for each copy. Report
  savings relative to a uniform distribution over the original
  alphabet. Show frequency learning alone without rewriting.
  Condition on the learned library being available to both
  sides. These measures test generalization of the code. They
  omit learning cost and are proxies for search utility.
* Compare to the same volume of verified programs sampled
  uniformly in each training complement, keeping file order.
  Average over seeds 0 through 4. Also measure the share of
  function calls in correct [150k deployments](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  whose definitions remain available. Count occurrences, verify
  the full library against the archived fits and keep folds
  separate until aggregating. Deployment is used only for this
  retrospective check on excluded training sources.
* Expect the first 25k to retain over 90% of the full coding
  benefit while using at most 60% of the attempts. I expect
  **more** of the savings from frequency learning to survive
  than of the savings in action count. Test the 25k cap live
  if it meets those work and coding thresholds and retains at
  least 80% of the full reduction in actions and 85% of calls.
  Otherwise test 50k if it meets the same retention criteria
  with at most 80% work. No solve claim until then. If neither
  qualifies, examine the source of irrecoverable losses before
  changing practice. No tune, dev or test. Prefix `d28q` under
  `checkpoints/learning-value-20261221/`. 2026-12-28 Pacific.

## Early programs predict frequencies and miss useful procedures

![Fractions of coding gains and useful calls retained against search attempts](../reports/learning-value-20261221/practice-compression.png)

**Neither snapshot qualifies for the live test.** At 25k the
early solutions retain 99.26% of the reduction in code length
from learning base operation frequencies, but just 74.19% of
the reduction in action count from rewriting programs. They
also miss definitions behind 28.84% of the calls in correct
deployments. At 50k the retained share of calls is still
below the 85% target.

| Keep through | Work | Verified paths kept | Frequency benefit | With library | Actions saved | Calls retained |
|---|---:|---:|---:|---:|---:|---:|
| 1k | 2.49% | 40.47% | 96.45% | 91.95% | 27.86% | 27.83% |
| 5k | 9.82% | 61.20% | 98.50% | 95.29% | 45.89% | 44.96% |
| 10k | 17.13% | 71.18% | 98.89% | 96.15% | 58.21% | 56.42% |
| 25k | 35.03% | 80.46% | 99.26% | 97.57% | 74.19% | 71.16% |
| 50k | 59.51% | 85.42% | 99.36% | 98.21% | 83.14% | 79.97% |

The last four columns are percentages **of the full benefit**.
With all practice, learned frequencies alone reduce the uniform
code length by 42.30%. With the library that becomes 44.59%.
The library shortens the held-out action sequences by 11.75%.
Input references pay for their positions. Every rewrite expands
back to the original expression after the solver's normal
ordering of commutative children. All full libraries matched.

**The choice of programs matters.** At the same volume of
training solutions as the 25k snapshot, random subsets retain
97.04% of the action reduction and 88.14% of calls. Across
folds the 25k snapshot retains 69.75% to 79.07% of the action
reduction. This is conditional on having done the longer
search. Random selection from the answers gives no free way
of avoiding the work to find them.

The initial diagnostic stopped on a missing symbol in the
zero-data frequency map. Made unseen counts zero as intended
and reran. See `d28q-results.json`, `d28q.log`, `d28qfix.log`,
`launch/d28q.py`, `launch/d28qfix.py` and
`launch/plot-practice-compression.py`. No solver change.

## Before locating the missing procedures

A search that tries a second method late may look much more
expensive to learn from than it is. Our teacher reserves a
tenth of its attempts to work backwards. A snapshot through
25k of a 100k search can therefore drop an entire class of
programs that the shorter search could have discovered.

* Split late verified solutions into answers found by a
  backward join and other answers. At 25k and 50k add back
  either group separately. Attribute the change in the
  earlier action and call measures by averaging both
  orders of addition. Count missing call weight by whether
  the definition had no earlier support, insufficient support
  for positive savings, or was outcompeted for a slot.
  A restoration is diagnostic, never free supervision.
* For the same training complements, run 25k and 50k practice
  **only**, with the real forward and backward budgets,
  both scheduler options and selective verification. Require
  independent grading of complete attempts. No deployment yet.
  Report what share of late join solutions are rediscovered,
  how many solved requests earlier snapshots missed, the two
  measures of code length, action compression and retention of
  useful definitions against the same other sources as above.
  Include a single measurement of practice and fitting time
  for orientation. No timing claim.
* Predict the backward group explains at least half the
  missing call weight and that an actual shorter search
  beats the snapshot. If the actual 25k or 50k practice
  passes the original criteria for retained coding benefit,
  compression, calls and work, take the shorter qualifying
  limit to a live cost comparison. Otherwise investigate
  where late ideas first appeared. No tune, dev or test.
  Prefix `d28r`. 2026-12-28 Pacific.

## A short search can teach more than the start of a long one

**Use the real 25k practice for the next comparison.** It
passed the earlier screen on 34.80% of recorded attempts.
In a long search, the backwards phase starts after most of
the budget has been spent on forward work. A short search
still gets that alternative route.

| Practice | Attempts | Solved in practice | Frequency benefit | With library | Actions saved | Calls retained |
|---|---:|---:|---:|---:|---:|---:|
| Stop observing at 25k | 35.03% | 56.16% | 99.26% | 97.57% | 74.19% | 71.16% |
| Run at 25k | 34.80% | 64.98% | 99.81% | 99.31% | **98.09%** | **87.78%** |
| Stop observing at 50k | 59.51% | 59.62% | 99.36% | 98.21% | 83.14% | 79.97% |
| Run at 50k | 59.12% | 67.17% | 99.98% | 100.07% | 100.88% | 96.85% |
| Full 100k | 100.00% | 69.80% | 100.00% | 100.00% | 100.00% | 100.00% |

The final four columns use the full run's benefit as above.
The actual 25k run spent 60.96 CPU s and 18.86 elapsed s
on practice and fitting summed over folds. At 50k this was
87.16 and 22.52. Single measurements. The public training
command used selective verification. Every practice grade
checked independently.

* Of the solutions found after 25k, 52.50% came from
  backward joins. The shorter search solved 80.95% of
  those requests, with the identical program on 72.11%
  of them. It also solved 45.11% of the late forward
  group. At 50k, the corresponding recovery rates were
  93.20% and 37.10%.
* Restoring each kind of late solution in both possible
  orders attributes 61.14% of the lost calls and 73.01%
  of the lost compression at 25k to joined solutions.
  At 50k the shares rise to 77.67% and 93.04%.
  These are contributions to rediscovering a definition.
  Alternative ways to solve the same task can still exist.
* Of the calls missing in the 25k snapshot, 19.65% had no
  earlier support. For the other 80.35% the definition had
  already appeared but had not yet saved enough to justify
  its length. In the actual 25k run, 22.68% were absent,
  72.16% weakly supported and 5.15% displaced by other
  definitions.

See `d28r-results.json`, `launch/d28rgrid.py` and
`launch/d28qfix.py`. No fresh deployment here.

## Before testing shorter practice at a fixed job cost

* Train the same verified learner at 25k on each complement.
  Use all the scheduling options from [the recent comparison](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources),
  the same backward fraction, no correction, selective
  verification, 96 invented functions, one batch fit and
  ordinary grading on deployment. Verify the full practice
  and fit against the screening run. Time in fresh processes
  and use the established repeated 100k practice plus
  **150k deployment** on excluded sources as reference.
  Also remeasure its deployment to check cost drift.
* At equal 150k search, measure the cost and accuracy loss
  of shorter practice. Try 200k, 250k, 300k, 350k, 400k,
  500k, 600k and double further to exceed both costs.
  Use medians of full bills over orders. Require every
  repeat also to fit on both clocks for the primary cap.
  Check that it fits against both the earlier jobs and
  the refreshed deployment bills. Report the median choice,
  error rates, 4+ and source-paired 95% intervals. Freeze
  choices on costs alone. Regrade all submissions.
* Predict trimming practice hurts at equal attempts but
  the last strictly affordable deployment beats the
  reference. Proceed to the smaller dev job for at least
  +0.20 points with positive lower bound, nonnegative 4+
  change and at most 1.50 points extra wrong. Also consider
  a pure savings result if a predeclared **200k** limit
  saves at least 10% on both clocks, stays above −0.50
  points at the paired lower bound and loses at most 0.5
  points at 4+. Distinguish the two criteria. This is a
  test of the accuracy of the existing learner with less
  practice. A matched forward-only practice control would
  be needed to claim a specific benefit from keeping the
  second search method. Prefix `d28t`. No tune, dev or test.
  2026-12-28 Pacific.

## More search did not restore the value of longer practice

**Keep 100k practice.** The earlier screen missed a real
loss at the same search limit. The cheaper learner could
spend 400k on deployment, but the gain over the reference
was still uncertain and errors rose. Neither criterion
passed. No dev run.

![Compression and full job cost on excluded training sources](../reports/learning-value-20261221/short-practice.png)

| Practice | Deploy | Solved | 4+ steps | Wrong | CPU change | Elapsed change |
|---:|---:|---:|---:|---:|---:|---:|
| 100k | 150k | 76.04% | 62.22% | 17.73% | Reference | Reference |
| 25k | 150k | 74.87% | 59.69% | 18.61% | −33.17% | −25.91% |
| 25k | 200k | 75.11% | 59.97% | 18.80% | −26.47% | −21.13% |
| 25k | 400k | 75.69% | 60.81% | 19.14% | −1.79% | −2.83% |
| 25k | 500k | 76.04% | 60.96% | 19.19% | +9.42% | +5.27% |

At 150k, the change on excluded sources was −1.17 points
[−2.01, −0.34] and −2.53 [−4.10, −1.02] at 4+.
At 200k it was −0.93 [−1.73, −0.10], also missing the
4+ requirement by a wide margin. At 400k the change was
−0.34 [−1.18, +0.50] overall and −1.40 [−2.90, 0.00]
at 4+. Wrong answers rose +1.41 [0.54, 2.27]. Intervals
are 95% paired by program source. Deltas use unrounded rates.

Practice and fitting alone saved 55.01% CPU and 36.68%
elapsed. The median and every repeat allowed 400k against
both billings. Using the refreshed 150k reference saved
1.81% CPU and 2.67% elapsed at 400k. All short fits matched
the screen, the new reference reproduced the original
answers, and the regrades agreed. See `d28t-frozen.json`,
`d28t-results.json`, `d28t.log`, `launch/d28tgrid.py`
and `launch/d28ngrid.py`. 2026-12-28 Pacific.

## Before separating missing skills from missing supervision

The 25k practice kept most measured compression and still
lost solves at 4+ steps. Which part of the learned system
needed deeper search? A definition can help only when the
learner also knows when to use it.

* Cross the **library** learned from 25k or 100k practice
  with the **examples** used for fitting the action prices.
  Learn each dictionary once on its own complement. Recode
  the practice solutions with the indicated dictionary and
  fit the same conditional model. Check the diagonal against
  both public fits including array values. Keep typed calls,
  strengths and all search options identical. No weight on
  failure odds.
* Separately ask which change to the **training set** mattered
  for a learner with the 25k library fixed. Partition the
  transition to 100k examples into (a) adding all verified
  answers unique to 100k and (b) changing answers to the
  100k method on requests solved at 25k, including dropping
  answers lost at 100k. Evaluate the intermediate sets in
  both orders, preserving input order. Compare to the actual
  learner on the short trajectories alone. Report how many
  submissions change by percentage, with the share from
  earlier guesses refuted or missing.
* Use 150k equal deployment search on the excluded sources
  and regrade independently. Reuse the checked deterministic
  diagonal deployments. Give each factor the mean of its
  gains when changed first and last. Report the interaction
  and paired 95% intervals by program source for overall and
  4+ solves. Do not count duplicate deployments as new data.
  This is a diagnostic. The mixed models use information
  from both budgets and get no efficiency claim.
* Predict at least half of the 4+ loss comes from the fit
  examples. If their contribution is positive in both orders
  and the paired lower bound is positive, study how to get
  informative examples cheaply. If the definitions dominate,
  study what the compression measure missed. Require the
  same sign and interval check on the contribution from
  missing examples before targeting unanswered requests.
  No tune, dev or test. Prefix `d28v`. 2026-12-28 Pacific.

## Deeper practice also teaches when to use a function

![Cross the dictionary and the price lessons](../reports/learning-value-20261221/what-deep-practice-teaches.png)

**The examples were useful even with the old functions.**
With the 25k library fixed, using examples verified
during 100k practice raised 4+ solves from 59.69% to
61.66% on excluded sources. Simply adding the examples
unique to 100k also reached 61.66%.

| Functions learned at | Examples for prices | Solved | 4+ steps | Wrong |
|---:|---|---:|---:|---:|
| 25k | 25k | 74.87% | 59.69% | 18.61% |
| 100k | 25k | 75.69% | 60.67% | 17.73% |
| 25k | 100k | 75.65% | 61.66% | 18.36% |
| 100k | 100k | 76.04% | 62.22% | 17.73% |
| 25k | Add examples unique to 100k | 75.74% | 61.66% | 18.12% |
| 25k | Use 100k answers on requests solved by both | 75.26% | 60.39% | 18.46% |

Change one component, then the other. Average each gain
over the two orders. The 95% intervals resample sources.

* At 4+ the 2.53-point total splits into **+1.76 [0.41,
  3.18] from the examples** and +0.77 [0.00, 1.56] from
  the definitions. The examples improved both orders
  (+1.97, +1.54) and met the screen. The difference between
  contributions was uncertain. Interaction was −0.42
  [−1.69, 0.84].
* Overall the split was +0.56 [−0.10, 1.21] from examples
  and +0.61 [0.15, 1.08] from definitions. Interaction
  was −0.44 [−1.12, 0.24]. Keeping compression alone
  misses both which definitions matter and how the price
  model learns to invoke them.
* Within the 25k library, training examples **unique
  to deep practice** contributed +1.62 [0.29, 2.94]
  at 4+, positive in each order. Changing the answers
  on earlier successes contributed +0.35 [−0.28, 1.00].
  Together they added 1.97 points. Their interaction
  was −0.70 [−1.91, 0.41]. Overall the same split gave
  +0.63 [0.00, 1.25] and +0.15 [−0.17, 0.46] with
  interaction −0.49 [−1.03, 0.00].

Of all verified answers at 100k, 7.26% were on requests
the 25k solver missed. Of those additions, 77.88%
replaced silence and 22.12% replaced an error. Of the
requests solved by both, 3.24% changed programs. Deeper
search also lost correct answers on 0.24% of all requests.

Both reference models reproduced the original arrays.
All 150k deployments were regraded including the original
ones. The mixed models use additional information from
training and are diagnostics. See `d28v-fits.json`,
`d28v-results.json`, `launch/d28vfit.py` and
`launch/d28vgrid.py`. 2026-12-28 Pacific.

## Before checking early during practice

Try to keep almost all the useful late examples **without
waiting for a full search** on requests a second strategy
can answer early. The [public early check](traced-synthesizing-inverses.md#the-cost-and-accuracy-of-checking-before-the-end)
can lose solves when used at deployment. Practice has
an independent check on answers and can discard mistakes.
Here change only how solutions are collected for learning.

* Give verified practice 100k again. Move 20% of the
  backward search allowance to an early check, preserving
  the ordinary forward search on a miss. Use the existing
  `--early-joins` option only during practice and keep
  selective verification, both scheduling options and
  the same one-pass student. Recheck the training grades,
  paths, early stops and retention of answers unique to
  100k over 25k. For new successes and losses compare to
  both shorter practice and the end-only check.
* On excluded sources compare to the same 100k plus 150k
  reference and refreshed bills as above. Hold deployment
  search unchanged. Start at 150k and add 175k, 200k,
  225k, 250k, 300k, 400k, then double to cover both
  median costs. If the first limit fails, include 125k
  then 100k for context. Report paired changes at 150k,
  at the median choice and at the last limit fitting
  every order against both reference bills. Regrade
  independently and choose on times only.
* Predict at least 90% of the new successes retained and
  enough savings to pay for 175k. Require at least +0.20
  points with positive paired lower 95% bound, nonnegative
  4+ and at most 1.50 points extra wrong at the strict
  limit for a dev solve comparison. Consider a savings
  comparison if 150k saves at least 5% on both clocks
  and both overall and 4+ have lower bounds at least
  −0.50 points. No tune, dev or test. Prefix `d28y`.
  2026-12-28 Pacific.

## Before paying for a verified early exit

In the 100k practice above **every lost solution** was
displaced by an erroneous early answer. The short check
itself is inexpensive. Pay for independent feedback on a
provisional answer before discarding the search state.
If the answer fails, undo the provisional work and resume
the main search. This is a training-only stopping rule
for a learner with a verifier. The deployment solver
gets no verifier and no early stop.

* Restrict the trial to the earlier 100k intervention on
  each training complement. Run the ordinary selective
  verifier at the early checkpoint when the second strategy
  found an answer. Accept a verified answer. On rejection
  restore the forward search as on any unsuccessful early
  check. This leaves the original inputs and outputs intact.
  Debit the early work as before. Do not restart, append
  a counterexample or update the policy in this search.
* Check every provisional answer and label against the
  independently audited training runs in `d28y`. Verify
  that all other requests and accepted early answers are
  unchanged. Regrade all final answers. Record the effect
  of resuming including any losses from having spent some
  of the backward allowance. Predict recovery of at least
  90% of the previously displaced successes. As a cost
  diagnostic also price replaying the ordinary solver
  from scratch on the rejected cases using its archived
  attempts.
* First run one timing and deployment at 150k per fold.
  Compare to the original end-only training and to accepting
  every conjecture in the early check. Require 90% recovery,
  both total times below the original, and at most 0.25 points
  lost overall and 0.50 at 4+ against the end-only learner
  before full repeats. If passed, use the same full cost
  ladder, coverage checks, paired intervals and decision
  criteria as in the previous registration. Use the pilot as
  the first timing. No tune, dev or test. Prefix `d28z`.
  2026-12-28 Pacific.

## Checking early in training buys more deployment search

The early check solved **68.78%** during practice versus
69.80% for waiting to the end and 64.98% with 25k. It
used 72.82% of the end-only attempts and retained 80.77%
of the new successes a longer search supplied. It missed
the 90% prediction. Against 25k, it added 4.09% and lost
0.29% of all requests. Against the full search, it added
0.24% and lost 1.27%. Every loss came from stopping on an
incorrect early proposal. Only 61.28% of proposals at the
early check were correct.

| Deployment | Solved | 4+ steps | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Original 150k | 76.04% | 62.22% | 17.73% | Reference | Reference |
| 150k | 75.99% | 61.52% | 18.02% | −8.45% | −5.39% |
| 175k | 75.99% | 61.66% | 18.31% | −5.23% | −2.95% |
| 200k | 76.08% | 61.80% | 18.36% | −1.80% | −0.45% |
| 225k | 76.23% | 62.08% | 18.31% | +0.71% | +0.54% |

**No dev follow-up for this rule.** Against both clocks
and reference timings, 200k fit every repeat. The change
was +0.05 points [−0.62, 0.70], with −0.42 [−1.54, 0.70]
at 4+ and +0.63 [−0.09, 1.36] wrong. At 150k the interval
for solves [−0.73, 0.60] crossed the acceptable loss.
See `d28y-frozen.json`, `d28y-results.json`,
`launch/d28ygrid.py` and `d28y.log`.

## Verification rescued every displaced practice solution

![Verified early exit and end-only practice](../reports/learning-value-20261221/verified-early-exit.png)

In the pilot the learner **kept every practice success**
and added 0.24% of all requests. It solved 70.04% using
83.42% of the original attempts. In the same histories,
restarting the end-only solver on the rejected proposals
would have taken 87.23%. The provisional path and its
label matched the earlier run everywhere, as did all
unaffected requests. The resumed search returned the
same failed program again on 45.67% of the rejections.

At 150k on excluded sources the pilot reached 76.13%
versus 76.04%, +0.10 points [−0.40, 0.60]. At 4+ the
change was +0.14 [−0.73, 1.08]. Against accepting every
early answer the overall change was +0.15 [−0.29, 0.58].
Initial savings of 9.85% CPU and 8.44% elapsed versus
the original solver qualified for repeats.

The first analysis used the full source vector for
the 4+ subset and failed on mismatched dimensions.
`launch/d28zfix.py` applied the same mask to the source
vector and reused all checked timings. See `d28z.log`,
`d28z-pilot.json`, `launch/d28zentry.py` and
`launch/nativez.py`. The private callback receives only
the proposed action path. Training feedback stays in the
Python worker and the search state remains live in the
native solver. Deployment is unchanged. 2026-12-28 Pacific.

## More search after verifying early answers

**A reliable saving and an uncertain gain.** Practice
and fitting saved 15.59% CPU and 11.91% elapsed. The
complete job then paid for 200k deployment in every
repeat. Solves changed by +0.39 points [−0.15, 0.95],
4+ by +0.70 [−0.28, 1.70] and wrong by +0.34 [−0.20,
0.89]. Intervals are paired by program source.

| Deployment | Solved | 4+ steps | Wrong | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|
| Original 150k | 76.04% | 62.22% | 17.73% | Reference | Reference |
| 150k | 76.13% | 62.36% | 17.92% | −9.77% | −8.71% |
| 200k | 76.42% | 62.92% | 18.07% | −3.25% | −3.71% |
| 225k | 76.47% | 63.06% | 18.17% | +0.02% | −1.71% |

At 225k the CPU median barely missed the original bill
and barely fit the refreshed bill. At 200k each repeat
saved 2.59–3.46% CPU and 3.29–4.01% elapsed relative to
the original. Using the refreshed reference, median
savings were 3.27% CPU and 3.55% elapsed. The next
250k covered both costs and reached 76.57%. Practice
decisions and fits repeated exactly. Builds were warm.
This is a private training experiment.

Neither criterion for dev passed. The interval at 200k
included zero. At 150k the lower bound at 4+
was −0.73 points, below the −0.50 savings threshold.
`d28z-frozen.json`, `d28z-results.json`,
`d28zfix.log`, `launch/d28zfix.py` and
`launch/d28ygrid.py`. 2026-12-28 Pacific.

## Before dividing the same allowance among early checks

The [first verified exit](#verification-rescued-every-displaced-practice-solution)
spends up to a fifth of the finishing budget once.
Search is accumulating evidence throughout. Can a
learner obtain equally useful lessons sooner by
occasionally asking whether what it has is enough?
Use a geometric schedule, so the price of earlier
questions stays small next to the last. This tests
a procedure for collecting experience. The learned
objects remain callable functions and the prices
that guide search on other tasks.

* Same 100k practice, forward solver, 10% finishing
  allowance and verifier. Check after 1.25%, 5% and
  20% of forward attempts. Divide the existing early
  allowance in proportion to those milestones. Give
  any rounding remainder to the last. Use leftover
  attempts at the ordinary end only. Credit every
  call, including failed or repeated proposals. On
  rejection resume in the same forward chart. Run
  the ordinary training verifier again on a repeated
  proposal. Check all provisional grades independently
  and check the forward, backward and overall limits.
  No access to reference programs.
* Compare a fresh single 20% check and the geometric
  schedule on the separate training complements.
  Verify exact single-check parity with the archived
  runs, and all final answers with the independent
  grader. For an attribution control try spending
  the entire early allowance at 5% once. Quantify
  which costs and successful lessons move. Fit the
  same library and learned price model after each
  schedule. Run end-only 200k search on the excluded
  sources, identical across methods apart from the
  fit. Rotate measurement order, warm builds, bill
  all training, deployment and ordinary grading.
* Predict the geometric rule saves at least 5% of
  practice CPU over a single 20% check and retains
  at least 99% of its successful lessons. For a
  repeat require those thresholds, no increase on
  either whole-job clock and losses of at most 0.25
  points overall and 0.50 on 4+. The cheaper 5%
  control may qualify separately. For a survivor
  repeat across orders and reinvest on training
  sources using the [earlier comparison](#more-search-after-verifying-early-answers).
  Require a positive lower paired 95% solve bound
  with nonnegative 4+ at covered cost or 5% total
  CPU and elapsed savings, cheaper in every order
  with lower bounds above −0.50 overall and −1.00
  at 4+, before dev. No tune or test. Prefix
  `d28ar`. 2026-12-29 Pacific.

## Earlier checks preserve practice solves but change the lessons

![When to request verification](../reports/learning-value-20261221/checking-sooner.png)

Spreading the same allowance across 1.25%, 5% and
20% of forward search kept **100.00%** of previous
practice successes. Only 91.59% retained the same
action sequence. On excluded sources the new policy
solved 76.38% against 76.42%, a difference of −0.05
points [−0.72, 0.62]. At 4+ it lost 0.84 [−2.09, 0.41].
This misses the practice CPU and 4+ targets. Keep the
single 20% check for further work on early exits.

| Practice check | Practice solves | Exit early | Practice CPU saved | Later solves | 4+ | Later wrong |
|---|---:|---:|---:|---:|---:|---:|
| 20% | 70.04% | 9.79% | — | 76.42% | 62.92% | 18.07% |
| 5% | 70.19% | 13.88% | −4.59% | 76.47% | 62.08% | 17.88% |
| Geometric | 70.38% | 21.58% | 2.94% | 76.38% | 62.08% | 17.88% |

With geometric checks the earliest opportunity alone
closed 14.32% of all practice requests. Repeats were
11.43% of proposals. The 6.12% drop in attempts
reduced complete job CPU by 1.47% and elapsed by
0.67%. Spending the allowance all at 5% increased
both. In this pilot each schedule had one warm run
per training complement with rotated order. The
20% control matched its earlier training and
deployment, including the fit. All limits,
provisional answers and final grades checked.
The terminal disconnected during training and
the capped service finished normally. See
`launch/d28arnative.py`, `launch/d28arentry.py`,
`launch/d28argrid.py`, `d28ar-results.json`,
`d28ar.log` and `study-d28ar.log`. 2026-12-29 Pacific.
