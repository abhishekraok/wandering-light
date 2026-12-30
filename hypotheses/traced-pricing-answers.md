# When should search trust its first complete program?

## Before comparing costs at completion, 2026-12-25 Pacific

The solver [learns procedures that run backwards](traced-learning-without-requests.md).
For a desired result and a known operand it computes
the missing operand and looks it up among earlier results.
To order these questions it uses the cost of the inverse,
the forward operation and the known operand. The price of
the missing operand is unknown. Once recovered, that
operand may require an expensive calculation. A cheap
question can lead to a very unlikely answer.

[Short searches sometimes return too early](traced-another-policy.md#retrying-only-after-a-miss-fails-on-tune-2026-12-25-pacific).
The [handwritten search](../experiments/traced_fragments/search.cpp)
already takes the minimum **complete** program price
among its feasible joins, then checks the winner.
Discovered inverses are fallible. Verify each candidate
by actually running the forward operation on all shown
pairs before trusting it. No extra example queries or
access to grades. The decision is how to rank verified
programs by what search learned. Check two questions.

* With the existing forward chart and same 10% reverse
  reserve, pay for more lookups **after** an answer fits.
  Choose the program with the smallest full forward price.
  Ties retain the earlier submission. Compare to the
  shortest action sequence with price breaking ties and
  to ranking the probes by known forward cost only.
  Spend up to 32, 256 or the remaining attempts, counting
  each check. Preserve the previous winner if the budget
  runs out. Keep failures and all checks in the bill.
  Test the disabled path and first-answer telemetry
  against the original, including pending computations.
* Use the ungraded learner with synthetic inverse
  procedures and separately the corrected student with
  learned inverses. Same lifted calls, delayed evaluation
  and caching, 10k and 50k on tune. Regrade independently.
  Expect a benefit for ungraded learning at small caps.
  Require at least a point overall and higher 4+ at one
  cap with at most half a point lost at the other. Check
  first and final answer differences. If genuine choices
  are too rare to allow this, stop the ranking trial.
  For a survivor include discovery, training, deployment
  and grading, give the cheaper solver 25%, 50%, 100% more
  attempts then double to cover CPU and elapsed. Replicate
  across orders and on excluded source groups. Require
  positive lower paired 95% bound and better 4+ at covered
  cost before dev.
* **Can the program itself tell us to continue looking?**
  Separately use the complete histories of
  [earlier tune searches](traced-choosing-questions.md)
  to compare how a 10k, 50k or 100k answer changes at a
  larger cap for the same learner. Separate misses,
  forward answers and completed joins. Forecast changes
  from the complete price, length and whether the answer
  required backward steps. Start with continuing only on
  misses, only on joins or on both, and with cuts at
  25%, 50% and 75% of the distribution of join prices or
  lengths in a workload. No feedback from the evaluator.
  Compare with keeping the cheaper answer on a change.
  Estimate CPU both from restarting and from reusing
  previous work, without claiming a speedup from replay.
  Require a gain of one point at no more than 10% extra
  estimated work, or at least 15% less work at equal or
  higher solve, relative to a measured uniform point.
  Any promising result must be run live against simple
  controls and refitted on training groups before further
  evaluation. Never fit on tune or dev. No locked test.

Evidence under `checkpoints/learning-value-20261221/` in
the main checkout.

## Price or length alone does not tell us when to continue

[The original replay](traced-another-policy.md#retrying-only-after-a-miss-fails-on-tune-2026-12-25-pacific)
lost to a single longer search. **At the shortest cap, most
recoveries come from earlier misses. At larger caps, correcting
an earlier answer matters about as much.** Replaying higher
limits with the very same trained policies gives the following.

| Change in allowance | Early solve | Later solve | Gain from misses | Wrong join becomes right | Right join becomes wrong |
|---|---:|---:|---:|---:|---:|
| 10k → 50k | 68.93% | 73.14% | 3.18% | 1.17% | 0.14% |
| 50k → 100k | 73.14% | 74.68% | 0.77% | 0.92% | 0.14% |
| 50k → 400k | 73.14% | 76.00% | 1.46% | 1.66% | 0.26% |

Changes are shares of all requests. No direct forward
answer changed grade. At 50k, 9.65% of requests ended in
a join. Their accuracy was 52.38%, rising to 60.23% at
100k and 66.79% at 400k. The price decreases in most
recovered cases but also in almost every loss. Keeping
the cheaper verified fit instead of the latest on each
change gives 74.66% at 100k and 75.95% at 400k.

Compare the registered rules with each measured uniform
cap between the endpoints. Pool the random, information
and weighted halves with the 25k uniform practice rule,
averaging across orders. The largest improvement within
10% extra solver CPU is +0.34 points when paying for a
restart and +0.60 under an optimistic estimate of reuse.
No rule saves 15% without a loss. The reuse estimate
takes the slower search on each continued task, ignoring
any extra work needed to ask about an early answer. No
live scheduler for this rule. Continue with comparisons
within the same reverse allowance.

See `launch/joinreplay.py` and `jc-bills.json` derived
from the same archived tune trials.

## The cheapest matching program often changes without helping

**No new correct answers on tune.** Among joins made
by the original solver, retaining the least expensive
verified proposal changes 28.12% to 45.45% of programs
at the full reverse allowance. The share of
previous misses solved by choosing on price is 0.00%.
Using the shortest action sequence or omitting the
inverse price in the probe order sometimes loses a
previously correct answer.

| Learner | Cap | Initial solve | Ends in a join | More than one verified hit | Cheaper selected | Grade changed |
|---|---:|---:|---:|---:|---:|---:|
| Ungraded | 10k | 68.38% | 11.00% | 90.62% | 28.12% | 0.00% |
| Ungraded | 50k | 72.51% | 7.22% | 90.48% | 38.10% | 0.00% |
| Corrected | 10k | 71.82% | 10.65% | 77.42% | 29.03% | 0.00% |
| Corrected | 50k | 74.91% | 7.56% | 100.00% | 45.45% | 0.00% |

The last three columns condition on original joins.
Repeated checks may involve equivalent programs.
Choosing the cheapest after spending the remainder
adds work equal to 2.86% to 3.42% of final attempts.
At neither smaller allowance did any selection gain
a correct answer. This only checks our proposed choices.
An oracle could still find other candidates useful.

The original and disabled builds and first-hit telemetry
match, including executions of pending work. Independent
grading agrees for final answers. The initial diagnostic
reader looked for the chosen program inside the price
record and then assumed changing probe order could never
drop a fit. Corrected both assumptions before analysis.
See `launch/{complete-joins-jc.sh,complete-joins-jdv.sh,joinchoice.py,joinchoice-src/,jctest.py}`,
`{jc,jdv}{10,50}-proof.json` and `jc-selected.json`.

## Before learning which early exits would lose a solve

[Checking provisional answers during practice](traced-when-to-stop-practice.md#verification-rescued-every-displaced-practice-solution)
gives a free training signal about continuing computation.
The teacher can observe **a loss avoided**. An early answer
is wrong and the resumed search solves the problem. An
early wrong answer followed by another error provides a
different lesson. A verified early success cannot become
more correct. The teacher never needs to search past it
to label this event. It also cannot see when waiting
would spoil an early success.

This tests one-sided supervision for [learning to defer](https://papers.neurips.cc/paper_files/paper/2022/file/bc8f76d9caadd48f77025b1c889d2e2d-Paper-Conference.pdf).
[Earlier predictors](traced-synthesizing-inverses.md#does-the-same-answer-come-back)
used correctness or future agreement at repeated checks.
Here the labels come from a cheaper policy than the one
that will use the decision. The fitted prices and new
functions shift the distribution of early answers.

* Fit on the actual training complement of each
  `d28z` solver. Compare ridge predictions of a loss
  avoided and of an early mistake. Use log lengths of
  the question and candidate, token diversity, output
  repetition, primitive operation counts in the expanded
  program and ordinary request features. Exclude all
  training-only metadata, source identity and grades from
  prediction. Hold the deployment solver frozen.
* On excluded sources observe the same provisional answer
  at 20% of the forward budget and **both** possible
  continuations. Run the early-exit solver and a second
  copy which always resumes, keeping identical charges
  for the check. Verify the provisional path, continued
  work and regrade both independently. Compare the actual
  end-only solver without the extra check too. Use 200k
  as primary and 150k as sensitivity. No feedback at
  deployment. In this screen simulate acceptance from
  these records. No CPU or elapsed savings claim.
* Within each excluded fold accept the 70% of early
  proposals with the lowest predicted risk. Also report
  50% and 90%, shorter programs first, accepting all,
  and random acceptance at the same expected attempts
  saved. Compare the share of harmful exits caught, the
  share of helpful exits lost, attempts and overall and
  4+ solves. Use paired 95% intervals on generating
  sources for fixed choices.
* Expect predicting a loss avoided to catch more harmful
  exits than predicting mistakes. For live confirmation
  require the primary policy to save 10% of attempts
  against end-only, lose at most 0.10 points overall
  and 0.25 at 4+, and gain at least 0.10 over matched
  random with no loss over predicting mistakes and
  preferring shorter programs. Check the direction at
  150k. Require a positive lower bound against random
  before claiming value from learning. No tune, dev
  or locked test. Evidence prefix `d28ab` under
  `checkpoints/learning-value-20261221/`. 2026-12-28 Pacific.

## Predicting mistakes keeps the solve rate in replay

![Acceptance of a provisional answer on excluded sources](../reports/learning-value-20261221/when-to-accept.png)

**The simpler error target is a better candidate.**
In the 200k deployment, predicting a mistake and accepting
the lowest-risk 70% of proposals preserved 76.42% solves
and saved 22.72% of attempts. Predicting a lost solve missed
the 4+ requirement and lost to predicting errors. The
difference between the learned targets is uncertain.

| At 200k | Solved | 4+ steps | Wrong | Attempts saved |
|---|---:|---:|---:|---:|
| No early check | 76.42% | 62.92% | 18.07% | Reference |
| Always accept | 76.08% | 61.94% | 18.36% | 32.43% |
| Always resume | 76.38% | 62.78% | 18.07% | −0.67% |
| Prefer short programs | 76.33% | 62.36% | 18.12% | 21.56% |
| Predict lost solve | 76.33% | 62.36% | 18.12% | 22.83% |
| Predict error | 76.42% | 62.78% | 18.02% | 22.72% |

The check produced an early answer on 9.21% of requests.
Taking it would have cost a solve on 0.44% of all requests
and gained one on 0.15%. The lost-solve model intercepted
55.56% of the harmful exits. The error model intercepted
88.89%, though it also missed 33.33% of beneficial exits.
Compared with random acceptance at matched expected attempts,
the gains were +0.15 points [0.01, 0.31] and +0.25 [0.05,
0.50] respectively. Against preferring short programs the
error rule gained only +0.10 [−0.14, 0.34].

At 150k, predicting errors gave 76.04% against 76.13%
without checking and saved 21.78% of attempts. The gain
over matched random was +0.28 [0.05, 0.54]. Predicting
lost solves gave 75.94% with 22.27% saved. At 200k,
accepting just 50% on predicted error gave 76.47% with
15.98% saved. Accepting 90% gave 76.23% with 29.09%
saved. These sensitivity checks share source groups.

All candidate paths at the checkpoint agreed in both
branches. Every answer was independently regraded.
This is a simulation with a quantile from an entire
deployment batch. It omits fit time, prediction time
and synchronization. The error comparator was a secondary
result. Recheck it with a cutoff chosen in practice and
charge the entire job before using it.
`d28ab-results.json`, `d28ab.log`,
`launch/d28abgrid.py` and `launch/d28abentry.py`.
2026-12-28 Pacific.

## Before making the decision on arrival

* Use the same verified early exits in practice and
  learn to predict mistakes. Compute an empirical 70th
  percentile cutoff on those same training proposals.
  Use the same penalty and features as above, no
  calibration on held-out proposals. Resolve ties by a
  stable hash of the visible question, with a threshold
  set in practice. At deployment accept immediately below
  that cutoff or resume in place. Compare to an identical
  cutoff procedure using only expanded program length
  and to accepting everything. No batching or grade
  feedback to the inference rule. The achieved acceptance
  rate can differ from the intended one.
* Charge the archived practice bill and a separate new
  fit process for the rule. Charge all in-search decisions.
  Verify all 200k answers and work against the replayed
  alternatives on the same excluded sources. Check both
  the threshold and which comparison each answer used.
  Report changes against `d28z` at 200k, length, always
  accepting and random at matched expected attempts.
  Compare as well to the original `d28n` 150k reference.
* Pilot one complete timing per method and fold at 200k.
  Require at most 0.20 points lost to end-only at 200k
  and 0.50 at 4+, no loss against accepting everything,
  and lower whole-job CPU and elapsed for the learned
  rule. If passed, repeat by order and compare to the
  length and unfiltered rules at the same cost. If it
  fails because of calibration, check the rate shift
  between phases. Predict an ascent to 250k while
  staying under both clocks of end-only 200k. Use the
  same initial activation for the length control if
  it alone qualifies. Record the price grid before
  repeating. This tests a new live rule on familiar
  sources. No tune, dev or test. Prefix `d28ac`.
  2026-12-28 Pacific.

## Live acceptance with a cutoff learned on training proposals

**It worked on arrival, with almost no elapsed time to
spare.** In the pilot the error rule accepted 65.08% of
proposals, saved 21.05% of deployment attempts and kept
76.47% solves. All live choices, answers, charges in
attempts and independent grades matched replay. Both
cutoffs passed the screen. Changes in whole-job time
include separate fits of the cutoff or predictor.

| At 200k | Accepted | Solved | 4+ steps | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| No early check | — | 76.42% | 62.92% | 18.07% | Reference | Reference |
| Always accept | 100.00% | 76.08% | 61.94% | 18.36% | 8.65% | 6.03% |
| Prefer short programs | 46.56% | 76.38% | 62.64% | 18.07% | 2.91% | 0.12% |
| Predict error | 65.08% | 76.47% | 62.92% | 17.97% | 4.91% | 0.05% |

Predicting mistakes gained 0.29 points [0.08, 0.52]
over random acceptance at matched expected attempts,
0.39 [0.10, 0.73] over accepting everything, 0.10
[−0.10, 0.29] over length and 0.05 [−0.10, 0.24]
over end-only. Against the original 150k learner it
gained 0.44 [−0.10, 0.99]. These are the same excluded
sources used for screening. Repeating the timings
will not narrow the uncertainty in solves.
`d28ac-pilot.json`, `d28ac.log`, `launch/d28acgrid.py`,
`launch/d28acrule.py`, `launch/d28acentry.py` and
`launch/nativez.py`. 2026-12-28 Pacific.

## Before reinvesting the savings from predicting mistakes

* Repeat the 200k pilot across the remaining orders.
  Reuse its first order, with the same practice and
  separately timed fits. Rotate the order of the live
  strategies. Measure warm builds. Pair by generating
  source, treating repeats as timings of the same answers.
* Use the 200k end-only deployment of `d28z` as primary
  whole-job budget and the original 150k `d28n` as a
  second budget. For each live rule also try 175k if
  200k misses either budget, then 225k, 250k, 275k,
  300k, 350k, 400k and double until each exceeds both
  budgets on both clocks, medians and every repeat. If
  necessary try 150k and halve until affordable. Freeze
  the largest cap fitting median CPU and elapsed and the
  one fitting every order as well before scoring new
  deployments. Use the latter for decisions. Check each
  control also at the first cap covering the corresponding
  learned job on both clocks. Audit grades, actual
  decisions and repeat stability.
* Expect a CPU advantage at 200k and, given the pilot,
  doubt that the separate fit will pay for 250k. Advance
  to a frozen dev test for a gain of 0.20 points with
  positive lower bound against end-only or savings of
  5% on both clocks with lower bounds above −0.50
  overall and −1.00 at 4+. Require no point loss overall
  against both live controls at their own affordable
  caps. If elapsed is limiting, test fitting in the same
  pass as learning the policy. No dev or test yet.
  Prefix `d28ad`. 2026-12-28 Pacific.

## Before sharing the representation between the two fits

The solver learns which actions to try and the stopping
rule learns whether to accept their result. Both use
the same requests. In the pilot a separate read and fit
for error prediction took 3.75% of whole-job elapsed
time. Test the follow-up when elapsed is limiting.

* Reuse the same training examples and unchanged fitting
  procedures. In a fresh process load once, cache the
  request encoding across estimators and fit the policy
  and early decision together. Compare the error rule,
  the length cutoff and the policy alone in rotated
  order. Save all three components (prices, definitions
  and, where relevant, the cutoff with its predictor).
  Require exact array and vocabulary parity with the
  separately learned models before reusing deployment
  timings. Repeat also on each archived practice bill.
  Give end-only and always-accept the same fresh fit
  timings for the policy alone.
* Pair with the actual recorded deployments from the
  live comparison. Report CPU and elapsed for the whole
  job and for deployment alone. Estimate the repeated
  deployment break-even point on both clocks by holding
  question mix and job size fixed. For the 200k end-only
  job and the original 150k reference use the same grid,
  controls, uncertainty and dev criteria. Keep 200k as
  a separate reference for the cost and accuracy
  margins. Predict a saving of at least 2% of complete
  elapsed time over the separate fit at that cap.
  Do not treat a different process start as scientific
  evidence for better predictions. Prefix `d28ae`,
  excluded training sources only. 2026-12-28 Pacific.

## A useful deployment saving shrinks after a separate fit

**Reinvesting the saving left solves close.** On
excluded sources, the learned stopping rule took
13.82% less deployment CPU and 13.07% less deployment
elapsed than waiting until the end. The whole job
saved only 5.91% and 1.40%. It could not pay for 225k
within the elapsed budget. At 250k it used 1.00%
less CPU but 2.30% more elapsed than the 200k job.

| Under the 200k end-only budget | Affordable cap | Solved | 4+ steps | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Wait until the end | 200k | 76.42% | 62.92% | 18.07% | Reference | Reference |
| Accept every proposal | 275k | 76.38% | 62.50% | 18.46% | 2.60% | 1.53% |
| Prefer short programs | 200k | 76.38% | 62.64% | 18.07% | 3.61% | 1.03% |
| Predict a mistake | 200k | 76.47% | 62.92% | 17.97% | 5.91% | 1.40% |

Changes in solves for the predictor against these
alternatives in table order were +0.05 points [−0.10,
0.24], +0.10 [−0.15, 0.38] and +0.10 [−0.10, 0.29].
These are paired 95% intervals over generating sources.
Allowing the other live rules the first caps that cover
both predictor clocks gave 76.38% for always accepting
at 300k and 76.52% for length at 225k. Both comparisons
remain uncertain. Using medians alone buys 300k for
always accepting. All other primary limits are unchanged.

The original job with 100k practice and 150k deployment
(`d28n`) leaves enough for the error
rule at 250k. It solves 76.62% against 76.04% with
4.21% less CPU and 1.49% less elapsed. Overall +0.58
points [0.00, 1.16] and at 4+ +0.98 [0.00, 2.08]
both touch zero. Wrong rose by 0.39 [−0.19, 0.96].
Length at 250k reached 76.57%, always accepting at
300k reached 76.38%. The latter reached 76.42% at 350k
under the median-only rule. The first covering end-only
and length runs both solved 76.57% at 250k. Always
accepting covered both clocks in every repeat at 400k,
with 76.52%. No dev criterion passed.

Every answer, path and decision repeated across timings.
Independent grading agreed. The first driver compared
two sums of the same times for exact floating point
equality. The difference was less than a nanosecond.
Rechecked within that tolerance and kept all the paid
cells. See `d28ad-frozen.json`, `d28ad-results.json`,
`d28ad.log`, `d28adfix.log`, `launch/d28adgrid.py` and
`launch/d28adfix.py`. 2026-12-29 Pacific.

## Sharing the fit buys more search by a narrow margin

![Shared fitting, search and elapsed cost](../reports/learning-value-20261221/live-decisions.png)

**The gain over waiting is positive here and misses the
prespecified size.** All fitted arrays, definitions and
cutoffs agree exactly. Sharing request encodings and a
fit process reduced whole-job elapsed by 1.25% against
the separate fit at 200k, short of the predicted 2%.
The fresh policy-only fit also took longer. Always
accepting lost 1.52% in elapsed to this change of fit.

| Under the fresh 200k budget | Affordable cap | Solved | 4+ steps | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Wait until the end | 200k | 76.42% | 62.92% | 18.07% | Reference | Reference |
| Accept every proposal | 275k | 76.38% | 62.50% | 18.46% | 2.66% | 1.45% |
| Prefer short programs | 225k | 76.52% | 63.06% | 18.12% | 0.88% | 0.44% |
| Predict a mistake | 250k | 76.62% | 63.20% | 18.12% | 1.56% | 0.47% |

At 250k, gains against waiting were **+0.195 points**
[0.05, 0.40] overall and +0.28 [0.00, 0.71] at 4+.
The 0.20 threshold applies before rounding. Wrong
changed by +0.05 [−0.15, 0.25]. Against short programs
the gain was +0.10 [−0.10, 0.29], against accepting
all +0.24 [0.00, 0.50]. The first covering controls
at 250k for length and 300k for always accepting
gave contrasts of +0.05 [−0.10, 0.24] and
+0.24 [−0.05, 0.54]. The latter still trailed by 0.84
[0.28, 1.55] on 4+. This is a secondary comparison.

The 250k job was within the fresh reference on every
repeat. Against the earlier, faster end-only job it
would have exceeded elapsed by 0.86% in the median
and missed every repeat. At 225k it fits even that
budget and solves 76.57%, +0.15 [0.00, 0.34].
Under the original `d28n` budget, 275k for prediction
tied 250k for length at 76.57%. Always accepting at
300k reached 76.38%. The first covering controls for
waiting, length and always accepting were 225k, 275k
and 350k respectively. None separated from prediction.
The fresh comparisons gave the same affordable choices
for medians and for every repeat.

At a fixed 200k, the error rule saves 6.38% CPU and
3.92% elapsed against the fresh end-only fit. The
deployment saving would repay the extra fit in
1.0–1.9% of a deployment on CPU and 8.2–14.4% on
elapsed, assuming linear reuse at the measured mix.
**If used twice**, projected savings grow to 8.67%
and 6.22% on the whole job, holding the training
bill fixed. These are projections on already screened
training groups. The single-job threshold failed on
both solve gain and elapsed saving. Keep this as a
candidate for repeated inference, with a short-program
control. No dev or test.
`d28ae-frozen.json`, `d28ae-results.json`, `d28ae.log`,
`launch/d28aefit.py`, `launch/d28aegrid.py` and
`launch/plot-live-decisions.py`. 2026-12-29 Pacific.

## Before measuring reuse on distinct workloads

The [shared fit](#sharing-the-fit-buys-more-search-by-a-narrow-margin)
predicted a saving when used twice. Repeating exactly
the same requests could just reward memorization.
Reverse the training split to test on **different**
requests. This also tests transfer from fewer examples.

* Train an independent learner on each single source
  fold and deploy it separately on each of the other
  folds. Keep every generating source together. No
  updates at deployment. Every request is served by
  different learners that excluded it. Average their
  results per request and pair by generating program
  for 95% intervals. Timing repeats share outcomes.
  The source groups were used for earlier research.
  This is a change of training volume and reuse within
  training data, not a fresh evaluation set.
* Use the same 100k practice with verified exits and
  the same shared fit including all fixed settings.
  Check that the practice traces agree with the old
  independent search on the same requests. Charge one
  practice and fit per learner plus all its deployments.
  At 200k compare end-only, accepting everything, length
  and the error rule. Verify the same learned policy
  across choices and the exact threshold from training.
  Recompute decisions from shown examples and regrade
  all final submissions independently.
* Predict lower error than always accepting, at least
  5% savings of whole-job CPU and elapsed vs end-only
  and at most 0.20 points lost overall and 0.50 at 4+
  at 200k. First time one complete order. Require at
  least 3% savings on both clocks, those accuracy
  margins and no loss against accepting everything
  for repeats. If passed, repeat the same 200k jobs
  and try 225k, 250k, 275k, 300k, 350k, 400k and double
  until each alternative covers end-only on medians
  and all repeats for both clocks. If needed reduce
  to 175k then 150k and halve. Freeze the largest
  affordable choices before examining new outcomes.
* For repeated inference require 5% lower median
  cost on both clocks at 200k, cheaper in every
  order, lower bounds above −0.50 overall and −1.00
  at 4+, and no overall point loss against length or
  always accepting at their own affordable limits.
  Alternatively a gain of 0.20 points with a positive
  lower bound at affordable cost and no 4+ loss would
  also justify follow-up. Require a positive bound
  against both live controls at covering costs to
  attribute a solve advantage to learning. Keep any
  transfer test separate. Prefix `d28ai`. No dev
  or locked test. 2026-12-29 Pacific.

## First timing with distinct deployments

At 200k the predictor passed the pilot with 12.67%
less CPU and 10.06% less elapsed for training and both
deployments. The loss against waiting was 0.195
points on the unrounded score, just inside the pilot
criterion. Repeat timing before interpreting the
savings. The solver had less training per fit than
in the earlier comparison.

| Early rule | Solved | 4+ steps | Wrong | Deployment attempts saved |
|---|---:|---:|---:|---:|
| Wait | 74.60% | 59.69% | 19.05% | Reference |
| Accept all | 73.96% | 58.85% | 19.53% | 30.97% |
| Length | 74.38% | 59.34% | 19.12% | 12.50% |
| Predict a mistake | 74.40% | 59.34% | 19.09% | 22.16% |

The predictor gained 0.44 points [0.17, 0.76] over
always accepting and 0.02 [−0.17, 0.22] over length.
The change from waiting was −0.19 [−0.44, 0.05] and
−0.35 [−0.88, 0.20] at 4+. Independent grading and
the practice and decision checks passed. See
`d28ai-pilot.json`, `d28ai.log` and
`launch/d28aicore.py`. 2026-12-29 Pacific.

## Before hiding the vocabulary from the stopping rule

Can two numbers replace the operation counts and
domain-specific question features? A model that
only sees program size and the information in the
pairing of examples could move between different
machines. First test whether these signals work here.
An [earlier test of ambiguity](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision)
used the same information measure when declining
answers. Here the alternative is to resume a search
on the same problem.

* In the paired `d28ab` records, let L be the
  expanded instruction count. Let I be the log
  number of distinct arrangements of the displayed
  outputs, the log factorial of the number of
  examples minus the sum of log factorials of each
  output frequency. This is a measure of variation
  under permutation. It says nothing about how the
  solver sampled its guesses.
* Fit a ridge prediction of a provisional mistake
  using only log(1+L) and I. Keep the original
  standardization, penalty 16 and 70% training
  quantile with visible-question tie breaks. Compare
  with the full predictor, length alone, higher I
  first, and a fixed balance (1+L)/(1+I), preferring
  lower values. Also train the compact rule on the
  **ordinary** submitted answers of the earlier
  `d28n` practice instead of the early probes. For
  that comparator calibrate the cutoff on the same
  early training proposals with no need for their
  labels. Hold deployment prices fixed throughout.
* Check the full predictor and length decisions
  against the live 200k results. Replay exact
  alternatives. Report error discrimination by AUC
  within each excluded group partition, actual
  savings and solves, plus 150k sensitivity. Also
  compare the orderings at identical expected savings
  per partition, randomizing at the boundary. This
  last diagnostic uses both possible attempt counts
  and cannot make live choices. Use matched random
  acceptance and paired intervals over sources.
* Expect the compact rule to match the full one
  within 0.10 points at equal work and beat length
  by 0.10. For a live candidate require 15% saved
  attempts against end-only at both budgets, within
  0.15 points overall and 0.50 at 4+ of waiting at
  both, and no more than 0.10 lost to the full
  predictor at matched work. Require a positive
  paired lower bound over the fixed balance to infer
  value from learning the tradeoff. Prefer the fixed
  rule if it passes and the difference is uncertain.
  No new timing or transfer claim. No tuning, dev
  or test inputs. Prefix `d28ak`. 2026-12-29 Pacific.

## Two numbers predict mistakes and miss some good exits

The compact predictor learned the same signs on every
training complement. Estimated risk rose with program
size and fell with the information in the pairing. At
200k it saved 19.95% of attempts and kept 76.38%
solves. It narrowly passed the replay screen. At equal
work its lead over the fixed formula was **0.05 points
[0.00, 0.15]**. This does not establish that learning
the tradeoff helps.

| 200k replay | Error AUC | Accept | Solved | 4+ | Wrong | Work saved |
|---|---:|---:|---:|---:|---:|---:|
| Full predictor | 84.82% | 65.08% | 76.47% | 62.92% | 17.97% | 21.05% |
| Only length and information | 82.10% | 62.43% | 76.38% | 62.50% | 18.07% | 19.95% |
| Same, fit on ordinary answers | 81.90% | 68.78% | 76.28% | 62.22% | 18.17% | 22.31% |
| Fixed balance | 77.14% | 54.50% | 76.42% | 62.64% | 18.02% | 16.18% |
| Shorter programs | 73.57% | 46.56% | 76.38% | 62.64% | 18.07% | 12.96% |
| More information | 72.95% | 75.66% | 76.23% | 62.22% | 18.22% | 24.97% |

AUC is the probability of ranking an error above a
correct proposal, with half credit for ties, averaged
over folds. At the same expected saved attempts as the
full rule, the compact one lost 0.10 points [−0.29,
0.10] against it and beat matched random by 0.17
[0.03, 0.33]. Against length it gained 0.05 [0.00,
0.15], below prediction. The fixed balance missed
the 150k matched-work margin. At 150k the compact
rule with its own training cutoff saved 19.12% of
attempts and solved 76.04% against 76.13% for waiting.
At matched work, it lost 0.56 [−1.14, −0.14] at 4+
to the full predictor.

All 200k length and full predictions reproduced live
choices and charges. At matched work the analysis uses
the cost of both possible outcomes for each proposal.
This is a diagnostic of the rankings, unsuitable as a
live rule. No elapsed or CPU saving inferred from this
replay. `d28ak-results.json`, `d28ak.log` and
`launch/d28akgrid.py`. 2026-12-29 Pacific.

## Before asking for help in a different language

Does the compact predictor carry useful information
across languages? Move its frozen slopes from a stack
solver to Python function chains. Use a new decision
with observable consequences. A learner can ask for
more examples for only some provisional answers.
The best error detector need not choose the most
repairable errors.

* Use valid novel teaching targets from the earlier
  [Python chain study](traced-teaching-between-machines.md#before-testing-transfer-between-languages).
  Pool the two workloads and keep the first target per
  distinct input type and vector of outputs on the
  common lesson panel. Use the first recorded chain
  as teacher. No access to its path in the learner.
  Generate questions independently in orders 0, 1
  and 2. Shuffle the valid demonstrations and reveal
  six pairs, with two more available on request.
  Assess on **all** valid demonstrations and on
  every defined result in the separate wider panel.
  Require some assessment data beyond the lesson
  panel and report any exclusions.
* Search in the Python machine itself. Breadth-first
  search over the common integer and list operations
  in their original order, merging equal typed columns.
  Cap each search at 4096 proposed extensions. A
  request for extra pairs permits restarting with the
  expanded evidence if either pair refutes the first
  answer. Keep the original otherwise. No other second
  chance. Directly replay all candidate and teacher
  outputs. Measure proposals and primitive calls,
  including checking the two new pairs.
* With no Python labels or calibration, average the
  compact predictions from the stack training folds.
  Count a Python operation as one instruction. Among
  initial submissions ask about the riskiest 30%.
  Tie groups get equal fractional weight at the
  boundary. Compare the fixed balance, length alone,
  information alone, random requests and asking about
  everything. Report error AUC, errors caught, solve
  rate after repair and extra work. Pair by original
  teaching behavior across orders. Check the cost
  of giving the strongest simple rule enough requests
  to also cover expected incremental primitive calls.
* Expect an AUC above 65% and a gain over random of
  at least 0.50 points after repair. Require positive
  paired lower bounds over random and the fixed rule
  at the same question allowance, with no loss to
  length or information alone, before a timing test.
  Check also the comparison at covering cost. This
  is a transfer test of the ranking, with a teacher
  present. It cannot improve an ordinary traced score
  by asking for hidden examples. No tune, dev or
  locked test. Prefix `d28al`. 2026-12-29 Pacific.

## An error in Python need not be repairable

![Error ranking and the value of asking for help](../reports/learning-value-20261221/transfer-stopping.png)

With the same requests to the teacher, transferring
the learned rule gained **0.91 points [−0.18, 2.25]**
over random and 0.76 [0.00, 1.89] over the fixed
balance. The error AUC was 63.99%, short of 65%.
Information alone reached 64.98% after repair.
Every teaching target had assessment data. No
timing follow-up.

| Rule | Questions | Errors queried | Available repairs made | Extra calls | Solved |
|---|---:|---:|---:|---:|---:|
| Never ask | 0.00% | 0.00% | 0.00% | 0.00% | 62.63% |
| Stack coefficients | 30.00% | 42.82% | 51.39% | 5.05% | 64.90% |
| Fixed balance | 30.00% | 46.10% | 38.89% | 4.70% | 64.14% |
| Longer program | 30.00% | 53.84% | 27.27% | 1.36% | 63.86% |
| Less pairing information | 30.00% | 43.44% | 52.78% | 5.09% | 64.98% |
| Random | 30.00% | 30.00% | 30.00% | 2.12% | 63.99% |
| Random at equal calls | 64.06% | 64.06% | 64.06% | 5.05% | 65.62% |
| Longer at equal calls | 79.66% | 78.47% | 72.74% | 5.05% | 66.13% |
| Always ask | 100.00% | 100.00% | 100.00% | 7.08% | 67.17% |

Questions are the share of submitted answers checked.
Errors queried measures whether a wrong answer was
selected, even when both replies failed to expose
the error. Repairs measure the share of the gain from
always asking, averaged over orders. Choosing long
programs reached many errors but made few repairs.
Extra calls are incremental primitive applications
relative to the original search. Random at equal
calls won by 0.73 points [−0.49, 2.10] using more
teacher replies, an uncertain lead. No single rule
wins both comparisons. The calls comparison uses
costs observed after the fact.

The first analysis charged a full application of a
candidate even when it failed partway through a check.
The correction counts executed calls and also keeps
free ties in the covering comparison. Replaying both
produced identical decisions, answers, grades and
proposal counts. These untimed replays used low
priority on separate logical CPUs while the repeated
deployment study was running. See `d28al-results.json`,
`d28alcheck-results.json`, `launch/d28algrid.py` and
`launch/d28alcheck.py`. 2026-12-29 Pacific.

## Reuse saves time and matches solves after reinvestment

![Time and behavior when the same learner answers different requests](../reports/learning-value-20261221/two-deployments.png)

**The efficiency criterion passed.** Reusing the
predictor at 200k saved 12.66% CPU and 10.06% elapsed
including training. Even the smallest savings in an
individual order were 11.92% and 9.16%. Deployment
alone saved 16.08% and 15.33%. The 95% intervals for
the change in solves against waiting were
[−0.44, 0.05] overall and [−0.88, 0.20] at 4+.
This allows a small loss.

| Rule at its largest affordable limit | Solved | 4+ steps | Wrong | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Wait, 200k | 74.60% | 59.69% | 19.05% | — | — |
| Always accept, 275k | 74.26% | 59.06% | 19.80% | 4.15% | 2.79% |
| Length, 200k | 74.38% | 59.34% | 19.12% | 8.30% | 5.94% |
| Predict mistakes, 250k | 74.60% | 59.41% | 19.26% | 5.66% | 4.40% |

All affordable limits were the same under the median
and the stricter every-order requirement. At 250k
the predictor matched waiting, a difference of
0.00 points [−0.26, 0.26]. The change was −0.28
[−0.79, 0.21] at 4+. Wrong answers increased by
0.22 [−0.02, 0.46]. The margin over always accepting
was 0.34 [0.07, 0.64] at its affordable limit but
0.27 [−0.05, 0.59] at 300k covering the predictor's
cost. Against length at its covering 225k it was
0.10 [−0.12, 0.32]. No demonstrated solve gain
from learning the stopping decision.

The fit, thresholds and independent checks of
practice and deployment passed. Time repeats
produced identical submissions and work. Some
low-priority, single-threaded replay used separate
logical CPUs during the timing sweep. Nearby
limits occasionally cost less despite more search.
The smaller training set precludes comparing these
scores directly with the earlier learners.
See `d28ai-frozen.json`, `d28ai-results.json`,
`launch/d28aicore.py`, `launch/d28aigrid.py` and
`d28aigrid.log`. 2026-12-29 Pacific.

## Before checking transfer to one full dev deployment

More practice can improve the solver while diluting
the value of cheaper inference. Check both costs on
the previously used traced dev workload. The
[repeated deployment study](#reuse-saves-time-and-matches-solves-after-reinvestment)
passed the efficiency screen. This larger learner
also tests whether its decisions survive a change in
the mix of easy and hard questions.

* Fit on the entire usual mining split. Keep tune
  out of the fit. Use 100k practice with verified
  exits, 96 learned operations and the shared fit.
  Keep the error predictor, length and unconditional
  acceptance exactly as on training sources. Run a
  separate end-only deployment of the same policy.
  No verifier, supplied grade or feedback during
  a deployed search. Recompute decisions from visible
  data and regrade independently. Confirm the same
  model and outcomes across timing orders.
* Primary reference is waiting for the end with
  a 200k limit after the same practice. Compare at
  200k and at the largest affordable limit. Also
  assess the [public learner at the smaller job budget](traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583)
  with 100k practice and 100k deployment, without
  early decisions during either stage. Use fresh
  timings and verify parity with its published
  answers. This secondary comparison is between
  complete procedures. The end-only arm with
  verified practice separates the effect of the
  deployment decision.
* Use warm builds, rotating orders, fresh processes
  and the previous clock accounting. At both budgets
  charge practice, fitting and one deployment, including
  ordinary evaluation. Use the 25k grid from 100k to
  300k, 350k, 400k and double thereafter. Decrease to
  75k, 50k, 25k and halve if necessary. For each
  alternative find the last rung within both median
  clocks, the last also within every timing repeat
  and the first covering both clocks in every repeat.
  Use the stricter affordable point. Check 250k for
  the predictor even if outside the budget. Freeze
  all limits from bills alone before looking at rates.
  Separately give the marginal cost of deployment.
  Pair outcomes by generating program, grouping timing
  repeats. Report wrong answers and 4+.
* Predict at least 8% lower deployment CPU and
  elapsed at 200k with at most 0.50 points lost
  overall and 1.00 on 4+. For an efficiency
  recommendation require at least 5% savings on
  both **whole-job** clocks, cheaper in every order
  and lower paired 95% bounds above those loss limits.
  A solve improvement needs a positive paired lower
  bound within budget and no 4+ loss. Credit learning
  the stopping decision for a solve gain only if
  it also beats waiting, length and accepting all
  at costs covering the learner's chosen job.
  No tuning using dev outcomes or locked test.
  Prefix `d28ao`. 2026-12-29 Pacific.

## The predictor saves deployment time on dev and preserves the same successes

![Affordable limits and outcomes on traced dev](../reports/learning-value-20261221/predicting-dev-exits.png)

At 200k, predicting mistakes and waiting until the
end solved **exactly the same requests**, 67.00%
overall and 42.67% at 4+. Wrong answers fell from
20.50% to 20.33%. The predictor saved 12.08% CPU
and 11.78% elapsed in deployment. With practice
and fitting, savings fell to **6.52% and 4.67%**.
It was cheaper in every order and missed the
5% elapsed requirement. No change to the public
recipe for a single job.

| Traced dev, previously used | Solved | 4+ | Wrong | Total CPU saved | Total elapsed saved |
|---|---:|---:|---:|---:|---:|
| Wait, 200k reference | 67.00% | 42.67% | 20.50% | — | — |
| Predict, 200k | 67.00% | 42.67% | 20.33% | 6.52% | 4.67% |
| Predict, affordable 225k | 67.00% | 42.67% | 20.33% | 2.60% | 1.75% |
| Public, smaller 100k reference | 65.83% | 41.00% | 19.33% | — | — |
| Predict, affordable 125k | 66.33% | 41.67% | 19.67% | 7.56% | 3.88% |

With the larger budget the predictor bought 225k
and still solved the same requests. At the planned
250k check, over budget, it again gave 67.00%,
now with 20.83% wrong. The extra search did not
pay here. Against the length and always-accept
controls at costs covering 225k, solve differences
were +0.17 [0.00, 0.52] and −0.17 [−0.88, 0.53].

In the smaller comparison the public reference
uses selective verification during practice and
waits to the end during both practice and deployment.
The new methods check a provisional answer during
practice and resume on rejection. The predictor's
advantage was **0.50 points [−0.73, 1.78]**, and
0.67 [−1.11, 2.61] at 4+. Wrong increased by 0.33
[−1.03, 1.74]. Waiting after the same new practice
reached 66.17%. The differences from waiting, length
and unconditional acceptance all included zero at
covering cost. The predictor at 150k fit the median
but ran 0.60% over elapsed in one repeat. It also
gave 66.33%, with 20.33% wrong.

Warm builds, fresh processes. All repeated decisions
and work agreed. All grades and threshold decisions
replayed and the public control reproduced the earlier
answers. Untimed analyses occasionally used separate
logical CPUs at low priority. Cost margins below a
percent are fragile. No locked test. See
`d28ao-frozen.json`, `d28ao-results.json`, `d28ao.log`,
`d28aoreport.log`, `launch/d28aocost.py` and
`launch/d28aoreport.py`. 2026-12-29 Pacific.

## Before using the verifier to learn when to stop in the cheaper system

**Will the learner pay for twice the ordinary
deployment and use it well?** [Delaying groups
during verified practice](traced-delaying-families-of-calls.md#early-verification-and-delayed-execution-save-different-work)
almost paid for 200k. The verifier generates
a training example about whether to stop each
time it sees a provisional answer. Fit the
[same predictor](#sharing-the-fit-buys-more-search-by-a-narrow-margin)
alongside the faster PCG price model. Ask it
about provisional answers at deployment. A
mistake prediction lets the search carry on.
There is no verifier at deployment.

* Use the preceding source exclusions and
  charge their measured 100k practice costs.
  Use delayed execution with one verified
  early check during practice. Fit PCG and
  96 learned functions. Only the predictor
  learns from provisional labels. Keep the
  earlier ridge features, regularization and
  70% training threshold. Repeat with length
  at the same training quantile, accepting
  every early answer, and waiting until the
  end without any early check. Keep a cost
  comparison without the practice delays,
  which yielded exactly the same policies.
* Retime the ordinary fit and 100k deployment
  with the original practice. Use the tighter
  of that total and the earlier ordinary bill
  on each clock as the budget. Confirm fit,
  policy, grades and early decisions. Timings
  include the fit, threshold, features,
  deployment and grading, with warm builds,
  rotated order and separate processes.
  Independent regrading excluded.
* Primary prediction for the complete system
  is that 200k fits in every repeat on both
  clocks, gains at least 0.50 solve points
  with a positive lower 95% paired bound and
  no loss on 4+ against ordinary 100k. Require
  this before a frozen dev comparison. Report
  wrong answers. These same training sources
  have informed prior choices, including search
  limits and the stopping rule. This tests
  whether the savings combine. It cannot
  establish a fresh accuracy gain.
* Measure 175k and 200k for each strategy,
  adding 150k, 125k, 100k then halving if
  necessary for a covered cost. Try 225k,
  250k, 275k, 300k then double where the
  medians have yet to cover both reference
  clocks. Freeze affordable limits before
  reading new grades. Use the highest
  consecutive one fitting every repeat and
  also report median choices. Pair by
  generating program. Credit the learned
  stopping rule only for a clear gain over
  each simpler control at covered cost.
  No dev or locked test. Prefix `d28le`.
  2026-12-29 Pacific.

## A learned early exit fits twice the limit and gains three quarters of a point

![Stopping after delaying calls](../reports/learning-value-20261221/learning-to-stop-after-delaying-calls.png)

**The combined system earns a dev comparison.**
At 200k it gained 0.73 solve points [+0.14, +1.35]
over the ordinary 100k job, 1.40 [+0.28, +2.58]
at 4+. Wrong answers also increased by 0.68
[+0.05, +1.35]. It used less CPU and elapsed
in every repeat. We cannot assign the solve
gain to the learned stopping rule alone.

| Excluded sources | Limit | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100k | 75.74% | 61.52% | 17.29% | 0.00% | +0.21% |
| Wait | 200k | 76.42% | 62.92% | 18.07% | +1.08% | +2.34% |
| Prefer short | 200k | 76.38% | 62.64% | 18.07% | −4.01% | −1.86% |
| Accept all | 200k | 76.08% | 61.94% | 18.36% | −9.70% | −6.84% |
| Predict mistakes | 200k | 76.47% | 62.92% | 17.97% | −6.68% | −3.70% |
| Wait | 175k | 76.33% | 62.78% | 18.02% | −3.06% | −1.35% |
| Accept all | 250k | 76.38% | 62.50% | 18.36% | −5.41% | −2.85% |
| Predict mistakes | 225k | 76.57% | 63.20% | 18.07% | −3.80% | −1.29% |

* Times relative to the stricter ordinary
  budget on each clock. At 200k the predictor
  saved 13.64% CPU and 13.16% elapsed during
  deployment versus waiting. A provisional
  answer arrived on 9.21% of requests. The
  policy accepted 65.08% of these, with 73.98%
  correct. After declining an answer the
  solver succeeded 31.82% of the time. At the
  same cap, predicting beats accepting every
  proposal by 0.39 points [+0.10, +0.73].
* Giving each method the highest limit that
  fit every repeat removes much of this
  difference. Predicting gained 0.24 points
  [+0.05, +0.48] over waiting, 0.19 [0.00,
  +0.44] over length and 0.19 [−0.05, +0.48]
  over accepting everything. The latter could
  reach 275k on median times alone, with
  76.38% correct and 18.46% wrong. Delaying
  execution during practice moved the
  predictor's limit from 175k to 225k and
  added 0.29 points [+0.10, +0.54].
* Reused training exclusions. The practice
  bills from the preceding comparison include
  probing. Fresh shared fits, deployments and
  independent regrading. Intervals are paired
  95% by generating source. The choices have
  seen these sources before.
* The first 200k replay matched 98.02%
  of paths and charges across the early
  rules. Its reference used L-BFGS and
  differed in fitted weights. With identical
  PCG prices, each decision path, submission,
  grade and charge matched its independent
  accept or resume branch in 100% of cases.
  This extra replay is an untimed check.

Registration `5e80bdbe`. See `d28le-fits.json`,
`d28le-bills.json`, `d28le-results.json`,
`d28le-replay.json`, `d28le.log`, `d28lever.log`,
`d28lepair.log`, `launch/d28legrid.py`,
`launch/d28lelearn.py`, `launch/d28lefit.py`,
`launch/d28acrule.py`, `launch/d28acentry.py`,
`launch/d28lever.py` and `launch/d28lepair.py`.
2026-12-29 Pacific.

## Before comparing the full stopping procedure on reused traced dev

Which part of a deployable learner pays its
way on an entire job? Use the exact preceding
procedures on full non-tune training and the
previously used traced dev. [The earlier
comparison](#the-predictor-saves-deployment-time-on-dev-and-preserves-the-same-successes)
already measured answers at similar limits with
a different optimizer. Test whether both time
budgets now fit. Do not choose a schedule or
retune a threshold from these grades.

* Fresh practice with probes, delayed groups
  and verified early exits. Compare to the same
  exits with no delays. Check outcomes, prices
  and feedback and audit the proposed types.
  Fit PCG with 96 functions. As above compare
  the learned stopping rule to waiting, accepting
  everything and taking short answers. Use a
  single deployment bill per identical pair of
  models with and without delays. Retime all
  stages, including the public baseline with
  100k ordinary selective practice, PCG and
  100k deployment. Also spend that entire
  budget on fixed expert search with no
  practice or learning. Rotate costs, regrade
  every answer independently and verify the
  decisions using only visible inputs. At
  200k repeat with mandatory continuation
  to verify paths under identical weights.
* Fix 200k for the combined procedure as the
  primary comparison. Expect savings at 100k,
  and a higher solve rate at 200k versus the
  public 100k procedure. Require no increase
  on either median whole-job clock, positive
  lower paired 95% solve bound by generating
  source and no 4+ loss to claim the gain.
  Also report the same test requiring coverage
  on each repeat. Report wrong answers. Credit
  learned stopping separately only if it beats
  each alternative at costs covering the learner.
  For a speed result require at least 5% on
  each clock with no solve loss against waiting
  at the same cap. No locked test.
* For the four stopping policies measure 100k,
  125k, 150k, 175k, 200k, 225k, 250k and where
  needed 275k, 300k then double. For the fixed
  solver use 100k, 200k, 300k, 350k, 400k, 450k,
  500k and 600k then double. For any method with
  no affordable limit try 75k, 50k, 25k then
  halve. Stop when each control covers both
  clocks for ordinary 100k and combined 200k
  on every repeat. Freeze these limits and
  the largest affordable choices from the
  timings alone before comparing grades.
  Check median and every-repeat choices.
  Prefix `d28lf`. 2026-12-29 Pacific.

## Prediction saves time at 200k on dev and misses the smaller budget

![Speed and solves on reused traced dev](../reports/learning-value-20261221/paying-for-early-answers-on-dev.png)

**A speed gain at 200k.** Asking the learned
predictor whether to stop saved 6.73% CPU
and 5.38% elapsed over waiting, including all
practice, fitting, deployment and grading. It
solved exactly the same requests, **67.00%**.
The savings exceeded 5% on each clock in each
repeat. Wrong answers fell from 20.50% to
20.33%. Both use the same learned prices
and functions after verifying early answers
and delaying calls during practice.

**No clear gain over the ordinary learner
at its smaller budget.** The 200k predictor
cost 0.34% more CPU and 1.55% more elapsed
than ordinary 100k. The solve difference
of +1.17 points [0.00, +2.48] also misses
the registered target. At the affordable
175k it gained 0.67 points [−0.52, +1.91]
with 1.00 point more wrong [−0.34, +2.41].
Keep the simpler learner as the reference.

| Traced dev | Limit | Solved | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100k | 65.83% | 41.00% | 19.33% | base | base |
| Wait | 100k | 65.67% | 40.67% | 19.50% | −15.61% | −12.33% |
| Predict mistakes | 100k | 65.67% | 41.00% | 19.33% | −18.12% | −13.81% |
| Accept all | 100k | 65.00% | 40.00% | 20.00% | −20.03% | −15.91% |
| Wait | 200k | 67.00% | 42.67% | 20.50% | +7.58% | +7.33% |
| Prefer short | 200k | 66.83% | 42.33% | 20.50% | +3.11% | +3.35% |
| Accept all | 200k | 66.67% | 42.00% | 20.67% | −3.04% | −1.91% |
| Predict mistakes | 200k | 67.00% | 42.67% | 20.33% | +0.34% | +1.55% |
| Wait | 175k | 66.67% | 42.00% | 20.33% | −0.75% | −0.95% |
| Prefer short | 175k | 66.33% | 41.33% | 20.50% | −3.86% | −3.65% |
| Accept all | 225k | 66.67% | 42.00% | 20.67% | −0.75% | −0.99% |
| Predict mistakes | 175k | 66.50% | 41.67% | 20.33% | −5.07% | −3.96% |
| No learning | 350k | 63.33% | 38.67% | 22.83% | −10.45% | −23.70% |
| No learning | 600k | 63.33% | 38.67% | 23.67% | +39.89% | +18.72% |

* Median changes against ordinary 100k. The
  largest limits fitting both clocks every time
  also fit on median times, with the same choices.
  At those limits the predictor trailed waiting
  by 0.17 points [−0.53, 0.00] and accepting
  everything by 0.17 [−0.89, +0.52]. At
  200k, compared to controls spending at least
  as much on both clocks, the predictor tied
  waiting. The gains over length and accepting
  everything were 0.17 [0.00, +0.52] and
  0.17 [−0.34, +0.80]. No distinct solve
  advantage for learning this decision.
* At 200k the predictor saw a proposal on
  11.50% of requests and stopped on 7.83%
  of all requests. Deployment alone saved
  11.98% CPU and 11.57% elapsed. Removing
  the practice delays with the same fits
  brings the affordable limit down to 150k.
* Compared to spending the ordinary budget
  on hand-priced search without learning,
  175k with learning gained 3.17 points
  [+0.64, +5.78] over 350k. The first fixed
  limit covering both clocks of the 200k
  learner was 600k. Here learning gained
  **3.67 points [+1.24, +6.21]** while saving
  28.27% CPU and 14.47% elapsed. Fixed search
  peaked at 63.50% at 400k in this grid.
  All intervals paired 95% by generating
  program. This dev set and similar limits
  have been used before. No locked test.
* PCG on non-tune training from scratch. All
  repeated fits and recorded decisions agreed.
  At 200k, forcing the predictor to accept
  or resume independently reproduced its
  chosen branches, including costs in attempts.
  Every submission was independently graded.
  The first report compared work against an
  older L-BFGS fit. It had the same answers
  and different charges. A follow-up assumed
  abstentions had a shown grade. Checked all
  fields against the corresponding PCG runs
  and the available grades against L-BFGS.
  These checks changed no solver decisions,
  paid times or preselected limits.
* Registration `593f3ce5`. See `d28lf-frozen.json`,
  `d28lf-results.json`, `d28lf.log`,
  `d28lfreport.log`, `d28lfverify.log`,
  `d28lfchecked.log`, `launch/d28lfcost.py`,
  `launch/d28lfreport.py`, `launch/d28lfverify.py`,
  `launch/d28lfchecked.py`, `launch/d28abentry.py`,
  `launch/d28lcpractice.py` and
  `launch/d28lefit.py`. 2026-12-29 Pacific.

## Before checking a public implementation of the stopping rule

**Can anyone reproduce the speed result with
the ordinary commands?** Implement the early
decision per solve. Allow training labels during
verified practice only. Save the predictor in the
price checkpoint. Include the type probes that
made practice cheaper. Keep these as optional
experiments, leaving the ordinary strategy and
checkpoint format unchanged when disabled.

* Freeze the [preceding comparison](#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget).
  Use full non-tune training and reused traced
  dev only to reproduce it. No change to the
  procedure or thresholds based on accuracy.
  Keep fixed requests, ordering, 100k practice,
  selective verification, PCG and 96 inventions.
  Compare warm builds on the same machine in
  fresh processes and rotate the order. Include
  verification, grading, fitting and the entire
  deployment. Exclude independent regrading.
* At 200k predict errors using practice labels
  versus waiting at the same cap. Both probe
  the base operations and delay groups in
  practice. Require the same solved sets and
  5% savings on both median clocks to reproduce
  the speed result. Report every repeat and
  whether public deployment alone preserves
  the savings. Check 175k against the ordinary
  100k job with the tighter of its historical
  and new budgets. Report 200k there too.
  Keep the earlier solve conclusion even if
  timing noise moves a limit.
* Compare ordinary practice to type probes
  alone at 100k, preserving the same model.
  Report the change in executions as well as
  paid time. Check actual predictions against
  the synthetic panel. Verify prices, functions,
  stopping coefficients, coverage and every
  submitted program, grade and attempt count
  against saved references. Require the same
  answers as in the prototypes. No locked test.
  Prefix `d28lp`. 2026-12-30 Pacific.

## Public commands reproduce the answers and most of the savings

![Practice and deployment using the public solver](../reports/learning-value-20261221/early-stopping-with-the-public-solver.png)

**The larger savings come during deployment.**
At 200k predicting whether to take an early
answer saved 11.00% CPU and 10.73% elapsed
during deployment, keeping exactly the same
**67.00%** solved as waiting. Wrong answers
fell from 20.50% to 20.33%. Including all
practice, fitting and grading, the savings
were 6.31% CPU and 4.20% elapsed. Elapsed
missed the 5% target in every repeat.

| Savings at 200k | Whole CPU | Whole elapsed | Deploy CPU | Deploy elapsed |
|---|---:|---:|---:|---:|
| First | 5.92% | 4.45% | 11.00% | 10.73% |
| Second | 6.79% | 4.87% | 12.72% | 11.75% |
| Third | 5.83% | 3.90% | 11.24% | 9.92% |
| From median times | 6.31% | 4.20% | 11.00% | 10.73% |

**The simpler practice change pays at
100k.** Probing for return types alone saved
10.04% of executions in practice, 13.92%
of practice CPU and 12.41% of practice elapsed.
The fitted prices, learned functions and dev
answers were identical. The whole job saved
8.97% CPU and 6.94% elapsed relative to ordinary
100k here. With verified early exits as well,
practice executions fell 23.22%, CPU 20.29%
and elapsed 18.57%. Practice solves moved
from 69.80% to 70.04%. The inferred types
are guesses that can delay useful operations.

| Change against the tighter 100k budget | Solved | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|
| Ordinary here | 65.83% | 19.33% | +3.30% | +2.13% |
| Probe during practice | 65.83% | 19.33% | −5.96% | −4.95% |
| Wait at 175k | 66.67% | 20.33% | +7.40% | +5.43% |
| Predict at 175k | 66.50% | 20.33% | −0.29% | +0.19% |
| Wait at 200k | 67.00% | 20.50% | +12.97% | +10.14% |
| Predict at 200k | 67.00% | 20.33% | +5.85% | +5.52% |

* Tighter of historical and new ordinary
  100k costs per clock. Relative to the
  corresponding tighter repeat, prediction
  at 175k changed CPU and elapsed by
  −3.56% and −2.38%, +0.27% and +1.10%,
  +0.86% and +1.33%. At 200k the changes
  were +0.17% and +0.50%, +6.44% and +6.47%,
  +6.39% and +5.84%. Neither fits reliably.
  The earlier paired 95% solve differences
  against ordinary 100k still apply, +0.67
  points [−0.52, +1.91] at 175k and +1.17
  [0.00, +2.48] at 200k.
* Used the same dev set and frozen choices.
  Exact matches to the prototype for synthetic
  type predictions, learned parameters, early
  decisions, submitted programs, grades and
  attempt charges. The predictor saw early
  answers on 11.50% of requests at 200k and
  took them on 7.83% of all requests. Practice
  used labels. Deployment saw only shown
  examples. Warm native builds, separate
  processes, rotating order. Independent
  regrading excluded from timing. No locked
  test. The default remains unchanged.
* [Public commands](../docs/GUIDE.md#learn-when-to-accept-an-early-answer)
  in `b2269654`. The command tests first
  exposed a stale mock argument position for
  deadlines. Updated the mock. Lint and the
  active traced tests passed. The optional
  fetched-corpus test skipped in the worktree.
  Checked the actual payload hashes and parent
  separation separately.
* Registration `aa055f00`. In
  `checkpoints/learning-value-20261221/` see
  `d28lp-results.json`, `d28lp.log`,
  `d28lp-cells.log`, `d28lf-frozen.json`,
  `launch/d28lpgrid.py` and `launch/d28lpfit.py`.
  2026-12-30 Pacific.

## Before using a stopping rule on problems the solver invents

When a search can pose smaller questions to
itself, a promising intermediate answer has
two effects. It may save the time for another
call. A mistake can also spoil the entire
assembled program. Can a rule learned by
checking early answers to ordinary requests
carry over to these new calls?

* On training tune use the public one-pass
  fit with verified early exits and type
  probes, PCG, 96 learned functions and
  100k practice. Use its original threshold.
  Keep the unmodified selective practice fit
  and deployment at 100k as a cost reference.
  Compare with the faster practice model at
  100k and 200k deployment. Use it both for
  direct search and for a solver with a
  [10% reserve for list problems](traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain)
  and a [final formula](traced-finding-an-output-transformation.md#public-replay-and-the-cost-of-five-percent-more-search).
  These ingredients were evaluated separately
  on the same benchmarks.
* Wait for ordinary search, take every early
  answer, or predict mistakes as above.
  The primary combination applies the predictor
  separately to the original question and to
  every generated subquestion, with its own
  shown pairs. Include a control that predicts
  on the original and waits on the subquestions.
  A separate replay declines every early
  proposal. Recompute the decisions outside
  search. Verify the full program and the
  shared attempt budget. Check the original
  procedure against the unmodified solver.
* Measure how often the learner gets a choice
  on a subquestion before interpreting that
  contrast. Require different decisions on
  at least 0.5% of all requests for a claim
  about choosing between subanswers. If the
  predictor and waiting inside subquestions
  give identical programs and grades at both
  limits, keep the simpler rule of waiting
  there for the cost comparison.
* Expect more of the gain to come from being
  able to ask the extra question than from
  predicting within it. Advance the combined
  learner to excluded sources if at 200k
  it gains at least a point over the original
  100k fit and improves at 4+, with under two
  points extra wrong, and averages at least
  a quarter point over direct prediction
  across limits. Charge training, inference,
  checking and deployment in a new rotated
  comparison before considering a dev run.
  No dev or locked test here. Prefix
  `d28lx`. 2026-12-30 Pacific.

## More solves from the extra questions alone

![Learning when to accept a subanswer](../reports/learning-value-20261221/using-early-exits-on-subquestions.png)

**Wait on generated subquestions.** Predicting
on every subquestion changed 0.00% of the
submitted programs and grades at both limits
on training tune. The combination of the
reserve for indexed list problems and the
final formula added **1.72 points** over
direct prediction at both limits. The extra
answers warrant a full cost comparison.

| Strategy after verified exits in practice | Solved at 100k | Solved at 200k | 4+ at 200k | Wrong at 200k |
|---|---:|---:|---:|---:|
| Direct, wait | 75.26% | 75.60% | 68.14% | 17.18% |
| Direct, accept every early fit | 74.23% | 74.91% | 67.26% | 17.87% |
| Direct, predict | 75.26% | 75.60% | 68.14% | 17.18% |
| Combined search, wait | 76.98% | 77.32% | 69.03% | 17.87% |
| Combined search, accept every early fit | 76.29% | 76.63% | 68.14% | 18.56% |
| Combined, predict on original request | 76.98% | 77.32% | 69.03% | 17.87% |
| Combined, predict on all questions | 76.98% | 77.32% | 69.03% | 17.87% |

* At 100k the ordinary learner with selective
  practice and no early checks solved 74.91%,
  with 67.26% on 4+ and 17.87% wrong. The
  combined predictor at 200k gained 2.41
  points and 1.77 at 4+, with the same wrong
  rate. These comparisons have no cost claim.
* Among all requests the generated searches
  offered an early answer on 1.03% at 100k
  and 0.69% at 200k. The learner took it on
  0.34% and 0.69% respectively. At 100k this
  missed the 0.5% threshold for making a
  claim about distinct acceptances. At 200k
  the predictor took every early subanswer.
  Work or search records differed from waiting
  inside the subquestions on 4.12% and 3.44%.
  These include checking without taking.
  There is no evidence for a better answer
  from predicting within a subquestion.
* Separate replay declining every early
  proposal tied waiting on solves. Recovered
  the unmodified direct predictor, checked
  the score, tie break, decision and effort
  budget of every recorded search, compared
  initial calls with accepting or declining
  and independently regraded final programs.
  The terminal disconnected during the final
  comparison. The capped service completed
  both audits, the result and its timing
  record with successful exit. No dev or
  locked test.
* Registration `8d01c756`. Under
  `checkpoints/learning-value-20261221/` see
  `d28lx-cells.json`, `d28lx-results.json`,
  `d28lx.log`, `study-d28lx.log`, `d28lx.time`,
  `launch/d28lxentry.py` and
  `launch/d28lxgrid.py`. 2026-12-30 Pacific.

## Before paying for early exits and extra questions

**Do early exits leave room for more useful
questions?** On excluded training sources
measure what the complete learner can afford
after paying for its own practice. Retain
the original prices in practice. The
[experiment changing them as well](traced-learning-while-practising.md#before-learning-what-to-practice-and-when-to-stop-together)
is separate.

* Compare ordinary 100k selective practice
  and 100k deployment against verified early
  exits with type probes during practice,
  96 inventions and PCG, predicting only on
  the original request. Keep 10% joins, a
  10% reserve for indexed questions and
  the final formula. Match the frozen tune
  programs including the subquestion rule.
  Check decisions, held-out sources and
  per-request attempts. Regrade independently.
* Controls with the same faster practice
  are direct prediction without the extra
  questions, and extra questions without
  prediction. The latter omits training the
  stopping rule. Fit all policies from the
  same practice answers and charge the
  appropriate whole job for each.
* Sum over folds then take medians in rotated
  orders, including practice, fitting,
  deployment and grading. For each strategy
  start at 200k. If both clocks fit the ordinary
  100k bill, try 225k, 250k, 300k and further
  increments of 50k to the first miss.
  Otherwise try 175k, 150k, 125k, 100k
  and halve to the first success. Choose the
  largest affordable measured limit before
  scoring. Report also whether each order
  fits. Use a fresh process per cell.
* Advance the combined predictor to reused
  dev if it gains at least one point versus
  the ordinary job with a positive lower 95%
  bound paired by generating source, improves
  at 4+, adds under two points wrong and
  beats direct prediction by at least a
  quarter point. Credit a separate solve gain
  to early prediction only if it also beats
  waiting with a positive paired lower bound.
  Otherwise keep the simpler control as a
  candidate. No dev or locked test in this
  comparison. Prefix `d28mf`.
  2026-12-30 Pacific.

## More questions fit the same budget and improve solves

![Solving with and without extra questions at paid limits](../reports/learning-value-20261221/buying-more-questions-with-early-answers.png)

**Advance the combined solver to reused dev.**
On excluded training sources, adding early
verification in practice, predicting whether
to stop on the original question, and trying
additional questions raised solves from
**75.74% to 77.35%**. The gain was 1.61
points [+0.87, +2.36], rising to 3.37
[+1.86, +4.95] at 4+. Wrong answers increased
1.07 points [+0.35, +1.79].

| Whole procedure | Deployment limit | Solved | 4+ solved | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100k | 75.74% | 61.52% | 17.29% | reference | reference |
| Direct prediction | 225k | 76.57% | 63.20% | 18.07% | −2.46% | −0.30% |
| Extra questions, wait | 150k | 77.11% | 64.33% | 18.27% | −5.88% | −3.66% |
| Extra questions, predict | 225k | 77.35% | 64.89% | 18.36% | −2.86% | −0.44% |

* Extra questions added 0.78 points
  [+0.39, +1.20] versus direct prediction
  and 1.69 [+0.70, +2.77] at 4+. The gain
  versus waiting at its own affordable
  limit was only 0.24 [−0.05, +0.54]. Most
  of the measurable benefit is available
  without the predictor. The simpler waiting
  control gained 1.36 points [+0.64, +2.10]
  over ordinary search, using the same faster
  verified practice as both predictors.
* Combined at 225k saved 0.44%, 0.41% and
  0.79% elapsed in the respective orders.
  At 200k it saved 5.96% CPU and 3.03%
  elapsed on medians for 77.30% solved.
  Direct prediction at 225k exceeded elapsed
  by 0.31% in the first repeat. At 250k
  combined and direct exceeded median elapsed
  by 1.76% and 1.25%. Waiting at 175k
  exceeded it by 0.63%. Small differences
  in timing matter for choosing a limit.
* Costs sum folds then take medians over
  rotated orders. They include practice and
  grading. Verified exclusions, repeated
  estimates, feedback, PCG parameters,
  stopping decisions, effort and grades
  independently. Matched the previous tune
  programs at both limits. Intervals are
  paired by generating source. Wrong answers
  use all requests. No dev or locked test.
* Registration `19495ad4`. In
  `checkpoints/learning-value-20261221/` see
  `d28mf-training.json`, `d28mf-frozen.json`,
  `d28mf-results.json`, `d28mf.log`,
  `d28mfcheck.log`, `launch/d28mfentry.py`,
  `launch/d28mfgrid.py` and
  `launch/d28mfcheck.py`. 2026-12-30 Pacific.

## Before charging the combined learner on reused dev

**Does the extra search survive when deployment
is a larger share of the job?** Freeze the
combined procedure and the controls that
qualified on excluded sources. Practice on
all non-tune training. The tighter historical
comparison matters because the available
compute can change between measurements.

* Compare to ordinary selective 100k practice
  and 100k deployment with PCG and 96 learned
  functions. Retime the ordinary reference
  and use the minimum per clock of this
  budget and the ordinary timings in
  `d28lp` and `d28lf`. Compare medians over
  rotated orders. Also report limits covered
  in every order against the corresponding
  tighter repeat. Show the current budget
  separately.
* Keep the same verified exits, type probes,
  PCG and training labels as on excluded
  sources. Predict only on the original
  question. Include indexed questions with
  10% reserve and a final formula. Compare
  the same procedure waiting instead, and
  predicting with neither extra. Also compare
  using the ordinary model with type probes
  alone in practice and the extra questions
  in deployment, and using the fixed initial
  solver with both extras and no practice.
* Start the learned methods at 150k, the
  fixed at 350k. Measure in 25k increments
  for learned and 50k for fixed, down until
  each fits every order or up to the first
  miss on median costs under both the current
  and tighter budgets. If needed halve below
  50k or double above 500k. Also measure the
  learned methods at 100k and the combined
  procedure at 225k. Choose the largest
  affordable measured limit per procedure
  using timings only. Include practice, fitting,
  deployment and grading. Warm native builds,
  separate processes. Freeze limits before
  comparing answers.
* Predict at least a point more solved against
  ordinary 100k under the tighter median budget,
  a positive lower paired 95% bound by source,
  no loss on 4+ and under two more points
  wrong. Require the same test at limits
  covered in every order for a repeatable
  budget claim. To attribute a separate gain
  to prediction or verified exits require a
  positive lower bound against the corresponding
  simpler control. Report the comparison to
  fixed search. A positive result here concerns
  a reused dev set only. No tuning on grades
  or locked test. Independently regrade, verify
  practice and stopping decisions, source
  separation, prices and effort. Prefix
  `d28mg`. 2026-12-30 Pacific.

## The short job improves from 65.83% to 67.83% on reused dev

![Comparison of the combined procedure and its controls on traced dev](../reports/learning-value-20261221/more-solves-in-a-short-traced-job.png)

**Use the saved practice and search time to try more
questions.** At the tighter ordinary budget the combined
procedure gained **2.00 percentage points** [+0.54, +3.49]
and used **3.00% less CPU and 2.66% less elapsed time**.
For programs of length 4+ the gain was 2.67 points
[+0.63, +5.03]. Wrong answers rose by 1.33 points
[0.00, +2.81] as a fraction of all requests. The
point estimate passed the registered limit. The
interval allows a larger cost in errors.

| How to spend the short budget | Limit | Solved | 4+ solved | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary selective verification | 100k | 65.83% | 41.00% | 19.33% | budget | budget |
| Fixed search with extra questions | 400k | 65.83% | 41.33% | 23.50% | −1.37% | −16.04% |
| Probe types and add questions | 100k | 66.83% | 42.00% | 20.17% | −4.78% | −3.69% |
| Predict and search directly | 175k | 66.50% | 41.67% | 20.33% | −3.39% | −1.86% |
| Extra questions and wait | 150k | 67.67% | 43.67% | 21.00% | −0.61% | ≈ 0.00% |
| Extra questions and predict | 175k | **67.83%** | **43.67%** | 20.67% | −3.00% | −2.66% |

* The last three share practice with type probes
  and verified early answers. At deployment predict
  whether to accept an early answer to the original
  question only. The extra questions try an indexed
  loop with a 10% reserve and a final formula. Against
  direct prediction they add 1.33 points [+0.37, +2.45].
  Relative to waiting the advantage is just 0.17
  [0.00, +0.53]. Relative to probing with extra
  questions it is 1.00 [−0.17, +2.26]. The separate
  solve contributions from prediction and verified
  exits remain uncertain.
* Fixed search with the same extra questions trails
  by 2.00 points [−0.31, +4.32]. The clearer difference
  is that the learner makes 2.83 points fewer mistakes
  [−5.15, −0.51]. Pairing by generating source
  gives the 95% intervals here. Repeated use of dev
  and the choice of research directions are outside
  those intervals.
* Limits were frozen from timings alone. The budget
  takes the smallest ordinary median per clock across
  this run, `d28lf` and `d28lp`. At 175k combined
  also fit each corresponding tighter repeat, saving
  at least 2.11% CPU and 1.33% elapsed. Requiring
  that stronger condition moved waiting to 125k
  (67.33%) and direct search to 150k (66.33%).
  Waiting at 150k missed elapsed by up to 0.34%.
  Combined at 150k solved 67.83% too and missed
  elapsed by 0.03% in one order.
* Keeping the original 100k limit gave 67.00%
  with 16.86% less CPU and 14.00% less elapsed.
  At 175k the combined procedure saved 5.86%
  and 5.21% against the current ordinary run.
  The current budget covered 200k with 67.83%.
  The 225k run reached 68.00% and exceeded
  both budgets.
* Included practice, fitting, deployment and grading
  with cached builds. Verified training labels and
  source separation, prices, decisions, search effort,
  timing sums and repeated rows. Independently replayed
  the grades. No locked test. Registered in `bc7724ca`.
  See `checkpoints/learning-value-20261221/` for
  `d28mg-training.json`, `d28mg-frozen.json`,
  `d28mg-results.json`, `d28mg.log`, `d28mgcheck.log`,
  `launch/d28mggrid.py`, `launch/d28mgcheck.py`,
  `launch/d28mfgrid.py`, `launch/d28mfentry.py` and
  `launch/d28lpgrid.py`. 2026-12-30 Pacific.

## Before reproducing the combined procedure in the public commands

Make prediction on the original question compatible
with indexed search and final formulas. Keep waiting
on every generated question. Keep the default
behavior unchanged.

* Repeat ordinary 100k, combined 175k, waiting 150k
  and direct prediction 175k from fresh practice
  in rotated orders with the same public settings
  as above. Freeze the limits. Expect identical
  practice and fitted parameters, stopping decisions,
  programs, effort and grades. Check against the
  saved rows and replay independently.
* Charge practice, fitting, deployment and grading
  with cached builds. Compare the combined job
  to the simultaneous ordinary reference and the
  tighter historical budget above, reporting both
  median and individual timing coverage. Retain
  the solve result only with exact agreement. A
  timing miss limits the cost claim. No further
  selection on dev. Locked test closed. Prefix
  `d28mj`. 2026-12-30 Pacific.

## Public commands reproduce the combined solver

![Combined solver on two timing references](../reports/learning-value-20261221/reproducing-the-short-job-with-public-commands.png)

**The [public procedure](../docs/GUIDE.md#learn-when-to-accept-an-early-answer)
reproduced 100% of the decisions, programs and
grades.** The simultaneous comparison again
fits both clocks in every repeat. Against the
tighter historical budget the medians fit, with
one 0.04% CPU overrun in an individual repeat.

| Reused dev | Solved | Wrong | CPU vs current | Elapsed vs current | CPU vs history | Elapsed vs history |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary 100k | 65.83% | 19.33% | reference | reference | +3.19% | +0.97% |
| Direct prediction 175k | 66.50% | 20.33% | −4.09% | −2.62% | −1.03% | −1.68% |
| Extra questions, wait 150k | 67.67% | 21.00% | −4.01% | −3.24% | −0.95% | −2.30% |
| Extra questions, predict 175k | **67.83%** | 20.67% | **−4.12%** | **−3.28%** | **−1.06%** | **−2.35%** |

* Fitting and deployment are both fresh. Verified
  identical practice, learned functions, parameters,
  decisions, effort and complete rows apart from
  timings against `d28mg`. Recomputed the fit and
  decisions, checked source separation and
  independently replayed grades. This is a
  reproduction on the same dev questions.
  The paired intervals above still apply.
* At 175k with both extras the smallest savings
  against the simultaneous ordinary job were
  2.41% CPU and 1.72% elapsed. Waiting fit the
  simultaneous budget in every repeat too. Direct
  prediction exceeded it by up to 1.15% CPU and
  1.55% elapsed. Timings include grading and
  assume cached native builds.
* Registration `14fc2a46`, implementation
  `5896fd23`. Limits frozen, locked test closed.
  See `checkpoints/learning-value-20261221/` for
  `d28mj-cells.json`, `d28mj-results.json`,
  `d28mj.log`, `launch/d28mjgrid.py`,
  `launch/d28mggrid.py`, `launch/d28mfcheck.py`,
  `launch/d28lpgrid.py` and `launch/d28lpfit.py`.
  2026-12-30 Pacific.
