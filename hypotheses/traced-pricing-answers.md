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
