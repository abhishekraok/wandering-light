# Do different search policies agree on the right behavior?

## Before comparing cheap answers, 2026-12-26 Pacific

[Retrying misses](traced-another-policy.md) added very
few answers. A much larger problem is a **wrong early
success**. In the [long deployment](traced-counterexample-teacher.md)
most of the advantage from learning came from choosing
between programs that all fit the shown pairs. A
[supervised selector](traced-behavioural-evidence.md)
using agreement among many fits from the same search
was unreliable. What if each policy gets just one vote?

Use the idea of [minimum Bayes risk selection by execution](https://arxiv.org/abs/2204.11454)
and [grouping generated programs](https://pubmed.ncbi.nlm.nih.gov/36480631/).
The searches are correlated and do not sample a posterior.
Start with a diagnostic that can fail even if we remove
the cost of training the other policies.

* Use only excluded **training** groups and the 50k
  reference jobs of the [shorter schedules](traced-counterexample-teacher.md#before-confirmation-on-excluded-training-sources).
  Each teacher had the same complementary groups available.
  Keep the full corrected student's submission if absent
  or if it came from the terminal join. Otherwise take
  that answer and the ordinary forward hits from the
  brief three-pass schedule, single 100k pass, single
  50k pass and brief schedule without correction.
  Compare the first three of these policies, using all
  seven schedules, and taking the first five or sixteen
  fits from the full student's single chart instead.
  Check parity against the original first submissions
  before using the single-chart trials.
* Each program votes for its answer on each of the same
  eight [fresh inputs](traced-behavioural-evidence.md).
  Use no grade at selection time. Pick the program with
  the most agreements with others, summed over probes.
  Undefined outputs get no matches. Also compare full
  output vectors, exact expanded tokens, one vote per
  distinct program and deferring unless another answer
  has a strict majority across entire vectors. Keep
  first on ties. Include win and loss rates, choices
  that a perfect grader could fix and longer problems.
* Report all forward hits as a generous diagnostic and
  limit extra votes to those already found by 512 or
  4096 forward attempts each. In the limited versions
  check only after the first answer, if it leaves room
  for the **entire** retry and probe allowance under
  the same cap. Charge one attempt per program and probe,
  and estimate the forward work of each unsuccessful
  retry too. We still need real execution and learning
  costs before making any efficiency claim.
* Predict an advantage for diverse searches over the
  first answer and over several alternatives from one
  chart. For a gain of half a point and higher 4+ in
  either limited comparison, or one point in the full
  comparison, try producing the votes with snapshots of
  a single learner, variations in price or previously
  fixed rules. Compare at actual CPU and elapsed with
  the one-answer learner and with allocating the work
  to the first search. Use source-paired intervals and
  require a positive lower 95% bound and a 4+ gain on
  independent fits before dev. No locked test.

Private evidence under `checkpoints/learning-value-20261221/`.

## Voting fixes almost as many mistakes as it introduces

![Who benefits from agreement](../reports/learning-value-20261221/program-votes.png)

**No rule passes.** The first answer scores 75.69% on
excluded training groups. Among the five policies, giving
each alternative up to 4096 forward attempts raises that to
75.74% [change −0.30 to 0.43 points]. On 4+ steps it goes
from 60.96% to 61.24%. This comparison charges an estimated
31.02% more attempts even before paying for the independent
policies. It counts a full retry on misses. A shorter 512
allowance gives 75.79% [−0.15 to 0.38] for 8.01% more attempts.
Removing the limit on forward hits gives 75.50%.

With all policies and 4096 attempts the same rule gains
0.19 points [−0.14, 0.53]. It fixes 0.39% of the workload
and breaks 0.19%. The displayed rates round independently.
The best change among all settings and agreement rules was
also +0.19. When the alternatives come from one search,
the best possible selector could gain 3.99 points using
the larger candidate set. Voting by probe matches **loses**
0.19 points. There is more choice within a search, but
similar programs can repeat the same mistake.

All first submissions, grades and work match the earlier
archive. On the distinct programs needing a comparison the
bounded native probe replayed 99.41% on the shown pairs.
Every remaining mismatch was a refusal. It contributes
no fresh matches. Repeating with a veto on any such
comparison changes scores by at most 0.05 points. See
`launch/{mbr.py,mbrsens.py,behavioral.py}`,
`mbr-{vote,reject}.json`, `vh-proof.json` and
`audit-sfv50f*b50000.json`. This is a selection diagnostic.
No additional live search, dev or locked test.

## How much choice fits in the budget that improved dev?

Before reopening the question of a selector, 2026-12-26
Pacific. The [one-pass learner](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
sometimes gives a wrong answer where the corrected
student would have given none. Could a second search
fix it? Use the corresponding **excluded training sources**
and charge for a complete deployment of the cheapest
alternative on every request. This includes the search
that fails to find an alternative, and any extra fit.

* Keep the primary one-pass 400k answers. Compare fixed
  search and a library-free policy fitted on the same
  practice programs, each at 50k. Include an early stop
  of the same learner at 50k for sensitivity. Use the
  repeated timings where available and the corrected
  learner's 50k job as the ceiling. Check larger recorded
  caps up to 400k and repeat with 200k on the main policy.
  Give the selector perfect knowledge of which alternative
  is right, for free. These are upper bounds for the named
  pairs of policies only.
* Separate repairs of wrong submissions from answering
  previously missed questions. Measure the price of a
  blind switch when both answer differently, the fraction
  of wrong submissions even in play and the accuracy
  among the disagreements that could change the grade
  needed to buy half a point. Compare to keeping the
  first answer and to submitting only on agreement in
  expanded code. Pair by source and check 4+ steps.
  Account for wrong answers and abstentions separately.
* Expect greater scope for repair with the more different
  fixed search. Look for at least a point of affordable
  repairs overall and on 4+, with a source-bootstrap
  lower bound above half a point overall. Require a
  feasible half-point gain at 75% accuracy on decisive
  disagreements before trying a learned choice rule.
  This is a screen, with no access to dev or locked test.
  Data from `sfr50-read.json` and `apc-proof.json` as
  [described earlier](traced-counterexample-teacher.md#one-pass-teaches-more-than-operation-prices).

## Even a good judge would struggle to buy half a point

At 400k, fixed search offers the largest repair menu as
predicted. Even though it proposes different code for
50.94% of the learner's wrong answers, it actually
repairs only 9.43% of them. Trusting it on disagreement
costs 2.48 points net. Submitting only when the two
programs are identical brings mistakes from 18.07% to
6.38% but cuts solves from 77.30% to 36.78%. The rest
are abstentions.

| Main and alternative attempts | Repair ceiling, points [95%] | At 4+ | Would break | Need for +0.50 | CPU used | Elapsed used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 400k + earlier 50k | 0.10 [0.00, 0.25] | 0.14 | 0.63% | impossible | 96.3% | 78.1% |
| 400k + prices 50k | 1.17 [0.73, 1.67] | 0.70 | 3.07% | 84.21% | 98.6% | 90.1% |
| 400k + fixed 50k | 1.70 [1.13, 2.33] | 0.84 | 4.19% | 79.56% | 95.4% | 77.9% |
| 400k + fixed 75k | 1.80 [1.22, 2.44] | 1.26 | 4.24% | 78.44% | 99.0% | 80.4% |
| 200k + prices 200k | 1.75 [1.17, 2.41] | 1.69 | 3.07% | 74.01% | 96.2% | 87.8% |
| 200k + fixed 200k | 2.39 [1.72, 3.10] | 1.97 | 4.09% | 70.88% | 91.5% | 74.3% |

The ceiling counts wrong answers the second policy gets
right. "Would break" counts the opposite. Only these
disagreements change the grade. The required accuracy
is on this subset, holding submissions fixed. Costs are
percentages of the corrected 50k job on the same excluded
training groups. Pay once for the common practice and
separately for the extra fit and a full second deployment.
The earlier-stop comparison pays for a separate run too.
Every job is complete and the prior audits agree. The
first analysis passed Boolean arrays to a subtraction,
fixed by converting to numbers. See
`launch/affordable_choice.py`, `alt-reading.log` and
`alt-headroom.json`.

## Before learning confidence from the original practice

Only shorter main searches pass the screen. Going to
200k costs 0.93 points in the first answer alone. Taking
the 200k fixed answer whenever the learner is silent adds
0.29. Choosing correctly on 75% of decisive disagreements
would add 0.77, barely ahead of 400k and still behind
at 4+. Test a cheap rule before spending any more on
finding alternatives.

1. From the verified 100k practice pass on each complement,
   learn how often a first answer is right. Use logistic
   regression on standardized log work (attempts,
   executions, retained states and joined flag), log
   lengths of the path and emitted code, log counts of
   distinct actions and code tokens, and normalized token
   counts in the emitted code. No family, depth, source
   or examples as features. Optimize summed logistic loss
   plus 16 times squared weights, leaving the intercept
   free. Apply the same model to both answers, trained
   from fixed search alone. Count this as transfer from
   one search method to another.
2. Compare **200k learned and 200k fixed**. Use the
   higher predicted accuracy, main on ties or absence
   of an alternative. Check requiring odds twice or four
   times as high to switch. Compare to shorter code,
   lower effort, always taking the learner when present
   and 400k alone. Also check 200k prices as the other
   policy and 400k with fixed 50k. Predict more reliable
   choices than relative effort alone but doubt a win
   over spending everything on a single search.
3. Report repairs, losses and fresh answers separately.
   Require at least half a point over the 400k answer
   overall with 4+ ahead, a positive source-paired lower
   bound overall and room to pay for the classifier
   before a timed trial. Otherwise stop here. No dev
   or locked test.

## Learning which answer to trust does not pay for splitting the search

![What a second answer buys](../reports/learning-value-20261221/choice-budget.png)

**Keep the single 400k answer.** A predictor of first-fit
reliability learned from the same verified practice gets
61.65% on decisive disagreements at 200k plus 200k. It
repairs 1.90% of the workload and breaks 2.00%. With
the 0.29% gain on missed questions it scores **76.57%
vs 77.30%** [change −1.74 to 0.25 points], with 61.66%
vs 64.04% on 4+. Mistakes rise from 18.07% to 18.36%.
We cannot attribute an improvement to the selector.

* Prefer the answer found in fewer attempts and the
  decisive accuracy goes up to 69.92%. This scores
  77.11% [change −0.68 to 0.29 points], still below
  400k alone. Always taking the learner if present
  gives 76.67%. Preferring shorter emitted code gives
  75.99%. Requiring twice or four times the odds to
  switch gives 76.81% or 76.86%.
* With prices as the second search at 200k the predictor
  scores 76.42%. With 400k plus 50k fixed it scores
  77.01%. The best sensitivity in that group reaches
  77.40% [change 0.00 to 0.25 points] requiring four
  times the odds. No variant meets the bar, even with
  the choice rule itself free. Stop before a live trial.

See `launch/choose_first.py`, `alt-selection.json` and
`launch/plot-choice-budget.py`. Every model fit converged.
Each uses the other training groups only. No dev or
locked test.

## Can the same knowledge reduce errors without giving up the solve gain?

[The shorter curriculum](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
trades extra mistakes for extra solves. If a learner
can recognize when to decline, can it beat the older
one on **both** metrics? This would also tell us whether
there is useful information about correctness left over
after the initial search, without buying more candidates.

* Use the audited excluded training sources from the
  single 100k practice pass with 400k deployment and
  the corrected learner at 50k. The first practice
  search (100k and 50k respectively) already includes
  externally checked answers. Train a separate predictor
  on each history with the same features and objective
  as [above](#before-learning-confidence-from-the-original-practice).
  Try log attempts alone as a simpler competing rule.
  Never use a deployment outcome as a training label.
* Give a correct submission unit value and a decline
  zero. For an error costing half as much, decline
  below predicted odds of 1 to 2. Repeat with equal
  reward and penalty and for double the penalty with
  thresholds of even and 2 to 1 odds. Show the costs
  of errors separately from solve rate. Include
  submission accuracy. Compare with always submitting,
  giving the older learner the same options, and
  with simply terminating earlier (50k, 62.5k, 75k,
  100k and 200k). Pair by source.
* Predict more total value than always submitting for
  equal costs. To improve on the original practical
  choice at half cost require at least half a point
  more solves with a positive paired lower bound and
  fewer mistakes than unfiltered corrected search.
  To recommend a learned decision for net value
  require at least half a point with a positive
  lower bound over both unfiltered search and the
  strongest simple rule at that penalty on the same
  curriculum. These are screens with decision costs
  omitted. Check the cost before making a recommendation.
  Prefix `rk`. No dev or test. 2026-12-26 Pacific.

## Confidence helps when a mistake costs twice the reward

**The predictor cannot keep the solve gain while
eliminating the extra mistakes at half cost.** On
excluded training generators it still gains 1.56
solve points [0.63, 2.54] over the corrected learner
but adds 1.36 points [0.34, 2.37] of errors.

| Search | Error cost | Solve | Wrong | Correct among submissions | Net gain over unfiltered, points |
|---|---:|---:|---:|---:|---:|
| Single pass | Submit all | 77.30% | 18.07% | 81.05% | — |
| Single pass | Half | 77.25% | 17.83% | 81.25% | +0.07 [−0.07, 0.22] |
| Single pass | Equal | 76.04% | 16.03% | 82.59% | +0.78 [−0.05, 1.61] |
| Single pass | Double | 71.75% | 13.25% | 84.41% | +4.09 [1.92, 6.35] |
| Corrected | Submit all | 75.69% | 16.46% | 82.14% | — |
| Corrected | Double | 74.04% | 14.76% | 83.38% | +1.75 [0.45, 3.18] |

At double cost the single pass gains 4.09 points
[1.79, 6.42] over the best earlier stopping limit
(100k). The margin over corrected search with the
same option is 0.73 [−2.36, 3.86]. The rule using
only attempts never declined a fit. It assigned
at least 68.4% predicted correctness. At equal
cost, filtering adds 0.73 points [−1.07, 2.53] over
the corrected learner with its own filter.

Use these as screens. The narrower objective of
maximizing solves gives no credit for declining
a wrong submission. Rechecked audit hashes and
trained only on each solver's own first practice
search. See `launch/trust_filter.py`, `rk-read.log`
and `rk-results.json`. 2026-12-26 Pacific.

## Does the information in a question predict an accidental fit?

An output that repeats is easier to match by accident.
A more expensive program had more chances to do so.
Try two quantities computable without examples from
other requests or a model of the language.

* Start with log attempts and add log of the number
  of distinct permutations of the visible output list.
  This gives the surprise of recovering the original
  order under random assignment. Then also try the
  number of bytes needed to compress the outputs
  after the inputs, relative to the compressed inputs
  alone. Use zlib on JSON with fixed separators. Treat
  both as predictors. Neither is a calibrated test
  under adaptive search. Try both together with
  the original predictors too.
* Use the same logistic objective, folds, search
  limits and penalties as above. The primary contrast
  adds both features to the full predictor at equal
  penalty. Require a gain in net value of one point
  over always submitting and half a point over the
  full predictor, with both lower bounds positive.
  Check the original half-cost solve and error rule.
  Predict the gain is clearest at higher penalties.
  For a simpler replacement require both features
  with log attempts alone to be within half a point
  of full plus both at each penalty. If useful,
  price decisions made on archived answers, including
  the earlier double-cost rule. No dev or test.
  Prefix `ri`. 2026-12-26 Pacific.

## A visible measure of ambiguity improves the decision

**The primary screen passed at equal cost.** With
one 100k practice pass and 400k deployment, adding
the permutation and compression measures raised
net value by 1.02 points [0.10, 1.96] over using the
search trace alone and by 1.80 [0.75, 2.89] over
always submitting. It kept 75.69% solved with 14.66%
wrong. The original corrected learner also solved
75.69%, with 16.46% wrong. The solve difference
interval spans −1.05 to +1.06 points.

At half cost it kept 77.11% solved and 17.15% wrong,
a 1.41-point solve advantage [0.45, 2.40] but still
0.68 more points [−0.34, 1.70] of mistakes than
corrected search. At double cost it gained 6.82
net points [4.00, 9.75] over always submitting.
The simplified rule without information about the
program lost 1.41 [0.48, 2.36] at equal cost and
1.07 [−0.91, 3.12] at double. It cannot replace
the full predictor. Compared with giving corrected
search the same option, the net gain intervals
include zero at all penalties. See
`launch/risk_info.py`, `launch/risk_sweep.py`,
`ri-read.log` and `ri-results.json`.

## Before charging for the decision

* Price the search-only and augmented predictors
  separately in fresh processes, including reading
  search outputs and examples, fitting on the
  learner's first pass, applying to the archived
  deployment and saving decisions. Compute all
  penalties in one model call. Check parity before
  reading evaluation results. Keep this accounting
  separate from a live end-to-end rerun. Repeat
  in rotated orders. Charge median additional total
  CPU and elapsed on top of the original search
  timing for each curriculum.
* Check both against the original corrected budget.
  For the one-pass solver use the next archived
  unfiltered search covering both clocks (800k if
  sufficient) as an alternative use of that time.
  Report the extra time it actually got. Check all
  penalties. For a net value claim at equal or
  double cost require at least half a point over
  the covering control with a paired lower bound
  above zero, still within the original corrected
  budget. Do not change the unpenalized solver.
  No dev or test. Prefix `rj`. 2026-12-26 Pacific.

## A cheap decision pays at equal and higher penalties on training folds

**The one-pass learner and the decision fit within
the older solver's budget.** Even against spending
more on unfiltered search, the augmented decision
gains 1.95 points of net value [0.78, 3.13] when a
wrong answer and a correct answer have opposite
equal values. It gives up 1.90 points of solves
and avoids 3.85 points of mistakes. Use the filter
only if declining an unreliable answer has value.

| Penalty | Solve | Wrong | Net | Unfiltered 800k net | Change in points | 4+ change in net |
|---|---:|---:|---:|---:|---:|---:|
| Half | 77.11% | 17.15% | 68.53% | 68.34% | +0.19 [−0.33, 0.72] | +0.28 |
| Equal | 75.69% | 14.66% | 61.03% | 59.08% | +1.95 [0.78, 3.13] | +4.21 |
| Double | 69.31% | 10.67% | 47.98% | 40.57% | +7.40 [4.49, 10.43] | +13.62 |

* At 400k the augmented procedure added 0.87 CPU
  seconds and 0.94 elapsed across the folds, leaving
  17.60% CPU and 30.86% elapsed below the original
  corrected total. At 800k the one-pass solver
  answered 77.59% correctly and 18.51% incorrectly.
  It got substantial slack. The filtered 400k
  solver used 26.32% less CPU and 24.30% less elapsed.
  Giving the original corrected solver the same
  decision added 0.16% CPU and 0.92% elapsed to
  that original budget.
* With the trace alone the changes over 800k
  were 0.00 [−0.47, 0.46], 0.93 [0.00, 1.88] and
  4.68 [2.40, 7.04] points. The strict lower
  bound requirement holds only at double cost.

Every decision matched the diagnostic when rerun
in a new process without deployment grades as
features. Added timing is from separate processes
on saved outputs. See `launch/trust_paid.py`,
`launch/rjgrid.py`, `accept-prices.log` and
`rj-results.json`. 2026-12-26 Pacific.

## Before applying the frozen decision to archived dev submissions

* Apply the full predictor with both ambiguity
  measures, unchanged, to the archived [short
  budget](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
  on traced dev. The unfiltered results have already
  been reported. Fit only on each corresponding
  learner's first training search. The predictor
  sees the solution of the solver on the shown
  question and the visible examples. It has no
  access to dev grades as features, no calibration
  on dev and no source or ID features.
* Keep 100k practice with 400k deployment for the
  one-pass learner. Compare to its full submissions,
  corrected 50k search with and without the same
  option, and the covering fixed search at 1.25M.
  Apply the same previously frozen thresholds at half,
  equal and double penalty, with equal the primary.
  Record all decisions before comparing grades.
  Add fresh decision costs to the corresponding
  original timing repeats, verify the same decisions
  and original audits, and pair by generating program.
* Predict fewer errors with a solve cost. To
  recommend this decision when errors matter require
  net value up half a point with a positive lower
  bound against both always submitting and the
  unfiltered corrected learner at that penalty,
  while covering both median times. Check the
  corrected learner with the same option before
  preferring one curriculum for this use. Report
  solve, wrong, abstention and accuracy among submitted
  answers. If the primary fails, report the limitation
  and leave the rule fixed. No locked test. Prefix
  `rvd`. 2026-12-26 Pacific.

## A frozen rule avoids errors on dev at a cost in solves

![Correct, wrong and unanswered on traced dev](../reports/learning-value-20261221/deciding-on-dev.png)

**For solve rate, keep the first answer.** If a
mistake costs as much as a solve is worth, recognizing
uncertainty adds 5.17 points [2.56, 7.93] of net
value to the one-pass learner. It gives up 1.33
solve points and avoids 6.50 of mistakes. The
primary recommendation test missed. Against
the unfiltered corrected learner the net gain of
2.50 [−1.52, 6.42] is inconclusive.

| Search and policy | Penalty | Solve | Wrong | No answer | Correct among submitted | Net value |
|---|---|---:|---:|---:|---:|---:|
| One pass, submit all | Equal | 67.50% | 22.33% | 10.17% | 75.14% | 45.17% |
| One pass, decide | Half | 67.33% | 20.17% | 12.50% | 76.95% | 57.25% |
| One pass, decide | Equal | 66.17% | 15.83% | 18.00% | 80.69% | 50.33% |
| One pass, decide | Double | 61.17% | 10.50% | 28.33% | 85.35% | 40.17% |
| Corrected, submit all | Equal | 65.00% | 17.17% | 17.83% | 79.11% | 47.83% |
| Corrected, decide | Equal | 64.33% | 15.33% | 20.33% | 80.75% | 49.00% |
| Fixed 1.25M, submit all | Equal | 64.17% | 24.67% | 11.17% | 72.23% | 39.50% |

Net value is the solve rate less the wrong rate
times the penalty. Compare only rows with the same
penalty. The last column below gives the difference
from the corrected learner trained with its own
acceptance predictor.

| Penalty | Gain over always submitting | Over fixed | Over unfiltered corrected | Over filtered corrected |
|---|---:|---:|---:|---:|
| Half | +0.92 [0.17, 1.72] | +5.42 [2.27, 8.62] | +0.83 [−2.11, 3.86] | +0.67 [−2.27, 3.69] |
| Equal | +5.17 [2.56, 7.93] | +10.83 [6.20, 15.40] | +2.50 [−1.52, 6.42] | +1.33 [−2.71, 5.25] |
| Double | +17.33 [10.53, 24.20] | +25.33 [16.89, 33.70] | +9.50 [2.10, 16.67] | +5.50 [−1.19, 11.96] |

* At half cost the filtered learner still improves
  solves by 2.33 points [0.32, 4.52] over corrected
  search but adds 3.00 [0.35, 5.65] of errors. At
  double cost the net advantage over unfiltered
  corrected search clears the bar. With the same
  option on both sides, no penalty clearly favors
  one training curriculum.
* Fitting and applying the decision added 0.33 CPU
  seconds and 0.35 elapsed to the recorded single
  pass. Total medians still saved 5.27% CPU and
  20.91% elapsed versus unfiltered corrected search,
  26.81% and 14.04% versus fixed. This prices a
  separate decision on the archived searches. The
  original unfiltered results were known in advance.
* The first run stopped before fitting. Its loader
  expected a training row for every ID in the file.
  The full file includes the distinct tuning slice.
  Applied the original mining split when projecting
  examples and used fresh output names. The predictor
  code and thresholds are unchanged. No tuning row
  contributed to a fit. Decisions across repeats,
  original grades and payload hashes all agreed.

See `launch/trust_dev.py`, `launch/rvdgrid2.py`,
`dev-acceptance.log`, `rvd-results.json`,
`rvd0-coarse.fit.log` for the stopped attempt and
`launch/plot-deciding-on-dev.py`. 2026-12-26 Pacific.

## Before seeking a second opinion on an early success

[Returning to unanswered requests](traced-unfinished-requests.md#reusing-executions-pays-for-the-retry)
allows a learner to benefit from other work it did
after a request arrived. Could an early *answer*
also improve? In the absence of external feedback,
a short explanation that a second learner quickly
finds might be evidence that the first overlooked
a regularity. Prior voting compared policies trained
ahead of deployment. Here the first learner is
still acquiring experience.

* Work entirely from the [unrelated training batch](traced-unfinished-requests.md#no-clear-gain-from-delaying-unrelated-work)
  archives. For each original practice request in
  each order and fold compare the original submission
  to the answer given to the same request by the
  solver trained on the **other fold assignment**
  that excluded its generating program. That solver
  can share other training data with the first.
  No program in the comparison is trained on a
  held-out grade. Do not use a result for the
  request as input to its own reviewer.
* Change only answers submitted during the first
  10k. Keep the 25k retry of unanswered requests
  as is. A reviewer that declines leaves the answer
  unchanged. Use the reviewer after ungraded first
  attempts on its own stream, with **10k** search
  on the excluded requests. Primary rule substitutes
  the new program only if found in strictly fewer
  proposals. Compare accepting any second answer,
  requiring at most a quarter as many attempts, and selecting
  the right answer with perfect information. Also
  check 100k reviews and reviewers that learned
  from retries. Include the primary rule restricted
  to first-half arrivals.
* Measure the change in solve and wrong-answer rate
  over the whole batch, changed programs, recoveries
  and regressions, preserving order and source
  pairing. Predict a positive effect on earlier
  answers. Require a half point gain on the whole
  batch with a positive paired lower bound and
  a gain on 4+ before measuring real cost. Treat
  a gain under a point even for a perfect judge
  as evidence against further selection work with
  these policies. Ignore review cost for this
  opportunity screen. No dev or test. Prefix `jos`.
  2026-12-26 Pacific.

## Another learner catches early mistakes

![Recoveries, regressions and two distinguishing examples](../reports/learning-value-20261221/second-opinion.png)

**The opportunity clears the screen.** With the cost
of review left out, accepting only earlier discoveries
raised whole-batch solve from 71.32% to 72.75%, a gain
of **1.43 points [0.86, 2.00]**. Wrong answers fell
by the same amount. The changes by order were +1.15,
+1.32 and +1.80. On 4+ the gain was 1.70 [0.68, 2.75].
No task received a new answer if it was unanswered
before review.

| Second answer accepted | Programs changed | Corrected | Spoiled | Solve change in points |
|---|---:|---:|---:|---:|
| Whenever found | 32.51% | 2.83% | 1.45% | +1.38 [0.69, 2.08] |
| Fewer proposals | 24.37% | 2.25% | 0.83% | +1.43 [0.86, 2.00] |
| At most a quarter as many | 12.78% | 1.31% | 0.25% | +1.06 [0.67, 1.47] |
| Fewer, first half only | 14.48% | 1.56% | 0.48% | +1.09 [0.67, 1.52] |
| Perfect choice | 2.83% | 2.83% | 0% | +2.83 [2.26, 3.43] |

* Every percentage uses the complete batch.
  Changing the program need not change the behavior.
  Another 10k search already sufficed. At 100k
  the faster-answer gain stayed at 1.43 points.
  Allowing the reviewer to learn from its own retries
  too gave +1.74 at 10k and +1.72 at 100k.
* For the illustration, select the shortest combined
  action sequences in each direction from the first
  order and replay both on their actual distinguishing
  examples. A later policy found that putting an
  integer into a list explains an observation just
  as well as decomposing it into digits, and extends
  to negative inputs. On another request the new
  program sorted a list. That works for permutations
  but fails when the original counting program has
  to supply missing elements.
* This used a different learner, trained on other
  requests in the same training collection. Its fit
  excluded the generating program of each reviewed
  answer. Reviews did not affect future learning.
  Sharing some of the rest of the experience is
  possible. No evidence yet for a gain in a single
  self-taught system at the same cost.

Checked held-out routing, model identity and archived
grade files. See `launch/jos.py`, `jos-review.log`,
`jos-results.json`, `launch/joswitness.py`,
`jos-examples.json` and `launch/plot-second-opinion.py`.
2026-12-26 Pacific.

## Before charging a learner for revising its own answers

Does learning from other requests improve the answer
to this one even when the learner also trained on
its original attempt? The concern is self-reinforcement.
Related work studies [iterative refinement](https://arxiv.org/abs/2303.17651),
[when self-correction fails](https://arxiv.org/abs/2310.01798)
and [learning to correct with rewards](https://arxiv.org/abs/2409.12917).
Here the new information is experience acquired while
answering other questions. There are no grading labels
during learning or review.

* Use the [live queue](traced-unfinished-requests.md#before-isolating-what-learning-adds-with-a-live-queue)
  with dynamic worker assignment, the same unrelated
  requests, three orders and folds. Train once on
  ungraded first submissions at 10k. Return pending
  work to its owner with the fitted policy. Retain
  function evaluations across both searches. Use
  25k for unanswered questions. Leave their final
  answers unchanged across review rules. Revisit
  first submissions at **10k** with the same learned
  policy and keep a proposed replacement only if
  found in strictly fewer attempts. No reviews as
  training data. Preserve original and proposed paths
  and verify the unchanged training digest, exported
  arrays and grades.
* Primary reviews first submissions in the first
  **half** of arrivals. This captured most of the
  improvement with another reviewer. Also test all
  arrivals. Compare to the same run without reviews.
  Report changed programs, new mistakes and recoveries,
  4+, CPU, elapsed and peak memory. Report the effect
  of using another learner descriptively. It never
  saw the problem but it saw different other problems
  as well.
* Require a half point gain and a positive paired
  95% lower bound over no review with 4+ ahead before
  extending controls. For the same-cost test give
  the cheaper retry without reviews a higher retry
  limit and also compare to the original and dynamic
  one-pass solvers. Give each control 25k, 27.5k,
  30k, 35k, 40k, 50k, 65k, 80k, 100k then doubling
  until **both** median clocks cover. Count the full
  job including training and final model export. Check
  the next step for margins below 1%. Require the
  same solve thresholds and a gain in solves minus
  errors over each covering control. Pair on generating
  programs across folds and orders as before.
* Predict the early rule will beat the unrevised
  retry on both solves and errors. If only the
  other learner passes the first test, consider
  separate teachers before trying more review rules.
  All training requests, no dev or test. Prefix
  `jrr`. 2026-12-26 Pacific.

## The learner can also correct its own earlier answers

![Review versus one pass or a longer retry](../reports/learning-value-20261221/reconsidering-answers.png)

**Review is useful when errors matter.** At matched
cost it adds 0.38 points on solves for the first half
and 0.37 for the full queue over spending more on
unanswered questions. Both miss the registered 0.50
point threshold. Subtract wrong answers from solves
and the gains are **1.39 [0.91, 1.90]** and **1.86
[1.25, 2.50]**. The same learner has seen its own
earlier answers. No correctness feedback, new examples
or separate teacher.

| What to do after first attempts at 10k | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Retry declines at 25k | 71.32% | 53.16% | 16.58% | 49.97 | 12.27 |
| Also review early answers | 71.98% | 54.04% | 15.92% | 52.99 | 12.83 |
| Also review all answers | 72.19% | 54.41% | 15.70% | 55.36 | 13.09 |
| Retry declines at 30k | 71.59% | 53.50% | 16.93% | 55.01 | 13.23 |
| Retry declines at 35k | 71.82% | 53.94% | 17.19% | 57.31 | 13.79 |
| One dynamic pass at 27.5k | 70.34% | 51.26% | 16.12% | 57.67 | 13.02 |
| One dynamic pass at 30k | 70.57% | 51.87% | 16.30% | 60.15 | 13.40 |

* Review first answers at the original 10k. Keep the
  new program only if found sooner. Across all arrivals,
  reviewing early answers changed 15.47% of programs,
  recovered 0.74% and spoiled 0.08%. The gain over no
  review is 0.66 points [0.44, 0.89]. Across the full
  queue, 26.67% changed, 0.97% recovered and 0.10%
  spoiled for +0.87 [0.61, 1.15]. The other learner's
  +1.43 above had different experience and its cost
  was excluded. These are different information sets.
* With extra retries covering both median clocks the
  paired solve intervals are [0.12, 0.65] and [0.03,
  0.71]. The early rule saves 3.66% CPU and 2.98%
  elapsed. Reviewing all saves 3.42% and 5.04%.
  Relative to no review at 25k, median peak memory
  goes from 618 MiB to 844 and 1,047 MiB respectively.
  Open requests hold their evaluations until review.
* Against a single dynamic pass early review gains
  1.64 points [1.06, 2.22] and full review gains
  1.62 [1.06, 2.19]. Against original workers the
  gains are 2.13 [1.56, 2.71] at 25k and 1.86 [1.28,
  2.45] at 27.5k. The first margin is only 0.13%
  elapsed. At the next step early review still gains
  1.64 [1.06, 2.22].

One practice request per generator. Training only.
The fit is identical across reviews, including final
model arrays. All selected submissions replayed. See
`launch/review_work.py`, `launch/jrentry.py`,
`launch/jrgrid.py`, `launch/jrcheck.py`,
`jrr-early-results.json`, `jrr-extend-paid.json`,
`jrr-extend-results.json`, `learning-to-revise.log` and
`launch/plot-reconsidering-answers.py`. 2026-12-26 Pacific.

## Before measuring accidental fits with the rest of the search

**Can a learner predict which apparent solutions
are coincidences by looking at the other results
it already computed?** The earlier confidence rule
measured how many ways outputs could be paired
with inputs. Here estimate which pairings are
plausible under the actual search. Related to
[permuting class labels](https://www.jmlr.org/papers/v11/ojala10a.html).
The search order depends on the real target
and input examples need not be exchangeable.
Use these observations as features only. There
is no significance or error control guarantee.

* Reproduce [the combined solver](traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves)
  on excluded training sources with the same
  practice at 100k and deployment at 225k.
  After direct search, use complete results
  retained in the chart. For each input,
  measure how often results match its answer
  and the other answers. Count exact matches
  after swapping two distinct targets, matches
  except for one example and the closest
  incomplete match. Use no new VM calls to
  make these observations. Verify identical
  search effort, decisions and programs
  against `d28mf`. Use its independent
  regrade. Check counts with a separate
  implementation on short searches.
* Fit the [earlier logistic rule](#a-visible-measure-of-ambiguity-improves-the-decision)
  to graded practice submissions for each fold.
  Compare the log of attempts, the program and
  work features with permutation count and
  compressed size, then add the chart measures.
  Include marginal matches alone and near
  matches alone as diagnostics. No grade from
  the evaluated source enters training.
* On all submissions report Brier score, ranking
  of correct over incorrect and log loss.
  Among all requests measure solves, errors
  and the gain when a mistake costs as much as
  a solve. Also check double and half penalties
  and the error rate in the riskiest 10% of
  submissions. Resample by generating program.
  Advance with at least 1% less mean squared
  error or half a point higher net value at
  equal penalty than the complete earlier rule,
  requiring a positive lower paired 95% bound
  on that contrast.
* A reliability gain needs a separate use that
  actually improves solves, for instance by
  assigning further search to likely mistakes.
  An abstention earns no credit for solving.
  This is a diagnostic, with time excluded.
  No dev or test. Prefix `d28ml`. 2026-12-30
  Pacific.

## Near matches predict mistakes on new problems

![How much search observations add to confidence](../reports/learning-value-20261221/what-the-search-knows-about-mistakes.png)

**A different result that fits all but one
example is a warning.** The original search
already had such a result for **36.34%** of
wrong submissions but only **7.62%** of correct
ones. The error rate given a near match was
53.10%. Fitting a swapped pair of outputs was
even more suspicious at 75.00% wrong but
occurred on just 0.81% of submissions.

| Evidence used | Squared error | Log loss¹ | Ranking² | Error in riskiest 10% |
|---|---:|---:|---:|---:|
| Attempts | 14.90% | 68.20% | 63.22% | 44.39% |
| Work and program | 14.05% | 64.49% | 70.48% | 49.49% |
| Add visible ambiguity | 13.02% | 60.47% | 75.22% | 58.16% |
| Also individual matches | 12.79% | 59.62% | 76.05% | 57.65% |
| Also near matches | 12.41% | 58.43% | 76.73% | 63.27% |
| All observations | 12.54% | 58.98% | 76.58% | 63.78% |

¹ Relative to always predicting 50%. ² Probability
that a correct answer outranks an incorrect one,
splitting ties. The last three rows all use the
visible ambiguity features. Individual matches
compare each example's output against every
retained column. The near match features include
swaps and the histogram of partial agreements.

* All observations reduced squared probability
  error by **3.71%** [0.17%, 7.11%] over the
  earlier predictor including visible ambiguity.
  Near matches alone reduced it 4.71% [1.49%,
  7.82%]. Paired 95% intervals resample generating
  sources. The reliability comparison passed.
* Submitting every program solved 77.35%, with
  18.36% wrong. Declining below even odds with
  all observations solved 73.70% with 11.93%
  wrong. Using visible ambiguity without chart
  data solved 75.89% with 15.25% wrong. Net
  value gained 1.12 points [−0.10, +2.37] at
  equal penalty, 2.78 [+0.96, +4.66] at double
  penalty and 0.12 [−0.57, +0.80] at half.
  The next question is how to correct mistakes
  while retaining solves.
* Measured the retained results after direct
  search. Lazy evaluation omits many possible
  competitors and the learned search is allowed
  to depend on the real target. The counts use
  comparisons of existing value IDs. Replayed
  the combined procedure on excluded training
  sources and verified 100% agreement in actions,
  effort, labels and decisions against the audited
  rows. Recomputed observations from raw columns
  for short charts. No timing claim, dev or test.
* Registration `dc21eafd`. See
  `checkpoints/learning-value-20261221/` for
  `d28ml-cells.json`, `d28ml-results.json`,
  `d28ml.log`, `d28mlscore.log`,
  `launch/d28mlcreate.py`, `launch/d28mlentry.py`,
  `launch/d28mlgrid.py`, `launch/d28mlscore.py`
  and `launch/risk_info.py`. 2026-12-30 Pacific.

## Before asking for a different solution when a near match exists

Can better confidence buy **corrections**? Test
the opportunity using the available answers
before building another search. Restrict review
to requests that already have an answer.

* Route the riskiest 10% of submissions within
  each fold to the original fixed solver at
  100k. Use the predictor with all observations
  above, splitting ties by a hash of shown pairs.
  Use no grades or source information for
  ordering. Compare ranking by the earlier
  predictor, the near match features, attempts,
  random order with seed 933737 and all requests.
* Try a challenger only if it found a program
  and accepts its own answer with higher
  probability than the original solver accepts
  its answer. For a symmetric comparison apply
  the same earlier predictor to both programs
  once requests have been selected. Also check
  requiring ten points more confidence, using
  the new prediction for the first answer,
  taking the earlier program by attempts,
  taking any second fit and perfect choice.
* Compare to the [corrected solver at 100k](traced-where-search-can-help.md#errors-arrive-early-and-blanks-cost-the-most-per-request)
  and direct learned search at 400k on the same
  excluded sources. Repeat at 5% and 20%.
  Give only the original fixed solver the
  benefit of free training. Count its full
  review attempts and check time inside search
  separately. The other answers are for
  diagnosing available repairs.
* Require at least 0.25 points more solved at
  positive paired lower bound and no loss at
  4+ within 10% extra attempts before a live
  comparison. If perfect choice adds half a
  point there, look at why the choice fails.
  Otherwise turn to learning during practice.
  No dev or test. Prefix `d28mm`.
  2026-12-30 Pacific.

## Selecting likely errors buys expensive reviews

![Which mistakes are affordable to review](../reports/learning-value-20261221/mistakes-are-expensive-to-revisit.png)

**Keep the first answer at this budget.** Sending
the riskiest 10% of submissions to the original
solver found a group with 60.71% errors. Replacing
a program when the same confidence rule liked the
challenger better raised solves from 77.35% to
77.50%, +0.15 points [−0.24, +0.54]. Review alone
cost **23.80% more attempts** and 18.24% more
search CPU. The limit was 10% extra attempts.

| Which 10% go to the original solver | Error there | Repaired | Spoiled | Extra attempts |
|---|---:|---:|---:|---:|
| Random | 23.47% | 0.29% | 0.19% | 9.90% |
| Most attempts | 49.49% | 0.54% | 0.24% | 31.16% |
| Earlier confidence rule | 58.67% | 0.49% | 0.54% | 22.46% |
| Also near matches | 63.27% | 0.49% | 0.34% | 22.84% |
| All observations | 60.71% | 0.49% | 0.34% | 23.80% |

* Repairs and regressions use all requests.
  At the primary routing choice, taking the
  earlier answer by attempts gained 0.34
  points [+0.10, +0.64]. Perfect choice
  gained 0.54. Both still require the costly
  second search. Reviewing only 5% with all
  observations took 13.92% extra attempts
  for at most 0.34 points. At 20% the cost
  rose to 35.26% more attempts.
* Among choices costing up to 10% extra attempts,
  perfect choice reached at most +0.44 points.
  The 10% random draw with a separately trained,
  corrected solver gained 0.29 points [+0.10,
  +0.54] for 5.46% more attempts. The interval
  conditions on that draw. Reviewing **all**
  submissions with the same decision gained
  0.44 points. Independent 10% sampling thus
  buys about 0.04 points in expectation. This
  control also omits the corrected model's
  additional practice. Skip live review.
* Confirmed identical confidence estimates and
  checked the alternatives against the earlier
  independent grades on excluded training
  sources. Intervals are paired 95% by source.
  The first audit expected a shown result on
  unanswered requests and stopped. Accepted
  the absent field only where the independent
  result was also missing. No dev or test.
  Registration `b8b7111b`. See
  `checkpoints/learning-value-20261221/` for
  `d28mm-results.json`, `d28mm.log`,
  `d28mmchecked.log`, `launch/d28mmgrid.py`,
  `launch/d28mmchecked.py`, `launch/d28mlscore.py`
  and `launch/d28ffgrid.py`. 2026-12-30 Pacific.

## Before letting an ungraded learner ignore doubtful lessons

A rival fitting all but one displayed example
is often a warning. Can this substitute for
external feedback during practice? Earlier
[checks by withholding examples](traced-counterexample-teacher.md#the-filter-works-on-training-examples)
also filtered out errors, with a cost in
examples available to search.

* On the same training folds use ordinary
  fixed practice at 100k. Omit early exits.
  Use the entire visible question to collect
  the program and competitors. Freeze the
  information for the learner before checking
  which programs were correct. Keep a
  submission only when no other retained
  result matched all but one example.
  Compare to keeping every submission,
  discarding a random set of equal size
  (seeds 31637, 44771 and 67933) and
  discarding the most expensive by attempts
  until the same share remains. Use earlier
  submissions first in ties. Include actual
  verification as a reference.
* Use the same PCG fit, 96 learned functions
  and direct 100k deployment as the ordinary
  learner. Keep all graded rows out of the
  ungraded fit. Check equivalent original
  search, retained lesson quality, exact
  reproduction of the verified learner,
  model contents and grades. Measure later
  action log loss on verified paths in the
  original vocabulary under base-only fits
  to isolate a change in supervision.
* Predict more accurate lessons and a better
  fit than random selection. Require a gain
  of half a point over keeping all submissions
  at a positive paired lower 95% bound by
  generating source, no loss on 4+ and no
  increase in wrong answers to try timing the
  whole procedure. Require a lead on solves
  over both selection controls. This is an
  excluded-source screen. Time is outside
  the comparison. No dev or test. Prefix
  `d28mn`. 2026-12-30 Pacific.

## Cleaner practice lessons lose useful experience

![Learning from filtered practice submissions](../reports/learning-value-20261221/selecting-practice-without-grades.png)

**Keep the submissions when grades are
unavailable.** Dropping programs with a rival
that fit all but one example raised lesson
accuracy from 79.17% to 84.19%. It removed
8.23% of the correct lessons. The learner
solved 74.57% versus 75.21% from keeping
everything, −0.63 points [−1.38, +0.10].
There is no case for paying to time it.

| Which programs to keep | Kept | Correct among kept | Solved | 4+ solved | Wrong |
|---|---:|---:|---:|---:|---:|
| All submissions | 100.00% | 79.17% | 75.21% | 59.97% | 18.51% |
| No near match | 86.30% | 84.19% | 74.57% | 58.57% | 18.66% |
| Cheapest | 86.30% | 82.39% | 74.77% | 59.13% | 18.36% |
| Random | 86.30% | 79.15% | 75.22% | 60.25% | 18.25% |
| Verified | 79.17% | 100.00% | 75.74% | 61.52% | 17.29% |

* On 4+ tasks the change was −1.40 points
  [−3.04, +0.14] against all submissions
  and −1.69 [−3.23, −0.22] against random
  selection. Wrong answers rose by 0.15
  points [−0.59, +0.89] against keeping
  everything. Intervals are paired 95% by
  generating source, with the random draws
  averaged before resampling.
* The action log loss on other verified
  solutions increased 1.00% versus 1.13%
  with random selection and 3.49% with
  the cheapest. Verification also raised
  loss by 1.52%, yet solved the most.
  This readout concerns the primitive fit.
  Search can use invented functions, and
  other successful paths can exist.
* Used visible examples alone for the new
  search and froze all selections before
  consulting practice grades. Reproduced
  the original programs, the verified fit
  and its deployments. Independently
  regraded every condition. Excluded
  training sources, 100k per search,
  no timing, dev or locked test.
  Registration `5a852c2b`. See
  `checkpoints/learning-value-20261221/` for
  `d28mn-ungraded.json`, `d28mn-results.json`,
  `d28mnteach.log`, `d28mn.log`,
  `launch/d28mnteach.py`, `launch/d28mngrid.py`,
  `launch/d28mncell.sh`, `launch/d28mlentry.py`
  and `launch/d28mlcreate.py`. 2026-12-30 Pacific.

## Before buying grades for the ambiguous lessons

The benefit of [learning from a mistake](traced-learning-from-mistakes.md#rejected-programs-still-teach-useful-operations)
in isolation can disappear in a large collection
of correct demonstrations. Which of the omitted
programs explain the change above?

* Use the same frozen selections and the same
  fits and deployment. Keep unambiguous lessons.
  Add back the **correct** ambiguous programs
  only. This learner pays to check 13.70% of
  submissions. Compare to paying for the same
  share chosen randomly or by highest attempts
  using the already frozen decisions. One
  check returns the correctness of the submitted
  program. No correction, extra examples or
  retry. The other submissions retain full
  weight. No other grades in those fits.
* Also add back only the errors among ambiguous
  programs. This diagnostic separates the
  effect of retaining correct lessons from
  that of retaining mistakes. Measure both
  marginal changes with the other group
  included and excluded. Compare loss on
  verified actions and count the share of
  occurrences and distinct actions lost in
  each group. Reuse the full, filtered and
  verified results above. Check original
  decisions and independent grading.
* Predict restoring the correct lessons buys
  more solves than restoring mistakes. Credit
  the choice of what to verify only if it
  gains half a point over all submissions,
  with a positive paired 95% lower bound,
  no loss on 4+, no increase in wrong answers
  and a lead over both equal budget controls.
  Report the wrong answers separately. Price
  in checks only. Training exclusions as before,
  no dev or test. Prefix `d28mp`.
  2026-12-30 Pacific.

## Checking just the doubtful lessons fails to improve learning

![Which lessons deserve a grade](../reports/learning-value-20261221/choosing-which-lessons-to-verify.png)

**A better hit rate on mistakes did not
make a better student.** Checking only the
13.70% with a near match increased lesson
accuracy from 79.17% to 85.30%. Solve rate
changed by −0.15 points [−0.77, +0.45]
against no checks. This rule also trailed
random selection by 0.29 points [−0.82,
+0.21]. Keep learning from all submissions
when feedback is scarce.

| Practice decision | Checked | Solved | 4+ solved | Wrong | Action loss change |
|---|---:|---:|---:|---:|---:|
| Drop doubtful lessons | 0.00% | 74.57% | 58.57% | 18.66% | +1.00% |
| Restore only their mistakes | 13.70% | 75.06% | 59.13% | 18.51% | +0.59% |
| Restore only their successes | 13.70% | 75.06% | 60.11% | 18.46% | +0.20% |
| Keep everything | 0.00% | 75.21% | 59.97% | 18.51% | 0.00% |
| Verify most expensive | 13.70% | 75.16% | 60.53% | 18.17% | +0.24% |
| Verify random | 13.70% | 75.35% | 60.30% | 18.23% | +0.03% |
| Verify all | 100.00% | 75.74% | 61.52% | 17.29% | +1.52% |

* Holding all other lessons fixed, adding
  back successes alone gained 0.49 points
  [−0.20, +1.20]. Mistakes alone gained
  0.49 [−0.20, +1.18]. Given the mistakes,
  successes added 0.15 [−0.49, +0.78].
  Given the successes, mistakes added 0.15
  [−0.45, +0.77]. The groups may still
  differ on 4+ where successes led by 0.98
  points [−0.57, +2.59].
* The omitted successes carried 7.46% of
  primitive action occurrences and touched
  39.56% of the used vocabulary. Mistakes
  carried 10.80% and touched 54.30%.
  Each group alone contained 1.72% of
  action types absent elsewhere. Copying
  operands is excluded. Action loss is
  relative log loss on verified paths
  in the original language, before mining
  inventions.
* With a grade for every submission, wrong
  answers fell by 1.22 points [−2.11, −0.34]
  relative to keeping all. The solve gain
  was uncertain at 0.54 [−0.34, +1.41].
  Intervals pair by generating source. The
  same frozen practice choices and 100k
  deployments as above passed independent
  verification. This prices feedback only.
  No dev, locked test or timing claim.
  Registration `d060acaf`. See
  `checkpoints/learning-value-20261221/` for
  `d28mn-ungraded.json`, `d28mn-results.json`,
  `d28mp-results.json`, `d28mp.log`,
  `launch/d28mpgrid.py` and
  `launch/d28mncell.sh`. 2026-12-30 Pacific.
