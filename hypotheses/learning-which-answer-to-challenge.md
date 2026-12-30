# Which answer should a learner challenge?

## Before choosing a second opinion from the first program

[Detecting suspicious answers](traced-agreement-across-searches.md#selecting-likely-errors-buys-expensive-reviews)
can send a second solver to expensive
problems where it makes the same mistake.
Ask instead **how hard it would be for a
different learner to find the same answer**.
This can use information already in the
first search. It needs no second search
until a challenge has been chosen.

### What is inexpensive to question?

* Use the ordinary solver and the nine changes
  in [the replay study](learning-to-replay-search-decisions.md)
  with their original practice folds. Use 200k
  first. Check 10k and 50k. Consider the
  first solver's ordinary and joined programs,
  including early joins. Leave abstentions,
  affine and indexed answers untouched.
  Score against all requests.
* For each answer p and each possible challenger
  measure the change D(p) in the log bound
  on the number of trees at that program's
  price, challenger minus first. Predict that
  re-finding p would take the old attempts
  plus one, multiplied by exp(D(p)/2) and
  capped at the search limit. The coefficient
  comes from [earlier effort forecasts](traced-predicting-search-changes.md#half-the-predicted-change-in-log-volume-works-better).
  Predict the chance of a useful disagreement
  by max(0, 1 − exp(−D(p)/2)). This heuristic
  treats only a slowdown as grounds for doubt.
* Pick the largest such chance per predicted
  attempt, adding 1% of the limit as a fixed
  overhead to the denominator. Choose at most
  one reviewer per question. Take the same
  priority order across questions, stopping
  at a predicted 5% extra attempts over the
  entire batch. Use the overhead for ranking
  only. Check 10%, 20% and unrestricted
  review. Compare the largest displacement,
  the most changed prices (L1), random ordering
  and cheaper re-finding first. Also compare
  ordering by displacement within the same
  set of reviewers as the primary method.

### Is there enough room to recover?

* Run a selected challenger to termination
  using the recorded search. Switch only if
  it finds a program with fewer attempts.
  Compare switching on every new answer,
  and using the [work estimate](../experiments/traced_fragments/volume.py)
  to compare the two answers at intermediate
  prices. For this last diagnostic add D(p)/4
  to the first log attempts and subtract
  D(q)/4 from the second log attempts, using
  log(1 + attempts). Exclude answers without
  a supported price from this last comparison.
* Freeze choices and the switches before joining
  earlier verified outcomes. Recheck original
  solve rates. Give the perfect choice between
  the first and selected answers as an upper
  bound. Report repairs, regressions, longer
  problems, actual extra executions and attempts,
  and 95% intervals paired by source program.
  Check whether a bigger slowdown predicts
  more disagreements on all eligible pairs.
* Expect better targeting than just choosing the
  most different prices. Require at least 0.5
  percentage points of actual solve gain with
  a positive lower bound, gains at 4+ and a
  lead over the controls for a live comparison.
  Look at selection further only for at least
  one point of possible improvement within
  10% extra executions and attempts. There
  are no time savings assumed from sharing
  a prefix. Deliberately omit costs of the
  extra fits and forecasts for this screen.
  Training exclusions only. No dev, tune or
  locked test. Prefix `d28sg` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Repricing the first answer finds cheaper disagreements

![What could change if a different solver checks a program](../reports/learning-value-20261221/when-to-question-a-solution.png)

**Work on the choice of answer.** At 200k
and the 5% target we could gain up to 1.51
percentage points [0.98, 2.08]. Taking the
earlier success actually gained 0.34 points
[0.05, 0.68], from 77.30% to 77.64%. It lost
0.14 points on 4+. No timed run warranted.
Checking every selected second answer involved
73.65% of questions, even with just 5.75% extra
attempts and 7.28% extra executions. Starting
that many searches might be costly.

| At 5% | Extra attempts | Extra executions | Fix | Spoil | Earlier wins, points | Intermediate prices | Perfect |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10k | 5.98% | 7.44% | 0.05% | 0.00% | +0.05 [0.00, 0.15] | +0.10 | +0.54 |
| 50k | 5.80% | 7.18% | 0.19% | 0.05% | +0.15 [−0.05, 0.38] | −0.10 | +0.63 |
| 200k | 5.75% | 7.28% | 0.44% | 0.10% | +0.34 [0.05, 0.68] | +0.44 | +1.51 |

* The intermediate comparison at 200k
  gained 0.44 points [0.05, 0.83] and
  also lost 0.14 on longer problems. Switching
  on every answer gained 0.19 [−0.54, 0.93].
  Removing the cap on predicted work led to
  70.54% extra executions for only 0.39 points
  using earlier answers. Intervals are paired
  by source at 95%. Rates round independently.
* Across all eligible combinations at 200k,
  when a reviewer was predicted to need more
  than twice the attempts to rediscover the
  original program, it changed the answer
  40.84% of the time. Between half and twice
  it changed 8.60%. The changes in the slow
  group repaired 2.94% and broke 4.67% of that
  group. At 10k and 50k the slow groups changed
  43.84% and 42.90%, also breaking more than
  they fixed.
* At the primary budget the highest ceiling
  among controls was 77.50%. The lowest
  predicted repeat cost also gave the best
  actual gain among them, 0.15 points. None
  of these are equal-time comparisons. Verified
  every earlier solve rate including 4+. The
  first audit asked for a nonexistent label
  for the longer programs. Corrected the key
  and scored the original frozen choices.
* Registration `ef40728c`. See
  `d28sg-plan.json`, `d28sg-frozen.json`,
  `d28sg-results.json`, `launch/d28sggrid.py`,
  `launch/d28sgfix.py` and
  `launch/plot-when-to-question-a-solution.py`.
  Training exclusions, 2026-12-30 Pacific.

## Before asking for a common price

The first search thinks the first answer was
cheap. A challenger may think the second was
cheap. Which looks easiest **to a third policy**?
Try the action frequencies in the very same
practice record, without conditioning on the
current question. These prices already exist
and did not choose either answer.

* Keep the same reviews at 5% and 10% and all
  original models. Keep the first answer whenever
  either path lacks usable prices. Estimate log
  effort for an answer p found under policy i
  in a attempts by log(1 + a) plus half the
  difference in log volume between pricing
  p at the reference and under i. Prefer the
  answer with less predicted effort, keeping
  the first on ties. Primary reference uses
  the learned marginal action frequencies
  and the original rounding, with read price
  three. No reuse of the candidate's own
  question to determine this price.
* Compare to the initial prices of the same
  vocabulary, the first solver's prices,
  the challenger's prices and the mean of
  the log volumes across the whole menu.
  Check using the reference volume alone.
  Try preferring the answer our original
  [stopping model](../experiments/traced_fragments/stopping.py)
  scores as safer, also subtracting its
  predicted risk difference from the log
  advantage. Compare shorter action sequences,
  less actual work and the earlier rules.
  The stopping score uses the same verified
  practice. No new fit. Freeze switches before
  grading and check the shared comparisons.
* Test whether a single challenger suffices.
  With the same rule as above for buying
  reviews, limit eligibility to each policy
  separately. Include all reviews for that
  policy if they already fit. This is a
  diagnostic of simplicity. Always include
  the requests with no paid review in scoring.
* Expect marginal frequencies to help.
  For a live test require at least 0.5
  percentage points at 200k over keeping
  the first answer, a positive lower 95%
  paired bound, a gain at 4+, and at most
  10% extra executions and attempts. Check
  50k and 10k. If any diagnostic passes
  confirm on separate training tune before
  further changes. No dev or test. Prefix
  `d28sh`. 2026-12-30 Pacific.

## The choice improves only on shorter programs

![Comparing the answers by a common price](../reports/learning-value-20261221/comparing-search-answers-at-common-prices.png)

**Stop before a live comparison of these
methods.** Changing to a shared reference
learned from practice frequencies gained
0.39 points [−0.15, 0.93] at 200k, lost
0.14 on 4+ and lost 0.15 overall at 50k.
Averaging over all the policies at 200k
repaired 0.44% of all requests without any
regressions, but it changed no longer solves.
The largest gains arose on short programs.

| All reviewers available at 200k, 5% target | Repair | Spoil | Solve change in points [95%] | 4+ change |
|---|---:|---:|---:|---:|
| Predict using the initial prices | 0.83% | 0.29% | +0.54 [0.10, 1.03] | −0.14 |
| Initial prices alone | 0.78% | 0.19% | +0.58 [0.15, 1.05] | −0.14 |
| Frequency prices alone | 0.97% | 0.49% | +0.49 [−0.10, 1.07] | +0.14 |
| Predicted error | 0.93% | 0.34% | +0.58 [0.10, 1.10] | 0.00 |
| Fewer executions | 0.29% | 0.00% | +0.29 [0.10, 0.54] | 0.00 |
| Fewer actions | 0.44% | 0.19% | +0.24 [−0.15, 0.68] | +0.14 |

* No single reviewer passed either. The model
  that reduced the weight on affordable lessons
  gave 1.12 points of opportunity. At the same
  5% target, choosing its answer by marginal
  action prices alone gained 0.54 points
  [0.05, 1.03] and tied on 4+. The model
  replacing the probabilities of whole groups
  of operations gained 0.39 [0.15, 0.68]
  with initial prices at the 10% target,
  including +0.28 on 4+. These are selected
  diagnostics and the intervals by source
  do not account for selection.
* Checked all earlier selections, shared
  switching decisions, solve rates and
  work. Registration `97134c24`, evidence
  `d28sh-frozen.json`, `d28sh-results.json`,
  `launch/d28shgrid.py`, `launch/d28shscore.py`
  and `launch/plot-comparing-search-answers-at-common-prices.py`.
  Training exclusions only, 2026-12-30 Pacific.

## Before questioning a solution with the learner that found it

Can the same learner generate a useful
counterproposal **without fitting another
model**? The action score combines a frequency
from practice with an adjustment from the
displayed inputs and outputs. If the first
answer relied heavily on that adjustment,
weaken it. If the learner found the first
answer in spite of that adjustment, try
strengthening it. This uses a log probability
contrast as in [contrastive decoding](https://aclanthology.org/2023.acl-long.687/),
applied to a search policy. It makes no
assumption that one strength is always better.

* Use the 100k practice, 200k deployment
  solver on the same training exclusions.
  Freeze the ordinary policy, learned
  vocabulary and first answers. Score the
  same supported paths as before. Reprice
  each at half and at 1.5 times the conditional
  logit adjustment. Normalize and round as
  usual. Prefer the one with the greater
  increase in the log search volume for the
  existing answer. Skip if neither increases
  the estimate. Try zero and double separately
  and as a pair, and the two fixed strengths
  separately. Compare reversing the direction
  and a random direction keeping the primary
  invitations. Break ties toward weaker advice.
* Also try making the decisions in the
  first program directly more expensive,
  inspired by [diverse solutions](https://abnerguzman.com/publications/bygs_eccv12.pdf).
  Charge each used operation an extra
  ceil(4 / number of operations) units,
  excluding reads. Keep relative prices
  elsewhere unchanged. Check the same
  penalty on random operations of matching
  arity. Also try choosing the direction
  from the price of the path alone. Reconcile
  unchanged searches against stored answers.
* Only accept a **strictly earlier** solution.
  Try at most the lesser of 2% of the original
  limit and one attempt fewer than the first
  search. Use forward search on the original
  question. No extra checks on blank submissions.
  Keep the first answer on no reply. Measure 0.5%
  and 5% caps separately. Also check demanding
  a factor of two fewer attempts. Among strictly earlier answers, check also
  preferring fewer executions, lower initial
  price or lower estimated risk from the
  same practice stopping model. Compare work
  and the perfect choice on the same answers.
  No savings assumed for sharing executions.
* Expect the directional choice to beat
  picking one strength. At 2%, seek 0.50
  points over the first answer, a positive
  paired lower bound at 95%, gains for 4+
  and at most 10% extra attempts and executions.
  Confirm any qualifying method on separate
  training tune before timing. Continue with
  a judge only for over a point of headroom.
  Grade independently after freezing switches.
  No dev or test. Prefix `d28si`.
  2026-12-30 Pacific.

## The same learner seldom corrects itself by changing advice

![How much choice survives a short challenge](../reports/learning-value-20261221/challenging-the-first-program.png)

**Keep the original answer.** Predicting whether
to weaken or strengthen the advice at the 2%
limit lowered solves from 77.30% to 77.25%.
The change was −0.05 points [−0.24, 0.10].
Reviewing 87.68% of requests cost 4.88% extra
attempts and 6.86% extra executions. The
challenger beat the deadline on 5.65% and
returned a different program on 2.00%. Even
choosing perfectly offered just 0.05 points.

| At 2% | Solve change in points | Change on 4+ | With lower predicted risk | Perfect |
|---|---:|---:|---:|---:|
| Choose between half and 1.5× | −0.05 | −0.14 | 0.00 | +0.05 |
| Reverse this choice | 0.00 | −0.28 | +0.15 | +0.19 |
| Use the price of the path alone | −0.05 | −0.14 | 0.00 | +0.05 |
| Random direction | +0.10 | +0.14 | +0.10 | +0.19 |
| Choose zero or double | 0.00 | −0.14 | 0.00 | +0.10 |
| Always double | −0.34 | −0.84 | +0.05 | +0.24 |
| Penalize used operations | 0.00 | 0.00 | 0.00 | 0.00 |

* Directly penalizing used operations changed
  the program on 0.68% without changing any
  solve decision. At 0.5% and 5% caps the
  primary rule changed solves by −0.10 and
  −0.05 points respectively. Across all caps
  and controls, even perfect choice never
  gained more than 0.29 points. These limits
  apply to a forward reply that has to arrive
  before the first program. No further judge
  training or timing.
* Verified the unchanged forward prefix on
  eligible paths and regraded all submitted
  programs against independent examples.
  Registration `53957a08`. See
  `d28si-frozen.json`, `d28si-results.json`,
  `launch/d28sigrid.py`, `launch/d28siscore.py`
  and `launch/plot-challenging-the-first-program.py`.
  Training exclusions only, 2026-12-30 Pacific.
