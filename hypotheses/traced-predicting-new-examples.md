# Can a learner predict a useful counterexample to its own solution?

## Before transforming examples, 2026-12-25 Pacific

Many apparent solutions fail away from the shown examples.
A [training teacher](traced-counterexample-teacher.md) can
ask for a real counterexample. [Ranking answers by their
behavior](traced-behavioural-evidence.md) did not pay for itself.
Try changing the constraints of the search instead. An extra
example can distinguish otherwise identical intermediate results
before two programs have been constructed.

Learn what usually happens to an output if an input is transformed.
For instance, reordering an input may preserve an aggregate or
induce the same reordering of the output. The idea builds on
[augmented examples](https://glassmanlab.seas.harvard.edu/papers/ips_augex_uist20.pdf)
and [discovery of metamorphic relations](https://arxiv.org/abs/2312.15302).
The learner here gets no advice on which relations hold on new tasks.
The new pair is a conjecture and may violate a precondition.

* Begin with elementary transformations of numbers and sequences.
  Include simultaneous and single-argument changes, permutations,
  simple arithmetic and the possibility of unchanged output.
  Select candidate questions using only shown pairs, discarding known
  inputs and contradictions. Run **verified training solutions**
  on these hypothetical inputs to get noisy labels for when each
  relation holds. Record undefined outputs separately. Use the
  ordinary corrected student, training-fold models and 50k first
  fits, without test-time access to grading, descriptions, sources,
  or the generator. The trajectory archive is the only supervision
  for the predictor.
* Try empirical frequencies, conditional nearest-neighbor averages,
  regularized logistic or tree predictors. Condition on the displayed
  examples and the transformation. Check input-only invariance, joint
  transformations, unconditional frequencies and a random control
  at similar rejection rates. First screen on tune. For each request
  use the highest-confidence eligible contradiction, varying the
  threshold. Reserve a control with the original fit alone.
* Predict that we can challenge a wrong answer on at least 1.5%
  of all requests while challenging a correct one on at most
  0.5%. This optimistic screen measures how much could be gained
  before paying for a replacement. Require this on tune or a positive
  net difference of at least 1.5 points with 4+ also improving.
  Use paired intervals grouped by generating program in confirmation
  with all supervision outside the held-out training fold.
  Also measure the rate at which known training corrections pass
  the predicted example, using excluded sources. Never use a target
  on these new inputs to pick an answer on unseen requests.
* Only if there is room, rerun the solver with the new constraint
  debited from the original allowance. Keep the original answer
  if no alternative is found. Include inference, probes, restarts,
  training and verification in the time comparison and compare to
  ordinary search with sufficient additional budget to cover both
  CPU and elapsed time. Require at least one point on tune and a
  positive 95% interval on excluded groups to merit a frozen dev test.
  No locked test.

Pilot artifacts belong under `checkpoints/learning-value-20261221/`
in the main checkout.

## The predicted constraints reject good solutions, 2026-12-25 Pacific

**Stop before paying for another search.** We checked the first
answer of the corrected student at 50k on tune. The rates below
are percentages of all requests. They assume every challenged
wrong answer could be fixed. No learner passed the screen.

| Predictor at 90% confidence | Wrong answer challenged | Correct answer challenged |
|---|---:|---:|
| Boosted trees, undefined treated as failures | 0.34% | 1.03% |
| Boosted trees, undefined omitted | 0.34% | 0.69% |
| Nearest neighbors | 1.37% | 4.12% |

With a stricter 92.5% cutoff and undefined outcomes omitted,
a predicted invariant could challenge 0.34% wrong at 0.00%
correct, with no opportunity on longer references. The screen
also tried frequencies, regularized logistic regression,
simultaneous transformations and predicted output changes.
Risk was already too high before testing replacements, so the
later controls and excluded-group confirmation remain unrun.
The teacher can answer a hypothetical question outside the
intended domain. A future learner would need better evidence
about which transformations preserve the problem.

See `launch/{relationdata.py,veto.py}`, `relt-{train,hold}.npz`,
`ittb50-hand.rows.jsonl` and `rqt.{json,log}`.

## Before predicting which of two outputs is more plausible

A searcher can find different rules that agree
on every shown example. Can a direct predictor
help it choose when the rules disagree elsewhere?
[Combining induction and transduction](https://arxiv.org/abs/2411.02272)
and [executing programs on new tests](https://arxiv.org/abs/2207.10397)
motivate this question. The earlier trial
[imposed extra constraints](#the-predicted-constraints-reject-good-solutions-2026-12-25-pacific).
Here the predictor compares **two answers to the
same new input**. It cannot veto either program.
The first test is deliberately easier than deployment.

* Use only the mining portion of traced training.
  Reuse the 100k verified practice runs and their
  exclusions by source. An incorrect program may
  fit the shown pairs but answer another training
  input incorrectly. On its first concrete error
  form a contrast between the true and proposed
  outputs. Check both the program and its error
  against the ordinary interpreter. Keep such
  examples even for a path consisting of input
  reads. Use only failures from the training
  complement to learn the judge. No program
  syntax, runtime, candidate order, identity or
  source in the judge.
* Given the original examples C, one new x and
  one proposed y, summarize how typical this new
  example looks relative to C. Use the existing
  per-pair description, deviations from the mean,
  range, and nearest shown pair. Include how
  similar the new output is to each known output
  as a function of the input change. Fit a
  penalized logistic score on the difference
  of two such vectors, no intercept, L2 penalty
  16, and check reversing the choices. Compare
  to plain input and output features, the same
  features without context, a nearest-example
  score, the within-request feature deviations
  alone, and random training signs. Test whether
  the correspondence between input and output
  changes matters by breaking that pairing.
* Score new first errors in the held-out groups.
  Then test generalization to a different solver
  on the [archived competing answers](traced-behavioural-evidence.md#headroom-in-the-same-chart).
  Where both are available choose the first
  correct and the first incorrect fit. This
  selection uses the labels only for diagnosing
  a pair. Present the judge with their predictions
  at the first additional input on which both
  return concrete different values. Never show
  it which one is right. Require the correct
  candidate to reproduce the true target.
  Count coverage, accuracy including ties at
  half, and the all-pairs result using chance
  where no difference was observed. Pair by
  generating source. Report 4+ separately.
* Require at least 60% accuracy on observed
  differences in the archived comparison, a
  lower 95% bound above chance, and a positive
  effect on new first errors to try generating
  inputs without access to the teacher. Compare
  with the context-free control before claiming
  a benefit of reasoning from the displayed
  examples. Even a strong result with a real
  additional input is diagnostic only. A
  deployable solver must supply its own inputs,
  pay for them and improve on the original
  ordering. No tune, dev or locked test.
  Prefix `d28cs` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A judge trained on first errors fails on competing solutions

[Accuracy plot](../reports/learning-value-20261221/judging-outputs.png).
Given a **real extra input** from the training grader,
the judge distinguished the truth from an incorrect
first proposal on new sources. With both candidates
supplied by a second searcher it failed to clear
chance. No test with generated inputs.

| On excluded sources | First error vs teacher | Different solver, both fits found |
|---|---:|---:|
| Concrete disagreement available | 99.20% | 96.88% |
| Judge on those disagreements | 58.29% | 45.16% |
| 95% interval by source | 52.86–63.59% | 40.45–50.00% |
| Judge on 4+ | 52.53% | 42.34% |
| Credit chance for the remainder | 58.22% | 45.31% |
| New input and output alone | 58.69% | 46.31% |
| Add mean similarity to known outputs | 59.36% | 45.85% |
| Nearest example by feature distance | 45.19% | 49.08% |
| Deviation from shown examples alone | 56.82% | 45.85% |
| Rotate output changes relative to input changes | 55.61% | 45.16% |
| Random training signs | 52.67% | 49.77% |

Controls use concrete differences. Relative to
features of the new pair alone the judge moved
accuracy by −0.40 points [−6.55, 5.66] and
−1.15 [−6.46, 4.32]. Little evidence it extracted
a rule from the shown pairs. The other solver
also changes which tasks and which mistakes enter
the test. This comparison cannot attribute the
difference just to the solver.

Used the mining portion of training only. Verified
each chosen program's shown pairs and disagreement
by interpreter replay. Matched the full practice
submissions to the corresponding training complements.
See `d28cs-results.json`, `d28cs.log` and
`d28csdata.py`, `d28csjudge.py` and `d28csgrid.py` in `launch/` under
`checkpoints/learning-value-20261221/`. 2026-12-29 Pacific.

## Before separating the choice of problems from the choice of alternatives

A classifier of first errors might simply learn
what the current search prefers. Then it should
pick the **later** of competing answers even when
the early answer is correct. I expect it to beat
chance on the archive when the first candidate
was wrong and to lose when the first was right.

* Freeze the fitted scores. Separate archived
  pairs by the correctness of the first candidate.
  Report the fraction of first candidates correct
  and the accuracy of always choosing first. Measure
  how often the judge prefers the later candidate.
* Join both comparisons by request. On common
  requests with concrete disagreements compare
  the two accuracies and the fraction with the
  same input and both outputs. Measure the shift
  from restricting each comparison to this overlap.
  Verify identical margins for identical questions.
  Pair changes by source. Examine equally weighted
  first-right and first-wrong groups as a diagnostic.
* If the separation by order is at least 20 points
  and the order-balanced accuracy is near chance
  (within 5 points), treat the first-error signal
  as suspect. If the contrast on the overlap
  retains most of the original gap, look for better
  ways to sample negative answers. Label-conditioned
  comparisons describe the mechanism only. No
  retuning, new deployment or dev. Prefix `d28ct`.
  2026-12-29 Pacific.

## First errors teach a preference for later answers

[Plot by order](../reports/learning-value-20261221/errors-and-order.png).
The judge favored the **later** answer in 59.22%
of the archived disagreements. It never saw the
order, only the examples and proposed outputs.
The first answer was correct in 82.26% of these
comparisons. Accuracy on this selected subset
is distinct from the solve rate on all requests.

| Archived disagreements | Judge accuracy |
|---|---:|
| First right | 41.46% |
| First wrong | 62.34% |
| Equal weight for the two cases | 51.90% [45.91, 57.85] |
| Observed mix | 45.16% |

The 20.88 point difference [8.38, 32.69] and
balanced accuracy meet the warning criteria.
This is consistent with learning to discount
outputs typical of early answers. Other differences
between easy and hard cases could also explain it.

Only 19.82% of the archived comparisons
(22.99% of the first-error comparisons)
appeared in both sets. Restricting to that
overlap took first-error accuracy from 58.29%
to 62.79% and archive accuracy from 45.16% to
58.14%. The within-request change was −4.65
points [−10.47, 0.00], much smaller than the
unmatched −13.13 points. The new input stayed
the same for 84.88% and the entire question
for 77.91%. Identical questions gave identical
margins within numerical tolerance. On the
rest of the archive, the first solution was
right 94.25% of the time.

Keep the existing ordering. To teach a preference
in future, collect alternatives even when the
first answer succeeded and test the preference
against the actual ordering before spending time
on live probes. Frozen scores, intervals by
source, training only. See `d28ct-results.json`
and `launch/d28ctgrid.py`. 2026-12-29 Pacific.

## Before teaching from competing successful programs

A learner can create a comparison without ever
being told that a program is wrong. Take two
solutions A and B to different practice questions.
Run both on the **same inputs**. Hide one answer
where they differ. Ask which answer belongs with
the remaining examples from A. Ask again with the
same two choices, this time showing examples from
B. The right choice reverses. A predictor using
only the new input and output must average chance
on these pairs. This is related to [contrastive
predictive coding](https://arxiv.org/abs/1807.03748).
Here the competitors come from search and we can
switch the underlying program while holding every
input constant.

* For each source fold use only verified solutions
  on the other mining sources from the untrained
  100k practice run. Sample up to 12 other programs
  from different sources with matching argument
  and result types, seed zero. Use A's shown
  inputs. Require defined results of the right
  type and at least two disagreements. Hide one
  disagreement chosen uniformly. Compare the
  candidate with most matching results to the
  first eligible one. Verify both directions by
  ordinary execution. No teacher inputs beyond
  the shown ones for creating these lessons.
* Use the [existing comparison model](#before-predicting-which-of-two-outputs-is-more-plausible)
  with both directions weighted equally. Try
  paired differences of differences too. These
  remove features independent of the displayed
  evidence exactly. Compare with training only
  on A's direction, omitting the displayed pairs,
  and permuting signs by program pair. Check the
  mirror identity and measure a held-out version
  of the artificial test within each excluded
  fold, separately from transfer.
* Primary is the two directions with the hardest
  competitor. Evaluate on the same **real**
  extra inputs and contrasting predictions in
  the archive and on first errors. Credit ties
  with half. Report 4+, the earlier ordering and
  the average of first-right and first-wrong
  accuracy. Use 95% intervals by generating
  program. To try choosing our own inputs require
  60% accuracy on the archive with a lower bound
  over 50%, over 55% balanced, above chance on
  new first errors and a lead over chance on
  artificial questions. This is still an easier
  diagnostic than choosing programs. Even passing
  it need not beat choosing the earliest.
  No tune, dev or locked test. Prefix `d28dn`.
  2026-12-29 Pacific.

## A lesson from two good programs fails on real disagreements

![Choice accuracy](../reports/learning-value-20261221/mirrored-comparisons.png)

**The judge learned to use the context but
missed the actual decision.** It scored 82.97%
on artificial choices between programs from
excluded sources. On disagreements from a real
search with an extra input supplied, it scored
48.85% [44.14, 53.62]. Choosing the earliest
answer scored 82.26% on that subset.

| Accuracy on comparisons | Artificial | First errors | Archive | Archive, balanced by order |
|---|---:|---:|---:|---:|
| Both directions | 82.97% | 48.40% | 48.85% | 45.99% |
| Difference of differences | 81.70% | 47.33% | 46.08% | 41.76% |
| First eligible rival | 82.33% | 49.73% | 47.93% | 44.92% |
| One direction | 80.50% | 50.00% | 50.69% | 48.64% |
| Random signs | 56.17% | 47.33% | 51.15% | 53.50% |
| Hide other examples | 50.00% | 50.00% | 50.00% | 50.00% |

On real first errors the primary interval was
43.20–53.66%. At 4+ it scored 52.53% there and
54.05% on archived disagreements. When the
first answer was right the judge scored 50.42%.
When it was wrong it scored 41.56%. Giving the
two cases equal weight yielded 45.99%
[40.08, 51.93]. Intervals by generating source.
No live comparison warranted.

There was an eligible artificial pair for 99.44%
of the verified programs considered on excluded
sources. The most confusable rival matched
26.40% of the displayed answers on average,
vs 8.49% for the first eligible one. In the
archive every competing program matches 100%.
Both directions worked in the artificial test,
82.09% and 83.85%. The context-free fit cancels
exactly by construction. Competitors can recur
across artificial questions. All used executions
were checked by interpreter replay.
See `launch/d28dnlearn.py`, `launch/d28dngrid.py`,
`d28dn-results.json` and `d28dn.log`.
2026-12-29 Pacific.

## Before isolating the role of a distinguishing example

Keep the fitted weights fixed. What happens if
the judge sees exactly one example that still
separates the two possible programs? This is
a test of which information it can use. None
of the following additional answers are available
to a deployed solver.

* From the artificial pairs with any remaining
  agreement, display just one agreement, just
  one difference, then all agreements, replacing
  one with a difference. Choose in input order.
  Hide the same query as before. Use both
  directions. Agreement alone must score exactly
  50% under this symmetry. Compare also to the
  original context on that subset.
* In the archive, keep the original real
  disagreement as the query. Seek a second real
  input with a defined disagreement on both
  programs, different from the query and shown
  inputs. Require ordinary replay and an exact
  match to the teacher by the right candidate.
  Replace the last visible example with this
  example, using the true answer, and separately
  the rival's answer. Compare one example alone
  with equal-length contexts. Measure whether
  the score moves toward the program supplying
  the new evidence. Check the unmodified scores
  on the same requests and keep folds separated.
* Predict at least 10 points higher artificial
  accuracy with a difference at matched lengths.
  Expect one real distinguishing example to
  raise accuracy at least 5 points, and the
  true vs rival intervention to have a positive
  lower 95% bound by source. Test 4+ too.
  If only the first prediction holds, the
  generated lessons may lack the diversity of
  actual disagreements. Otherwise ask whether
  the extra information is the limiting factor.
  Do not use this as a solve estimate. Training
  sources only. Prefix `d28do`, 2026-12-29 Pacific.

## One distinguishing observation changes the prediction

![Effect of one demonstration](../reports/learning-value-20261221/one-distinguishing-example.png)

The judge learned to use a difference between
the programs. **At deployment both alternatives
already agree on every observation.** We cannot
obtain this benefit by running the candidates on
unlabeled inputs.

| Accuracy on archived disagreements | All | 4+ |
|---|---:|---:|
| Original context | 47.93% | 54.21% |
| Replace the last example with a true distinguishing one | 67.15% | 71.96% |
| Give the rival's output for that new example | 36.98% | 44.86% |
| Last original example alone | 50.12% | 44.86% |
| True distinguishing example alone | 76.64% | 73.83% |
| Rival example alone | 25.30% | 28.04% |

A separate disagreement was available on 94.70%
of the earlier real comparisons. At unchanged
context length, true evidence gained 19.22
points [14.93, 23.53] over the original and
30.17 [25.12, 35.19] over the rival's evidence.
The margin moved toward the program supplying
the answer 79.44% of the time. At 4+ the
true vs rival effect was 27.10 points
[17.59, 37.14]. Program-source paired intervals.
We give the learner a genuine new label, one
that directly identifies the correct program
if the two are the only possibilities. The
test measures transfer of that evidence to
another input. A direct check of the programs
on the new example could exploit it perfectly.

On 70.73% of artificial pairs, at least one
common example remained. Giving only the matches
scores 50.00% by symmetry. Replacing the last
one with a disagreement scored 74.28% vs
78.41% with all the original examples. One
distinguishing example alone scored 76.47%.
The replacement gain was 24.28 points
[22.47, 26.05] by source of the original
request. This interval ignores reuse of rivals.
The weights stayed frozen. The original margins
on real questions and overall synthetic accuracy
reproduced. Every new response used from the
archive was checked. Mining data only.
See `launch/d28dogrid.py`, `d28do-results.json`
and `d28do.log`. 2026-12-29 Pacific.

## Before recognizing progress with a prediction test

If a value z is a useful intermediate, should
it help predict the targets y? The [paired
lessons](#a-lesson-from-two-good-programs-fails-on-real-disagreements)
learned a score without labels for intermediate
work. Try applying it to a computation while
the visible pairs can still resolve the choice.

* Use the [earlier comparisons between
  intermediate results](traced-learning-input-dependencies.md#an-input-predictor-recognizes-useful-work-midway-through-a-solution).
  Rebuild the same positive and rival columns.
  Use the stored 10k search, training mining
  sources only. Retain its same-price subset
  as primary and report the full comparison,
  direct and deeper operands. These labels say
  which results went into the discovered answer.
  A different solution could use other results.
* For a proposed column z, hold out two examples
  at a time. Show the remaining z to y pairs
  as the context. Give the frozen judge the two
  missing y values and ask for the correct one
  for each held-out z. Score a column by the
  mean margin favoring correct assignments
  over swaps. Use neighboring examples including
  wraparound to keep cost linear. Count a zero
  with no context. Test the reverse direction,
  the sum, and compare with the same procedure
  after rotating targets by one. Also test
  preferring a column related to the original
  inputs rather than the target. Match judge
  folds to every anchor group.
* Repeat the supervised input-use and directly
  trained baselines. Check gains from a small
  linear combination of the prediction margins
  and the previous evidence with cross-fitting.
  Keep one unit of weight per request and pair
  intervals by program source. No examples
  from the evaluated request enter a fitted
  predictor. The old search that collected the
  comparisons used the whole mining portion.
  This is a diagnostic with no search or
  timing claim.
* Predict at least 60% accuracy on same-price
  pairs for the forward direction with lower
  bound over chance and a gain over rotated
  targets. Try to make the score cheap enough
  to use in search only if it beats the original
  input-use model or adds at least 1 point
  to the directly trained model, with positive
  lower bound on the gain. No tune, dev or
  locked test. Prefix `d28dp`. 2026-12-29 Pacific.

## Prediction recognizes an intermediate result

![Which value did the program use?](../reports/learning-value-20261221/recognizing-progress-by-prediction.png)

**The frozen judge recognized useful intermediate
results even though it failed to choose a finished
program.** Among same-price alternatives it scored
76.32% [73.30, 79.36]. Rotating the targets cut
accuracy by 22.39 points [17.91, 26.90]. It is
less clear whether the signal adds to direct
training. Check a fresh collection before trying
to approximate these predictions in search.

| Choice accuracy | Same price | All | Direct | Deeper |
|---|---:|---:|---:|---:|
| Prefer lower price | 50.00% | 64.06% | 60.28% | 86.70% |
| Preserve distinctions | 62.62% | 60.13% | 60.99% | 55.94% |
| Predict input use | 73.80% | 72.07% | 73.93% | 63.22% |
| Value predicts target | 76.32% | 75.11% | 77.15% | 64.86% |
| Target predicts value | 78.72% | 75.76% | 77.40% | 68.32% |
| Add both margins | 77.69% | 76.01% | 77.70% | 67.88% |
| Rotate targets | 53.93% | 54.56% | 55.08% | 54.12% |
| Inputs predict value | 49.77% | 52.14% | 51.38% | 58.46% |
| Train on the margins | 77.66% | 76.68% | 78.18% | 69.38% |
| Direct training | 78.59% | 77.18% | 78.96% | 66.36% |
| Add margins to direct fit | 79.90% | 79.19% | 80.65% | 71.11% |

The primary score beat input-use training by
2.53 points [−0.79, 5.99] at equal prices.
Adding the three unrotated margins to direct
training gained 1.30 [−0.56, 3.22] there and
2.02 [0.91, 3.11] overall. Neither primary
comparison cleared the lower bound. A fit on
those margins alone beat input-use training
by 3.86 [0.52, 7.29] at equal prices. Treat
this and the stronger reverse score as leads.
All earlier features, comparisons and baseline
predictions reproduced. For a given fold the
same judge computed margins for the training
and scoring examples, excluding the scoring
sources. The old solver had seen all mining
sources. See `launch/d28dpgrid.py`, `vr1-value.json`,
`d28dp-results.json` and `d28dp.log`.
2026-12-29 Pacific.

## Before checking new comparisons at the point of use

Is the reverse score useful when the solver itself
was trained without the evaluated sources? Reuse
the 100k practice, source folds and PCG fits from
[the optimizer check](traced-fitting-search-prices.md).
The candidate pool is different too. Take earlier
or later alternatives in the **same actual search**
when it finds a solution. No reservoir.

* Record shown values in the initial practice
  and the 100k deployments on the excluded sources.
  Check all old decisions and actual search work
  against the archives. Grade submissions afresh.
  Use only correct submissions, proper computations
  with varying results, and competitors from the
  same chart that have the very same price and
  result type. Exclude reads, literals and all
  other nodes in the submitted tree. Find the
  closest competitor by order of discovery, earlier
  on ties. Where available, repeat with a rival
  having the same final operation. Check columns
  by replay. Show per-request coverage and report
  4+, deeper nodes and the subset with the same
  operation separately.
* Freeze the earlier judge for each excluded group.
  Primary now uses the target to predict the
  intermediate. Repeat forward, rotation in both
  directions and original inputs predicting the
  intermediate. Keep the earlier input-use fit
  rule, now trained on verified 100k practice,
  and fit on intermediate contrasts collected
  from that practice. No paths from the evaluated
  sources in any fit. Compare direct training with
  a joint fit adding the three unrotated margins,
  and training on the margins alone.
* Require a gain for reverse over input use or
  for adding the margins to direct training of
  at least one point with a positive lower 95%
  bound by source and no loss at 4+. Also
  require reverse to beat its rotation at equal
  price. Check agreement with the earlier
  estimates. The judge costs too much for use
  in live search. Examine a cheaper implementation
  only after passing. No tune, dev or locked test.
  Prefix `d28dq`. 2026-12-29 Pacific.

## Prediction works on new search traces but order also predicts use

![Intermediate choice on excluded sources](../reports/learning-value-20261221/progress-new-sources.png)

**Try a cheaper prediction rule and control
for order.** The judge trained only to match
answers from different successful programs
recognized an intermediate value in 81.00%
[78.41, 83.58] of same-price comparisons. This
beat input-use training by 4.96 points
[1.84, 8.11] and rotation by 26.72 [22.55, 30.82].
However, picking the later result did better
overall. The sampling rule favors that choice.

| Equal cost and type | All | 4+ | Deeper | Same last operation |
|---|---:|---:|---:|---:|
| Prefer later | 82.63% | 83.97% | 78.90% | 68.78% |
| Preserve distinctions | 62.90% | 64.12% | 58.33% | 65.75% |
| Input use | 76.04% | 77.62% | 62.43% | 73.84% |
| Direct fit | 80.54% | 80.18% | 62.70% | 79.68% |
| Value predicts target | 80.12% | 77.76% | 66.98% | 77.27% |
| Target predicts value | 81.00% | 79.44% | 68.97% | 80.37% |
| Rotate targets for this test | 54.29% | 51.30% | 46.23% | 52.76% |
| Inputs predict value | 53.19% | 52.85% | 52.14% | 50.46% |
| Train on prediction margins | 80.77% | 80.38% | 66.89% | 78.81% |
| Direct fit plus margins | 82.33% | 81.30% | 61.79% | 80.72% |

* Comparisons exist for 53.44% of correct
  submissions, 28.04% if also matching the
  last operation. In this stricter comparison
  reverse prediction still beats input use by
  6.53 points [2.15, 11.05]. The gain from
  adding prediction to the direct fit was
  1.79 [−0.03, 3.61] overall and 1.04
  [−1.51, 3.61] with matched operations.
* Picking the closest rival favors an earlier
  rival whenever both neighbors qualify.
  A winning expression can also be completed
  very late during a backward query. Measure
  prediction separately by order before relying
  on these numbers. A rival could still work in
  a different solution. All earlier answers and
  work charges reproduced. Ordinary replay of
  each used expression matched its recorded
  native values by checksum. Intervals pair by
  generating source. No timing claim.
* See `launch/d28dqgrid.py`, `launch/d28dqdriver.py`,
  `launch/d28dqnative.hpp`, `launch/d28dqprep.py`,
  `launch/d28dqscores.py`, `launch/d28dqreport.py`,
  `d28dq-collection.json`, `d28dq-checked.json`,
  `d28dq-scores.json`, `d28dq-results.json` and
  `d28dq.log`. 2026-12-29 Pacific.

## Before reducing prediction to comparisons between examples

A candidate could help predict the target
because the same examples look alike in both.
Compare how two examples differ in the target
and in each proposed intermediate. This borrows
the idea of [kernel alignment](https://papers.nips.cc/paper/2001/hash/1f71e393b3809197ed66df836fe833e5-Abstract.html).
Here a short list of relations replaces an
arbitrary kernel. Can a small score learn the
useful part of the judge without replaying
leave-out predictions for every proposal?

* Freeze the new comparisons. Report reverse
  prediction with the positive earlier and
  later, their equally weighted average, and
  separate forward and backward searches.
  Keep one vote per request within each
  subset. Use matched final operations too.
  Verify all earlier scores. Report 4+.
* Compare values on pairs of examples by
  equality, size, direction and magnitude of
  change and endpoint equality. For a number
  use its own value as the scalar, for a list
  use length. Compute a fixed agreement score
  on these relations. Then learn weighted
  products of the intermediate's relations
  with the target's. Include simple differences
  too. Use circular neighbors or all pairs.
  Compare an even smaller version limited to
  equality and scalar comparisons. Use only
  the initial practice contrasts for fitting.
* Distill the **preference** of the reverse
  judge by logistic regression on the difference
  between the competitors' features. Use half
  a vote for ties. Compare fitting directly to
  use, reversing which target receives which
  value by a rotation, and a version with
  shuffled teaching signs. Keep the same
  regularization and fold exclusions. Report
  order-balanced choice accuracy, paired 95%
  intervals by source and natural accuracy.
* Advance to a test of the value of ranking
  **many** available computations if reverse
  prediction clears 65% balanced, and a distilled
  or direct comparison score reaches 70%
  balanced and beats the fixed and rotated
  controls with a positive lower bound.
  Prefer distillation on neighboring pairs
  if it passes. Require a gain over directly
  observed uses to credit distillation. Still
  no live speed claim. No tune, dev or locked
  test. Prefix `d28dr`, 2026-12-29 Pacific.

## The predictor survives balancing but a compact imitation loses the gain

![Order-balanced predictions](../reports/learning-value-20261221/balancing-discovery-order.png)

**Keep the signal, drop this imitation.** At
equal price, reverse prediction scored 78.99%
[75.53, 82.36] with equal weight on the two
discovery orders. It beat the input-use model
by 5.69 points [1.71, 9.63]. With the last
operation matched it scored 79.81%. The cheaper
learned rules failed to beat fixed comparisons
reliably. Stop before ranking a whole search
with them.

| Method | Natural order mix | Balanced | Balanced 4+ |
|---|---:|---:|---:|
| Prefer later | 82.63% | 50.00% | 50.00% |
| Input use | 76.04% | 73.30% | 73.01% |
| Target predicts value | 81.00% | 78.99% | 75.11% |
| Rotate its targets | 54.29% | 54.21% | 51.20% |
| Direct fit to earlier features | 80.54% | 77.78% | 73.48% |
| Fixed agreement, neighbors | 74.54% | 73.01% | 65.23% |
| Learn from judge, neighbors | 75.49% | 72.96% | 66.29% |
| Learn use directly, neighbors | 75.10% | 72.52% | 68.18% |
| Randomize teaching signs | 49.39% | 50.81% | 54.50% |
| Fixed agreement, all pairs | 76.64% | 74.75% | 69.16% |
| Learn from judge, all pairs | 76.13% | 73.90% | 66.32% |

The smallest score, limited to equality and
scalar comparisons, gained 2.68 points
[−0.11, 5.41] over its own fixed baseline when
learning from the judge. It gained 0.58
[−1.79, 2.99] over learning directly. With
endpoint comparisons included the learned rule
lost 0.06 [−3.27, 3.11] to fixed agreement.
The original predictor reached 80.18% on
forward successes versus 72.51% on backward
joins, order balanced within each. Each request
has one vote within its order. A request with
both can contribute to both. Earlier results
reproduced. See `launch/d28drbase.py`,
`launch/d28drfit.py`, `launch/d28drgrid.py`,
`d28dr-results.json` and `d28dr.log`.
2026-12-29 Pacific.

## Before teaching a comparison by breaking the correspondence

Try learning **which output goes with which
input**, directly on the solutions from search.
A shuffled copy keeps every value but gives
some to the wrong input. Can a short rule
learn enough to recognize useful computations
in a solver that has never seen these tasks?

The [earlier pairing study](traced-pairing-evidence.md)
changed the features used to predict operation
names. Here the pairing itself is the prediction
target. The [previous imitation](#the-predictor-survives-balancing-but-a-compact-imitation-loses-the-gain)
compared two inputs with each other and two
outputs with each other. Now compare an input
with an output. Identity and size relations
between them may say which changes matter.

* At 100k practice take each original argument
  read by a correct solution. Relate it to
  the visible target. Compare to the next
  target cyclically. Train a linear preference
  for the intact pairing over the broken one.
  Summarize relations by means and variation
  across examples, and compare intact with
  crossed relations directly at deployment.
  Use one vote per request and the same
  regularization. No intermediate labels.
* Use equality, sizes, scalar changes and
  equality between endpoints of values.
  Include an anonymous version using equality
  alone across the whole values and endpoints,
  and a fuller diagnostic using the existing
  comparison features. Compare with all
  original arguments on all requests without
  search, randomizing labels, a fixed equal
  weight on exact value and shape agreements,
  the previous fixed comparison between
  neighboring examples, and direct supervised
  training on the same new features.
* Test on the same excluded-source comparisons
  and 4+ with order balanced as before. Also
  try scaling by consistency only and all
  different pairings as sensitivity tests.
  Predict at least 75% balanced accuracy for
  the short learned score. Require at least
  that much and a positive lower 95% bound
  over both fixed comparisons and rotation of
  the targets to consider ranking many options.
  To credit learning from search also require
  a positive bound over learning from all
  arguments. No dev, tune or locked test.
  Prefix `d28ds`, 2026-12-29 Pacific.

## The question alone teaches a competitive matcher

![Matching an answer with its input](../reports/learning-value-20261221/who-teaches-matching.png)

The short comparison learned to recognize
correspondence. **Seeing which arguments search
used added no clear value.** With discovery order
balanced, the gain over using every argument on
every request was −0.17 points [−1.17, 0.81].
The score also missed the fixed comparison
criterion. No larger menu test.

| Recognize a computation in the solution | Natural order mix | Balanced | Balanced 4+ |
|---|---:|---:|---:|
| Fixed exact value and size | 58.23% | 56.31% | 57.15% |
| Fixed neighboring changes | 74.54% | 73.01% | 65.23% |
| Learn from arguments read | 77.01% | 74.97% | 71.77% |
| All arguments without search | 77.22% | 75.14% | 72.04% |
| Rotate scoring targets | 50.94% | 50.72% | 50.38% |
| Randomize training signs | 54.74% | 54.65% | 55.44% |
| Direct fit to intermediate use | 75.81% | 73.25% | 68.56% |
| All cyclic mismatches | 77.36% | 75.29% | 70.84% |
| Consistency alone | 67.69% | 68.36% | 67.91% |
| Equality alone | 62.64% | 60.78% | 65.41% |
| Add existing comparison features | 79.90% | 76.82% | 73.54% |

The primary gain over fixed neighboring changes
was 1.95 points [−2.00, 5.90], over rotating
the targets 24.25 [18.79, 29.64]. The original
reverse predictor led it by 4.02 points
[0.52, 7.59]. Adding all the earlier comparison
features beat fixed changes by 3.80 [0.13, 7.47]
but includes tests for specific operations and
lacks its own matched comparison without search.
Intervals pair by source. The no-search control
needs the shown requests only to fit. All methods
are scored on the same choices collected from
actual searches. No claim about solve rates.
See `launch/d28dsfit.py`, `launch/d28dsgrid.py`,
`d28ds-results.json` and `d28ds.log`.
2026-12-29 Pacific.
