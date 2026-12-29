# Can the solver learn from the specific answer it rejected?

## Before training, 2026-12-21 Pacific

**Observation.** In the [single-pass experiment](traced-counterexample-teacher.md),
both fixed search at 2.5M attempts and the corrected learner at
1M usually fit the shown pairs, 91.67% and 91.33% respectively.
The share of all tasks with a wrong fit falls from 25.67% to
21.83%. A transition between wrong and right fits accounts for
+3.17 points of the +3.50 overall. A transition between no answer
and a right answer accounts for the remaining +0.33. These are
descriptive after the fact, from `cd-changes.json`. The analysis
first expected a shown grade even when no program was present.
It now checks for a fit on every return and a definite grade for
every task. No additional solving.

The [failure penalty](traced-fragment-search.md#stronger-controls-and-selection-registration)
was global. The [earlier pair loss](traced-learning-progress.md)
compared accepted paths with arbitrary cheaper units of work.
Here both alternatives answer the same original question and
fit its visible examples. In training only, a counterexample
rejects the first. If a later answer succeeds, we have a preference
for what to try on similar future problems. Adapt the change in
relative log likelihood from [direct preference optimization](https://arxiv.org/abs/2305.18290).
This is a score for ordering computation. There is no normalized
generative distribution over complete trees.

1. Start from the frozen counterexample student. Use only its
   correction pass in training outside tune. Keep the original
   visible features even for the corrected answer. Pair it with
   each earlier rejected answer, weighting each problem equally.
   Score using the difference of action histograms, first
   normalized to unit mass per path, then unnormalized with
   log-softmax. Input reads stay fixed. For normalized scores,
   require a priced action on both sides. Also check the last
   mistake alone and a control with randomized preference signs.
2. Fit a regularized change to the same linear logits using a
   logistic loss on the change in the score gap. Use penalties
   16, 64 and 256. Keep the estimator and library size unchanged.
   Fold the change into the fitted weights. Measure improvement
   on the training pairs separately from the effect on search.
3. Compare tune 10k, 50k and 20 ms with 50k cap. Want at least
   one point at either deterministic cap with positive 4+
   and no drop at the other, or 15% less solver time and CPU at
   equal accuracy. Carry survivors to the existing excluded
   groups, refitting every stage within each fold. If costs rise,
   give the control 25%, 50% and then 100% more work as needed.
   Require a positive source interval and positive 4+ change
   at covered cost. No tuning on dev. Any dev confirmation
   needs a new registration. No locked test. Store evidence
   in the same main checkout directory as the teacher.

## Better training preferences did not improve search

**The policy learned which answer to prefer on the
correction pairs. Those changes did not pass the tune
screen.** In the training pass, 43.97% of successful
problems had an earlier rejection. For the normalized
loss at penalty 64, 98.86% of the weighted training
comparisons moved toward the accepted solution. With
random signs this was 52.09%. The strongest unnormalized
update moved 100.00% toward the accepted program. These
are changes in relative log likelihood, not absolute
ranking accuracy.

| Loss, penalty | Tune 10k | 4+ | Tune 50k | 4+ | 20 ms |
|---|---:|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% | 68.73% |
| Normalized, 16 | 69.07% | 56.64% | 73.54% | 63.72% | 67.70% |
| Normalized, 64 | 71.48% | 59.29% | 73.88% | 64.60% | 68.38% |
| Last only, 256 | 70.79% | 58.41% | 73.20% | 62.83% | 70.10% |
| Unnormalized, 16 | 70.45% | 58.41% | 74.23% | 63.72% | 69.42% |
| Unnormalized, 256 | 71.13% | 59.29% | 73.88% | 63.72% | 70.10% |
| Random signs, 64 | 70.79% | 59.29% | 73.20% | 63.72% | 69.42% |

No loss beat the original at 10k. The best 50k gain
was 0.35 points with worse 4+ and worse 10k. No variant
saved 15% CPU and summed wall time. The single 20 ms
readings vary even with random signs. Both searches
and every new grade were checked, with 100% agreement
and no late credit. No fold or dev extension. The policy
still learns from the corrected program itself.

See `launch/{preference.py,relative-feedback.sh}`,
`preffit.log`, `dpreft-*.npz`, `df-*.json` and
`audit-df.json` in `checkpoints/traced-open-20261220/`.

## Before treating the rejected program as a solution to a different request

**Can a failure teach when to use a program
without having to find its replacement?**
A program may answer every shown example yet
give a different result on another input.
For example, a rule that keeps the first element
can look like the minimum on sorted lists. On
an unsorted example we can ask two questions
about the same input. One asks for the actual
first item. The other still wants the minimum.
Teach the learner which question the rejected
program answers.

[Hindsight replay](https://arxiv.org/abs/1707.01495)
uses achieved goals as supervision. [Hard negative
examples](https://arxiv.org/abs/2010.04592)
motivate comparing nearby alternatives. The
[previous preference fit](#before-training-2026-12-21-pacific)
needed different programs on the same request.
Here keep the **program fixed** and change
what the request asks for. The solver gets no
new input or feedback during deployment.

* Use the same 100k verified practice runs and
  source exclusions as [the credit study](traced-credit-from-outcomes.md).
  Freeze the vocabularies learned from successes.
  Use the first extra **training** input where
  the first rejected program returns a concrete,
  different value. Append that example to the
  shown examples, with either the actual output
  of the program or the target. Skip unknown
  probe results and record coverage. Verify the
  differences with the ordinary interpreter.
  No second search. Compress the rejected paths
  under the verified vocabulary, checking the
  expansion back to primitives.
* Add a logistic loss encouraging that program
  on its achieved task over its intended task.
  For standardized features x, a normalized
  action histogram h excluding input reads,
  fixed marginal p and price weights W, the
  score is
  `(x_achieved − x_intended) W (h − p)`.
  This centers the comparison on a typical
  alternative action. Keep the ordinary summed
  action loss on successes and L2 penalty 16.
  Primary weight one for each comparison. Check
  weight four. Controls use the original fit,
  swapped signs on a random half, shuffling
  action histograms across failures, and
  adding the achieved paths to ordinary training
  with unit mass and unchanged normalization.
  Check the original weights and derivatives.
* On excluded training sources measure which
  side of this comparison a learner prefers on
  new failures, ties worth half. These extra
  examples are used only by the scorer. For the
  transfer test, give the policy only the
  **original visible question**. Measure mean
  action log loss on verified paths and rank
  the archived [competing fits](traced-behavioural-evidence.md#headroom-in-the-same-chart)
  by ordinary rounded path cost including
  reads. Keep archive order for ties. Report
  recovery among disagreements of good and bad
  programs as well as overall selection, 4+
  and incorrect submissions. Hold candidate
  generation fixed. Pair by source. These logs
  were made with a different upstream solver.
* Expect at least two points better recognition
  of achieved goals than ordinary training,
  with positive lower 95% bound. Also require
  0.5% lower action loss without a 4+ loss in
  prediction or a gain of two points among
  disagreements with no loss overall to advance
  to live tune. Require an advantage against
  shuffling and relabeling alone on that metric.
  Try the primary first, then the stronger
  contrast. Charge the complete training and
  deployment cost before any efficiency claim.
  No dev or locked test. Prefix `d28cn`
  under `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Relabeling alone beats the contrast on action loss

**Skip the explicit contrast.** Teaching which
goal a failed program answers gained 1.13 points
[−0.82, 3.12] on new failures. Increasing its
weight gained 1.97 [−0.86, 5.03]. Neither
cleared the recognition threshold. Simply
presenting the achieved output as a training
example reduced the prediction loss more.
Check whether keeping the discarded programs
explains this benefit.

| Training on failures | Recognize achieved goal | Action loss change | 4+ loss change | Correct on disagreements | Selected correctly | 4+ correct | Wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 60.14% | — | — | 82.37% | 75.60% | 61.24% | 16.56% |
| Contrast | 61.27% | −0.04% | −0.04% | 82.59% | 75.65% | 61.38% | 16.51% |
| Fourfold contrast | 62.11% | +0.01% | +0.03% | 82.37% | 75.60% | 61.24% | 16.56% |
| Random signs | 59.86% | +0.02% | +0.07% | 82.37% | 75.60% | 61.24% | 16.56% |
| Shuffled paths | 61.83% | +0.01% | −0.03% | 82.37% | 75.60% | 61.24% | 16.56% |
| Achieved alone | 62.39% | −1.69% | −2.07% | 82.59% | 75.65% | 61.24% | 16.51% |

* The bounded probe supplied a concrete different
  output for 99.20% of wrong submissions.
  Requiring a priced operation left 94.16%.
  Every selected difference replayed in the
  ordinary interpreter. Recognition uses this
  extra example in the scoring step. Action
  prediction and program selection see only
  the original shown pairs.
* In the fixed candidate archive 21.82% of
  requests offered a choice between correct
  and incorrect answers. The contrast gained
  0.22 points [0.00, 0.69] on these. Leaving
  the upstream order alone reached 82.81%
  on disagreements and 75.69% overall, better
  than every new ranking. This archive comes
  from a different search policy.
* The original action prices, vocabularies
  and optimizer weights reproduced. Checked
  the derivatives along random directions,
  compressed each program in its fold's
  vocabulary and recovered the primitive tree
  up to commutation. All scoring excluded
  training sources. No new live solve or
  time claim.

[Figure](../reports/learning-value-20261221/failed-goals.png).
See `launch/d28cncore.py`, `launch/d28cnopt.py`,
`launch/d28cngrid.py`, `d28cn-results.json`
and `d28cn.log`. 2026-12-29 Pacific.

## Before teaching with the answers that failures actually produced

A control above lowered action loss by 1.69%
by treating failed programs as solutions to
different practice tasks. Does it matter that
the extra output is correct for the program?
Or does a verified learner simply need to retain
the operations in its discarded paths? This is
a new diagnostic prompted by the control.
The explicit contrast has stopped.

* Repeat the same training exclusions, verified
  functions, centering, scaling, priors and
  optimizer. Give one additional unit of total
  action mass to each eligible wrong path.
  Keep their identities fixed. Compare using
  just the shown examples, also showing the
  teacher's extra target, or also showing the
  achieved output. Include duplicating a shown
  pair as a length control. Shuffle which
  path teaches which augmented question for a
  negative control. Reproduce the original
  and achieved fits and their scores.
* The eligible failures are selected using
  practice grading. For a separate control
  just include all submitted nonempty paths
  with a priced operation and no output
  correction. Retain unit weight per additional
  program. Also try raw action counts, and
  unit weight on random verified paths sampled
  with replacement. These comparisons change
  only price learning. We still require grades
  for the library.
* Score action losses on excluded verified paths
  with only visible inputs, distinguishing 4+.
  Resample by generating program and retain the
  action denominator. Also measure which side of
  the failure comparison the learner prefers
  and reprice the same competing answers.
  Expect an advantage over successes alone,
  with little specific to the relabeling.
  Credit the new output only with at least
  0.5% lower loss than both the matched visible
  and intended controls and positive paired
  lower bounds. Consider simpler feedback if
  visible examples give at least 1% lower
  loss than the original fit with a positive
  paired lower bound, lower loss on 4+ and
  no selection loss over 0.25 points.
  Screen the survivor on live training tune
  against a full relabeling control. No dev
  or locked test. Prefix `d28co`.
  2026-12-29 Pacific.

## Keeping the failed path explains the better predictions

**No extra output is needed here.** Associating
each wrong answer's operations with the original
request lowered action loss on excluded verified
solutions by 1.69% [1.30%, 2.10%]. At 4+ the
saving was 2.06% [1.37%, 2.79%]. The advantage
of providing the program's actual output instead
was −0.004% [−0.079%, 0.072%]. The simpler
method passes the prediction screen. Selection
barely moved.

| Extra lesson | Action loss change | 4+ loss change | Recognize goal | Correct on disagreements | Overall selection |
|---|---:|---:|---:|---:|---:|
| No failures | — | — | 60.14% | 82.37% | 75.60% |
| Achieved | −1.69% | −2.07% | 62.39% | 82.59% | 75.65% |
| Shown pairs alone | −1.69% | −2.06% | 61.83% | 82.14% | 75.55% |
| Intended | −1.63% | −2.07% | 62.11% | 82.59% | 75.65% |
| Repeat first shown pair | −1.68% | −2.05% | 62.39% | 82.14% | 75.55% |
| Shuffle paths | +0.58% | +0.42% | 59.01% | 82.14% | 75.55% |
| Extra verified samples | +0.01% | +0.19% | 62.11% | 83.04% | 75.74% |
| All errors, unit weight | −1.70% | −2.05% | 61.55% | 82.14% | 75.55% |
| All errors, raw counts | −1.46% | −1.87% | 58.73% | 81.70% | 75.45% |

* Achieved reduced loss by only 0.057%
  [−0.015%, 0.130%] against intended. Keeping
  even the wrong paths lacking a concrete
  counterexample saved 1.70% [1.31%, 2.11%]
  against ignoring failures. Unlike the
  extra-output controls, this just needs the
  labels and paths the learner already has.
  The verified library and input normalization
  are the same for every fit.
* Repricing the available candidates with
  the matched visible control changed selection
  by −0.05 points [−0.34, 0.24] overall.
  A search could also change which programs
  are discovered. That needs a live comparison.
* The first runner stopped at the reproduction
  check due to an omitted directory import.
  Reran with the import corrected. All earlier
  reference decisions and achieved-goal scores
  reproduced. Intervals resample by generating
  source with the action denominator shared
  in each draw.

[Figure](../reports/learning-value-20261221/keeping-failed-paths.png).
See `launch/d28cogrid.py`, `d28co.log`,
`launch/d28cofix.py`, `launch/d28cncore.py`,
`d28cofix.log` and `d28co-results.json`.
2026-12-29 Pacific.

## Before retaining failed paths in a live search

**Can the price learner use failed programs
to change which solutions it finds?** Fit
on the full mining portion, without tune.
Keep the verified library and one-pass practice,
PCG fit, all scheduling flags, examples and
verified priors from the last diagnostic. As
primary give every rejected path with a priced
action one vote distributed over its operations.
This can be implemented without an extra
interpreter call during training.

* Compare with successes only, the matched
  visible control, achieved output, the intended
  output, shuffled assignment, replaying verified
  successes and using raw action counts on all
  submitted programs. Keep the same training
  procedure and seed as above. Check the original
  weights and reproduce previous 10k and 100k
  tune deployments in the same runner. Grade
  all results independently. Report 4+, wrong
  answers and attempts to shared correct
  submissions, also by cap. Use the command's
  CPU and elapsed and the sum of search times
  for screening. No fit-time claim.
* Predict fewer attempts on the common
  successes with higher 4+ recovery at 10k.
  Advance the primary on at least a point
  higher overall solve at one cap with better
  4+, at most half a point lost at the other,
  or at least 10% lower summed search CPU and
  time at both with no solve loss. Compare
  against the shuffled and replay controls
  before attributing credit to discarded
  programs. A survivor needs full training
  and deployment charged on excluded sources,
  giving the cheaper control more search
  until both medians are covered. No dev or
  locked test. Prefix `d28cp`.
  2026-12-29 Pacific.

## Lower loss on operations can lead to earlier wrong answers

**Stop adding votes from the original failed
paths.** At 100k the one-vote learner made
6.00% fewer attempts on requests both learners
solved, but it lost 1.03 points overall and
1.77 points on 4+. Wrong answers rose 1.72
points. The [prediction improvement](#keeping-the-failed-path-explains-the-better-predictions)
on excluded sources did not anticipate the
effect on live training tune.

| Add to the verified learner | 10k solve | 4+ | Wrong | 100k solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Nothing | 71.82% | 61.06% | 15.81% | 74.91% | 67.26% | 17.87% |
| All wrong paths, unit weight | 70.79% | 58.41% | 17.18% | 73.88% | 65.49% | 19.59% |
| All wrong paths, raw counts | 70.10% | 57.52% | 18.90% | 72.51% | 63.72% | 20.96% |
| Matched shown examples | 70.79% | 58.41% | 17.18% | 73.88% | 65.49% | 19.59% |
| Achieved goal | 71.48% | 60.18% | 16.49% | 74.23% | 65.49% | 18.56% |
| Intended goal | 71.13% | 59.29% | 16.84% | 73.88% | 65.49% | 18.90% |
| Shuffled assignment | 72.51% | 61.06% | 15.81% | 75.95% | 69.03% | 16.84% |
| Repeat verified paths | 71.48% | 61.06% | 16.15% | 74.23% | 66.37% | 18.56% |

* At 10k the primary learner saved 1.89% of
  attempts on shared successes. Across all
  requests attempts fell 0.17% and 0.75%
  at the two limits. Summed search CPU fell
  3.65% and 3.62%, summed elapsed 5.99%
  and 3.59%. Command CPU fell 3.36% and
  4.13%, elapsed 4.48% and 4.52%. These
  single timings exclude practice and fitting.
* The shuffled control gained 1.03 points
  overall at 100k despite spending 6.08% more
  attempts on shared successes. This was
  one permutation and a secondary comparison.
  It raises a different question about how
  certain the learner should be at points
  where search was wrong.
* Reproduced the original fits, attempts and
  submitted programs and independently checked
  grades for every policy. No dev or locked test.

[Figure](../reports/learning-value-20261221/retaining-errors-live.png).
See `launch/d28cpgrid.py`, `launch/d28cofix.py`,
`d28cp-results.json` and `d28cp.log`.
2026-12-29 Pacific.

## Before using errors as places to be uncertain

Does the shuffled result survive removing the
luck of a good assignment? Averaging the extra
cross-entropy term over all permutations gives
the same target at every rejected request,
the **average action distribution in failures**.
Minimizing that expected objective requires
just one fit. The related ideas of [penalizing
confidence](https://arxiv.org/abs/1701.06548)
and [outlier exposure](https://arxiv.org/abs/1812.04606)
motivate testing where the policy should move
back toward a marginal distribution.

* Reproduce the original learner and the
  original shuffle on training tune. Keep
  the same settings at 10k and 100k. Compare
  the mean across fresh permutations with
  seeds 201 through 205 and the fit to the
  expected loss. Use the same questions with
  achieved outputs and normalized actions in
  this first comparison. The mean fit need
  not give the same program as averaging
  results after training. Report disagreement
  and the range of solve rates.
* Repeat the expectation rule on just the
  visible requests where a submitted answer
  failed. Include every such request that
  has a priced action. Keep one vote per
  request. Also try the global verified prior
  as the extra target on failures, and
  compare the failed-path marginal on verified
  requests, distributing the same total mass
  equally. As a global control scale the
  ordinary conditional logits by the scalar
  that best approximates the visible expectation
  fit on verified training questions in least
  squares after centering logits within rows.
  Keep fixed priors, original features,
  actions and operating settings.
* Expect positive average gains but less than
  the original shuffle. Require at least 0.5
  points on average over the two caps, no
  solve loss at either, higher 4+ on average
  and no more errors on average for a method
  to advance. Test expected loss on achieved
  inputs first, visible expectation second,
  the verified prior on failures third.
  Compare with shuffling, global scaling and
  the change of training locations. Pair
  differences by generating source, keeping
  both budgets and all permutations together.
  Before crediting the use of failure locations
  require the visible rule to beat global scaling
  and placing the same targets on successes.
  Pay for learning and search on excluded
  sources before considering dev. No locked
  test. Prefix `d28cq`. 2026-12-29 Pacific.

## Training on the mean action distribution helps on tune

**Test the mean target on excluded programs.**
The initial shuffle did not replicate. Fresh
permutations averaged −0.03 points [−1.16, 1.15]
versus verified training. Fitting the expected
loss over permutations gained 1.03 points
[0.18, 2.05] on average over both caps and
reduced wrong submissions by 0.69 points.
The effect need not be specific to failures.
Moving the same mass to successful requests
tied the visible version on average.

| Smoothing target and location | 10k solve | 4+ | Wrong | 100k solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| None | 71.82% | 61.06% | 15.81% | 74.91% | 67.26% | 17.87% |
| Initial shuffle | 72.51% | 61.06% | 15.81% | 75.95% | 69.03% | 16.84% |
| Mean across fresh shuffles | 71.27% | 59.65% | 16.43% | 75.40% | 68.50% | 17.32% |
| Mean target, achieved goals | 72.85% | 61.95% | 15.12% | 75.95% | 69.03% | 17.18% |
| Mean target, visible requests | 72.51% | 61.06% | 15.46% | 75.95% | 69.03% | 17.18% |
| Verified prior on failures | 71.82% | 60.18% | 16.15% | 76.29% | 69.03% | 16.84% |
| Mean target on successes | 72.16% | 60.18% | 15.46% | 76.29% | 69.03% | 16.84% |
| Global scaling | 71.13% | 60.18% | 16.84% | 74.91% | 68.14% | 17.53% |

* Fresh permutations ranged from 70.79% to
  71.82% at 10k and 74.91% to 75.60% at
  100k. The chance of changing the submitted
  program relative to the reference averaged
  6.46% and 7.77%. The expected loss is
  ordinary cross-entropy on successes plus
  one extra distribution per eligible rejection.
  Every such distribution is the average of
  the normalized counts from the wrong programs.
  It is the objective that is averaged before
  fitting. The fresh permutation row averages
  outcomes after separate fits.
* The primary expectation fit beat fresh shuffles
  by 1.07 points [0.25, 1.99] and global scaling
  by 1.37 [0.35, 2.63]. Against the same target
  on successes it gained only 0.17 [−0.78, 1.02].
  Using just visible requests gained 0.86 points
  [0.17, 1.85] over the original. Compared
  with applying those targets on successes
  it gained 0.00 [−0.90, 0.74]. No evidence
  yet for the location of the extra lessons.
* The visible rule raised mean entropy relative
  to baseline by 12.88% on failed requests
  and 7.37% on verified requests. Scaling the
  original weights to 85.68% raised them by
  9.02% and 10.93%. Earlier submissions,
  attempts and fits reproduced, and all
  grades replayed. Intervals pair by generator
  with budgets and draws together. Training
  tune has been used repeatedly. No claim
  about cost or generalization.

[Figure](../reports/learning-value-20261221/uncertain-after-error.png).
See `launch/d28cqgrid.py`, `d28cq-results.json`
and `d28cq.log`. The wall-clock timer on one
shuffled control jumped. The monotonic receipt
used by the driver recorded 1.78 s. This study
did not use timing to choose a learner.
2026-12-29 Pacific.

## Before testing the softened policies on excluded sources

Test whether the improvement on training tune
holds when every policy has a different library
and vocabulary. Use the 100k verified practice
complements from the public fit, with selective
verification, one-pass prices, PCG and 96
functions. Reconstruct each practice fit. Only
its own extra training pairs can supply achieved
outputs and only to that method.

* Keep both fixed attempts, 10k and 100k,
  ordinary cache and lazy scheduling, lifted
  actions, join refinements and a 10% reserve.
  Regrade separately. Use the same expected
  target for the achieved request as primary.
  Also test the visible rule, the verified prior
  on failures, the failed-path average on
  successes and per-fold global reduction of
  logits as before. Add a control requiring
  no operations from wrong paths. Put the
  verified prior on verified requests at
  the same total extra mass. This tests
  ordinary smoothing alone. Check the
  full distributions against the earlier
  procedure where applicable.
* Predict a smaller positive solve gain.
  Pair by generating program and keep the
  budgets together. Report incorrect answers
  and work on shared successes. First test
  transfer on the nominal budgets with one
  timing per cell. Require mean solve at
  least 0.30 points above the original, no
  loss on either limit, a positive average
  4+ change and no increase in average
  wrong answers before paying for the full
  timing comparison. Follow the primary,
  the visible version and the verified
  prior on failures in that order. Also
  measure a simpler smoothing control if
  it meets the same test. Do not credit
  a strategy specific to mistakes until
  it beats that control.
* Any survivor needs fresh training and
  deployment timings including the price
  of the extra questions. Cover the more
  expensive method on CPU and elapsed with
  extra search, and require a positive paired
  lower 95% solve bound at covered cost
  with no loss at 4+ before considering dev.
  No locked test. Prefix `d28cr`.
  2026-12-29 Pacific.

## The smoothing gain disappears on excluded sources

**Keep the original fit.** The primary rule
gained 0.02 points [−0.38, 0.43] averaged
over both limits. At 4+ it lost 0.07 points
[−0.85, 0.72]. Every softened policy lost
some solves at 100k, and none reached the
0.30-point mean threshold. Stop before a
full timing or dev comparison.

| Smoothing target and location | 10k solve | 4+ | Wrong | 100k solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| None | 70.87% | 53.65% | 15.64% | 75.74% | 61.52% | 17.29% |
| Mean target, achieved goals | 71.12% | 53.79% | 15.49% | 75.55% | 61.24% | 17.44% |
| Mean target, visible requests | 70.97% | 53.37% | 15.49% | 75.40% | 60.81% | 17.58% |
| Verified prior on failures | 71.16% | 53.51% | 15.25% | 75.69% | 61.10% | 17.29% |
| Mean target on successes | 71.21% | 53.65% | 15.34% | 75.69% | 60.96% | 17.39% |
| Verified prior on successes | 71.21% | 53.65% | 15.34% | 75.69% | 60.96% | 17.39% |
| Global scaling | 70.97% | 53.51% | 15.73% | 75.65% | 61.24% | 17.29% |

**The target on successes cancels algebraically.**
For a fixed intercept b and centered inputs x,
adding the same target distribution q to every
row adds a cross-entropy term with logits
`b + xW`. Its only target-dependent part is
`−Σᵢ qᵀ(b + xᵢW)`, constant in W because
`Σᵢ xᵢ = 0`. Only the extra mass matters in
this comparison. The maximum difference between
the fitted weights for the two targets was below
2 × 10⁻¹⁴. The decisions and attempts reproduced
exactly. Treat these rows as a single control.
The cancellation need not hold on failed rows
because their mean input can differ.

The achieved-goal rule needed 2.03% and 0.11%
more attempts on shared successes. Summed search
CPU changed by −1.06% and +2.08%, summed time
by −0.67% and +2.06%. Single timings exclude
training. Reproduced each complement's fitted
weights and the reference 100k programs. Only
training inputs from that complement supplied
new examples. Independently regraded all
submissions. Intervals pair by source across
both caps.

[Figure](../reports/learning-value-20261221/uncertainty-transfer.png).
See `launch/d28crgrid.py`, `launch/d28cncore.py`,
`d28cr-results.json` and `d28cr.log`.
2026-12-29 Pacific.
