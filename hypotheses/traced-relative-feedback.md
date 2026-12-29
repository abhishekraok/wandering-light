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
