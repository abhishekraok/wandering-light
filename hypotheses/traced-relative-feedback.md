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
