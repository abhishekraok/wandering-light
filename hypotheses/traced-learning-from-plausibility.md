# Does learning what looks plausible improve the first answer?

## Before contrasting verified programs with all submissions

Most [remaining errors](traced-where-search-can-help.md)
are answers that fit what was shown. Try
changing the distribution before search.
For an action in a submitted program, the
probability of a successful program given
the action and request, relative to success
given the request alone, is a density ratio.
Its numerator predicts actions on successes.
Its denominator predicts actions on **all**
submissions. Both learners can use the same
searches. One action occurrence is one unit
of mass. A negative example needs no known
replacement to teach the denominator.

[Guidance](https://arxiv.org/abs/2207.12598)
motivates extrapolating the conditional
prediction away from a reference. Here
the contrast between two log-linear models
compiles down to one matrix. Compare
[preferences between specific answers](traced-relative-feedback.md)
and [the earlier retry rule](traced-unfinished-requests.md#can-an-unsuccessful-search-tell-us-what-to-try-less-often).

* Use the verified 100k PCG practice fits,
  training exclusions and separate tune run of
  the [feature comparison](traced-learning-from-activations.md).
  Compress every submitted trajectory with
  exactly the successful library. Use the same
  feature centering, scale, target mass and
  ridge penalty for both models. Reproduce the
  original weights. Report action prediction
  loss on verified searches excluded by source.
* Add the log ratio once to the original logits.
  Check half weight, the reference alone, the
  marginal frequency ratio, the conditional
  shift alone and a scalar sharpening fitted
  to the change in logits on the training
  requests. For a placebo shuffle outcome
  labels and repeat the contrast around the
  original verified predictions with the same
  vocabulary. No additional inference inputs.
* Use ordinary public search with 10% indexed
  reserve and affine completion at 25k and
  100k on tune. Check grades. Expect fewer
  wrong answers and at least 0.50 points
  mean solve gain. For a live comparison on
  excluded sources require this and a gain on
  4+ over the original, no more than 0.50
  points lost at either limit, and higher mean
  solves than simple sharpening and the placebo.
  Include the half weight as a predeclared
  alternative. A subsequent comparison must pay
  for both fits and any change in search time.
  No dev or locked test. Seed 894181, prefix
  `d28ic`. 2026-12-29 Pacific.

## Guidance loses at the shorter budget

![Forecasts on excluded sources and search on training tune](../reports/learning-value-20261221/pricing-what-only-looks-right.png)

**Keep the verified policy.** Adding the
log ratio lost 1.37 points at 25k and gained
0.34 at 100k. Sharpening alone gained 0.34
at both. Half weight averaged a gain of
0.17 points, below the target. Both guidance
settings lost on longer programs at 25k.

| Policy | Action loss change | Solved at 25k | Solved at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Verified | reference | 75.95% | 76.63% | 18.56% |
| All submissions | −1.24% | 74.23% | 75.26% | 19.59% |
| Add log ratio | +6.42% | 74.57% | 76.98% | 17.53% |
| Half weight | +2.71% | 75.60% | 77.32% | 18.21% |
| Frequencies only | +1.49% | 75.95% | 77.66% | 17.53% |
| Conditional term only | +5.55% | 75.26% | 77.66% | 17.87% |
| Sharpen | +0.33% | 76.29% | 76.98% | 18.21% |
| Shuffled | +2.45% | 74.57% | 76.29% | 18.56% |

* The model using every submission predicted
  the actions of successful practice programs
  on excluded sources better, with a relative
  loss change of −1.24% [−1.96%, −0.49%]. The
  actual search on training tune went the
  other way. This is a different population
  and the loss is conditional on having a
  verified path. It cannot substitute for
  measuring solve rate.
* Sharpening projected the change onto the
  centered original logits. The multiplier was
  1.085 on the tune model. The placebo added
  the contrast using a random subset with
  the same size as the successful subset.
  Response to either part alone depended on
  budget. Both lost 2.65 points at 4+ steps
  at 25k. No timing or dev comparison.
* Verified original path counts, feature scales,
  weights, compiled contrast and stored models.
  Regraded independently. Registration
  `00346354`, `d28ic-features.json`,
  `d28ic-frozen.json`, `d28ic-results.json`,
  `launch/d28icgrid.py` and `launch/d28icfit.py`.
  2026-12-29 Pacific.
