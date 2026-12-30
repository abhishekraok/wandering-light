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
