# What does a solver need to keep from its history?

## Before testing, 2026-12-21 Pacific

**Prediction.** Starting every operation at the same price
and learning from first submissions is enough to recover
most of the conditional policy's transfer. A learner that
keeps a fixed amount of memory can stay within one point of
[replaying all submissions](traced-stream-learning.md) for
price learning. The question is whether a system can keep
learning in one pass without retaining earlier problems,
labels, answers or a specialized initial policy.

[Streaming discriminant analysis](https://arxiv.org/abs/1909.01520)
maintains class means and shared covariance. The linear part of
[RanPAC](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2793dc35e14003dd367684d93d236847-Abstract-Conference.html)
uses accumulated feature products. Here an occurrence of a word
in the solver's first answer is a noisy class label for the
problem. A problem may supply several labels. No hidden answers
or prior correctness checks enter the update.

- Compare the fixed price table with a uniform prior on the
  same operations. Use the regular price of an operation under
  the uniform distribution, rounded twice its log vocabulary
  size, and keep reads at their existing cost. Test the
  halfway and later policy on the same schedule, with and
  without updates. Compare to the existing stream with its
  prices alone. Retain the typed execution model and task
  features in both to isolate what the prior contributes.
  A shuffled initial table with the same histogram is a
  further stress test if the initial choices matter.
- Keep the sum and second moment of task features, feature
  sums by word and word frequencies. Estimate prices from
  a smoothed marginal plus a linear score. Try the class
  mean under regularized shared covariance, total covariance
  or a diagonal version. Try prior strengths 4, 16 and 64
  for the means, covariance shrinkage 5% or 25% toward the
  identity and temperatures from 0.5 to 2. Also check a
  linear regression to word counts or a single update to
  regularized log odds. Screen on **tune only** with the
  same submitted paths from the full price-only stream,
  fresh 10k and 50k runs. Compare against the full fit to
  the same submissions without any functions, a global
  frequency policy and fixed prices. If necessary compress
  the features to types, sizes, simple summary statistics,
  shared values and variation across examples. No identity
  features. No hyperparameter search on traced dev.
- Choose the simplest classifier within a point at 50k,
  positive vs fixed overall and on 4+ steps. Check held-out
  groups including training only on KodCode. Refit everything
  inside each training fold. Verify that one-pass accumulation
  reproduces the batch estimate and show the memory bound.
  If competitive, try learning online in the original stream
  and freeze this learner for confirmation. In the online
  comparison charge grouping, learning, search and grading.
  Use the same orders as the earlier stream. Record per-stage
  cost and accuracy. Compare 50k against 50k and 75k to
  100k fixed controls, extending as needed to cover both
  total CPU and elapsed. Look for +2 points over a fixed
  control that covers both clocks and a positive 4+ change.
  Compare to the existing learner with the same fixed
  vocabulary before attributing anything to the update.
- If the statistic costs too much performance, try an
  incremental discriminative update (regularized softmax
  gradient with per-parameter squared gradient scaling,
  without retaining past data). If none are competitive,
  keep the batch method. Regardless of the update, check
  the contribution of the initial table with the ordinary
  learner. Hold all deadlines and controls fixed for any
  later dev measurement and register that separately.
  Keep scripts, data digests and complete outputs under
  `checkpoints/traced-open-20261220/` in the main checkout.
