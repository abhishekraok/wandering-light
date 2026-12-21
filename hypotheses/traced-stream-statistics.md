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

## Fixed-memory estimates on the ungraded archive

**The full covariance matters.** On the same ungraded
training submissions, keeping feature sums for each operation,
frequencies and a single shared second moment uses 0.61 MiB
of double precision state. A streaming update and a batch
matrix product give identical rounded prices on all submitted
training tasks. Pricing is still a single linear prediction.
No programs need to be stored for this estimator.

Let `x` be features normalized using mean and scatter weighted
by total word occurrences. `C` is the mean outer product of
`x` with itself. For word `w` let `m` be its feature sum
divided by its count plus a shrinkage mass. The ridge score
adds `xᵀ(C + λI)⁻¹m` to its log empirical prior smoothed with
one extra occurrence per word. The discriminant score subtracts
a further `mᵀ(C + λI)⁻¹m / 2`. Within-class covariance removes
the smoothed between-class contribution from `C`. Both are
trained in the same fixed vocabulary with lifted operations.
Refitting uses either the original 40 accelerated steps or
the offline optimizer on exactly these labels.

| Price estimate on tune | 10k | 50k | 4+ at 50k |
|---|---:|---:|---:|
| Fixed table | 60.48% | 66.67% | 49.56% |
| Global frequency | 62.89% | 67.01% | 52.21% |
| Refit from history | 68.04% | 71.82% | 61.06% |
| Offline optimizer | 68.04% | 70.79% | 59.29% |
| Ridge, mass 64 | 68.04% | 70.79% | 58.41% |
| Total covariance, mass 16 | 67.01% | 71.13% | 61.06% |
| Total covariance, mass 64 | 67.35% | 71.13% | 60.18% |
| Within classes, mass 64 | 67.01% | 70.79% | 59.29% |
| Diagonal, mass 64 | 55.67% | 61.86% | 47.79% |

All displayed estimates use λ = 0.25 and unit scale.
The sweep of half and double logit adjustments at 10k
gives 67.70% at best. Replaying history during a one-off
fit used 1.54 CPU seconds, including extracting the features.
Updating moments once per problem took 1.46 s including
the same features, then under 0.01 s per readout. Extraction
is the main cost here. The overall compute question depends
on what searches these estimates trigger and whether a
refit is needed after every additional batch. The pilot
overlapped archive replay on disjoint cores. Measured
solver CPU was higher for the closest one-pass candidates.
Check again with fresh controls and confirm on excluded groups.
See `launch/{stat-fit.sh,stat-calibration.sh,statform.py}`,
`sa-fit.log`, `s{a,b,c}-*.json` and
`audit-{sa,sb,sc}.json` in the experiment directory.
All grades agree.

At 50k, halving the adjustment with total covariance and
mass 16 gives 71.48% at 11.27 solver CPU seconds vs
71.82% at 9.27 s for the full refit. The half-strength
ridge with mass 16 and λ = 0.05 gets 71.13% and costs
11.56 s. Keep these and the unit-scale total covariance
with mass 16 as the fixed-memory candidates for the
held-out check vs refit and fixed at 10k and 50k. The
full refit remains the compute reference. See
`launch/stat-cheap-repeats.sh`, `ss-*.json` and
`audit-ss.json`. Check timings again before crediting
a speed advantage to any arm.

## Holding out training groups

**The ridge update matches solve rate closely but searches
longer.** Each estimate sees only the ungraded price-only
stream of its own fold. The temperature adjustment multiplies
the feature-dependent score, leaving the prior alone.

| Held-out groups | 10k | 50k | 4+ at 50k | CPU vs refit at 50k | 50k across sources |
|---|---:|---:|---:|---:|---:|
| Fixed | 60.20% | 67.17% | 46.77% | +22.20% | 79.72% |
| Refit | 69.80% | 72.63% | 56.32% | — | 83.66% |
| Ridge, half strength | 69.26% | 73.06% | 56.32% | +15.45% | 83.94% |
| Discriminant, full strength | 68.63% | 72.28% | 54.78% | +28.09% | 85.63% |
| Discriminant, half strength | 69.22% | 73.02% | 55.34% | +18.22% | 83.94% |

Against refitting, the half-strength ridge estimate changes
solve rate by −0.54 points [−1.34, 0.25] and +0.44
[−0.34, 1.23]. Intervals resample whole source groups.
The discriminant trained only on KodCode gives +1.97
[0.28, 3.92] on other sources at full strength and costs
34.74% more solver CPU. All results are at fixed attempts
on low-priority cores during a different capped search.
Timings are indicative. Every regrade agreed. See
`launch/statistics-folds.sh`, `gy*-*.json`,
`gy-grouped.json`, `stat*-*.npz` and
`audit-gy*.json` in the same folder.

**Next.** Test the simplest competitive rule, half-strength
ridge, in the actual stream. Start with seed 0, both given
and flat initial prices. Compare with a normal refit in the
same vocabulary, the existing full stream with functions,
and a flat start followed by a full stream with functions.
Include a shuffled starting table as planned and fixed
50k, 75k and 100k controls. Repeat seeds for the competitive
regimes or if the interpretation depends on the shuffle.
Keep every price update strictly after its training prefix,
checking the log digest against the actual submissions.
Use the same question ordering and grade only independently.

## Starting from a uniform price table

**Learning still pays with no differentiated starting prices.**
On the first order, giving every operation the same cost
except for reads yields 62.93% fixed, 69.41% with ungraded
price updates and 70.04% with function discovery as well.
The last comparison with fixed gives +7.11 points [5.64, 8.62],
+10.11 on 4+ steps, 27.40% less CPU and 13.09% less elapsed
including learning. Against a uniform fixed table at 75k
it gains +6.19 [4.77, 7.66] and uses 39.98% less CPU and
23.55% less elapsed. The ordinary initial table still helps.
For price updates alone the ordinary start reaches 71.07%,
the uniform start 69.41% and a randomly permuted table
68.14%. These comparisons keep the language, read costs
and problem representation.

The fixed-memory update starts at the ordinary prices and
gets 71.07%, equal to refitting with 7.01% more total CPU
and 0.95% more elapsed. From a uniform start it gets 69.02%.
Against ordinary fixed at 75k the former is up 2.63 points
[1.37, 3.91] at 9.20% less CPU and 3.44% less elapsed,
but the improvement is only 1.27 [0.00, 2.53] over 100k.
These are paired intervals on generating programs for one
stream order. The regular learner reproduces the original
order exactly. Every training digest matches precisely the
earlier submissions. All answers regrade identically.
See `launch/{neutral-prices.sh,statstream.py,readstream.py}`,
`sn0-pairs.json`, `sn0-*.json` and `audit-sn0.json`.

Repeat with seeds 1 and 2. Use reversed and rotated orders.
Compare initial priors before any transfer and on the final
half, keeping the same grouping and full costs. Include
ordinary discovery from the same order, fixed and 75k/100k
controls as needed for the cost bracket. Report paired
intervals resampling generating programs jointly across
orders. Do not credit a speed benefit to the fixed-memory
method unless it beats refitting on both clocks.
Test the [role of features](traced-relational-transfer.md)
independently of the starting prices.

### What survives when the learner is frozen?

Use precisely the model acquired by halfway and apply it
without changes to traced dev. Keep the 50k cap and measure
with and without 20 ms including inference. Repeat deadlines
with rotated orders and average over placements. Check
independent shuffled training orders on the main comparison.
The primary contrasts are price-only with a uniform start
and ridge vs the same uniform starting table and vs the
standard fixed table. Include a refit on the same schedule
with the same initial costs. Also check ordinary starts with
ridge, and learning functions from uniform starts. These
models have all seen the same share of the training stream
within one order. No additional training on the final half.
Use paired intervals by source, including 4+ steps, with
variation across training orders reported separately.

Predict that the fixed-size update improves on its starting
table at both limits and saves at least 15% of solver CPU
and summed wall relative to the same start at 50k. Require
a positive interval overall and a positive change on 4+
before claiming a solve advantage. Compare the equal-start
policy against the stronger standard table and ordinary
refits in the same vocabulary. Distinguish any gain from
the advantage of knowing the initial costs. Training
overhead has already been charged for the stream and this
is a warm deployment comparison. Keep the whole-job
costs visible. No extrapolation to a new language.
