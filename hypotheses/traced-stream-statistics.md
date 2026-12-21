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

## What the initial prices buy

[Equal starting costs](../reports/traced-open-search-20261220/neutral.png)
remove a useful prior. The learner recovers much of it from
its own answers, with no grade feedback. Each source appears
in only one phase per order and each task is scored on its
first submission. The library learner improves from 61.90%
to 71.61% between the first phase and the last half. Those
are different tasks. The paired control on the final half,
with the same uniform costs frozen, gets 61.81%.

| Initial costs and update | First phase | All | 4+ | Last half | Total CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, fixed | 61.90% | 62.93% | 43.68% | 61.81% | 173.38 | 34.05 |
| Uniform, refit | 61.90% | 69.05% | 52.15% | 70.01% | 123.25 | 28.98 |
| Uniform, ridge | 61.90% | 69.57% | 51.97% | 70.86% | 125.63 | 28.30 |
| Uniform, refit with functions | 61.90% | 69.85% | 52.76% | 71.61% | 124.47 | 29.25 |
| Standard, fixed | 67.09% | 67.17% | 46.77% | 66.42% | 96.60 | 23.96 |
| Standard, refit | 67.09% | 70.68% | 53.56% | 70.83% | 101.25 | 25.80 |
| Standard, ridge | 67.09% | 71.26% | 53.89% | 71.61% | 107.75 | 25.88 |
| Standard, refit with functions | 67.09% | 71.65% | 54.73% | 72.79% | 108.45 | 27.34 |

The language, input read costs and features are shared.
A regularized linear update needs only the word frequencies,
the word by feature cross-products and the feature Gram
matrix. Each word in a submitted program adds one observation.
Treat its task features as evidence that this operation will
be useful on related tasks. Standardize from accumulated
moments and solve for a damped adjustment to log frequency.
The ridge learner uses 0.613 MiB of persistent numerical
statistics, independent of stream length. This bound is
for learning, excluding the scheduler, solver and audit log.

Relative to uniform fixed, learning both prices and functions
gives +6.92 percentage points [5.60, 8.25], including +9.08
[6.63, 11.62] on 4+ steps, using 28.21% less CPU and
14.09% less elapsed. Adding functions to the uniform refit
accounts for +0.80 [0.33, 1.28] and costs 0.99% extra CPU.
It still trails learning from standard costs by 1.80 points
[1.14, 2.47]. Randomly permuting the initial costs yields 56.33%
at the start and 67.87% over the stream with price updates,
2.81 points below starting from the standard table.

The uniform ridge update gains +6.64 [5.41, 7.88] on its
own starting table with 27.54% less CPU and 16.87% less
elapsed. It changes solve rate by +0.52 [−0.11, 1.16] and
CPU by +1.93% vs the price-only refit. On standard initial
costs, ridge is +0.58 [0.00, 1.18] vs replaying answers
and uses 6.42% more CPU. Keep the fixed-memory option for
its storage property. At 50k the standard ridge learner
beats standard fixed at 75k by 2.83 points [1.79, 3.88],
saving 8.72% CPU and 3.30% elapsed. Against fixed at 100k
it gains 1.46 [0.40, 2.51], saving 20.36% and 11.01%.

All grades verified and all update digests match only earlier
submissions. Paired 95% intervals group repeats of a source
across orders. Timings include source grouping, search,
training and grading. The standard function learner's first
order uses the earlier run, so prefer the comparison within
equal costs for timing. See
`launch/{neutral-orders.sh,statstream.py,readstream.py,plot-neutral.py}`,
`sn*-pairs.json`, `sn*-*.json`, `audit-sn*.json`, `pl0-learn.json`,
`audit-pl0.json`, `pl-pairs.json` and `plot-neutral.log` in
the same checkpoint folder.

### Reproduction with only shown data

The [integrated learner](../experiments/traced_fragments/stream.py)
and [runner](../experiments/traced_fragments/run.py) reproduce
both uniform-start pilots from order 0 on training inputs
stripped of hidden examples, descriptions and reference
solutions. Operation paths, expanded programs, stage labels,
attempts, executions and join attempts agree on 100%. All
learned parameters, including the induced vocabulary where
applicable, are identical. Only the original full-data
regrades supply scores. The unchanged grouping index is
visible to the scheduler. This checks for hidden-label dependence. See `launch/{validate-work-and-memory.sh,nv.py,proof.py}`,
`display-only.jsonl.gz`, `nv-*.json` and `nv-reproduced.log`.

## Frozen transfer from fixed-size updates

**Starting costs matter early, but have little detectable
effect on what the ridge learner transfers.** The ungraded
learner uses exactly the model acquired by halfway in each
order. With a 20 ms limit it gets 56.44% coming from equal
prices and 56.22% from standard prices. The change to standard
is −0.22 points [−1.33, 0.86]. Without a deadline it is
−0.33 [−1.39, 0.66]. This is dev on the same language with
the same features and read costs. See the
[fixed-memory figure](../reports/traced-open-search-20261220/fixed-memory.png).

| Prior and update | 20 ms mean | Range over orders | 50k mean | Range over orders |
|---|---:|---:|---:|---:|
| Equal, fixed | 40.94% | 40.50–41.33% | 54.83% | 54.83–54.83% |
| Equal, ridge | 56.44% | 56.00–57.00% | 61.78% | 61.00–62.33% |
| Equal, refit | 57.00% | 56.67–57.33% | 60.94% | 60.33–61.50% |
| Equal, functions | 56.94% | 56.33–57.67% | 62.39% | 62.17–62.50% |
| Standard, fixed | 50.50% | 50.33–50.67% | 59.50% | 59.50–59.50% |
| Standard, ridge | 56.22% | 56.00–56.33% | 61.44% | 60.17–62.17% |
| Standard, refit | 56.44% | 56.00–57.17% | 61.33% | 60.00–62.17% |
| Standard, functions | 57.44% | 56.83–58.67% | 62.56% | 61.50–64.17% |

The equal-start ridge learner beats equal fixed by +15.50
points [12.40, 18.81] at 20 ms. On 4+ steps it moves from
15.67% to 30.56%. It takes 22.58% less solver CPU, but
7.16% more whole-job CPU. Against standard fixed the change
is +5.94 [3.68, 8.35], +8.11 [4.93, 11.88] on 4+.
It saves 8.62% solver CPU, 8.60% summed solver wall and
37.95% of executions. The whole evaluation including startup
and grading costs 13.71% more CPU and 13.00% more elapsed.

At 50k without the deadline, equal-start ridge gains +6.94
[4.58, 9.48] over equal fixed. It saves 34.08% solver CPU
and 34.04% summed wall, also 30.03% and 28.10% on the
whole job. Against standard fixed the gain is +2.28
[0.11, 4.52] at **37.74% more solver CPU**.
Against the equal-start refit the changes are −0.56
[−1.64, 0.50] at the deadline and +0.83 [−0.06, 1.81]
without it. There is no clear lead over replaying answers.
The reason to use the moments is their fixed size.

The deadline comparisons also cap attempts at 50k. Timed
order varies with training shuffle, so the range includes
both effects. All results regrade identically. No late
answer counted. Intervals resample sources across orders
together. Training is charged in the stream comparison
above. These are warm solver results on previously used
dev. See `launch/{frozen-constant-memory.sh,aggregate.py,plot-fixed-memory.py}`,
`ns-*.json`, `ns-summary.json`, `audit-ns.json` and
`ad-groups.json`. No locked test.

## Can the learner run without knowing the length of the stream?

**Prediction, 2026-12-21 Pacific.** A fixed fraction of a
finite experiment can be a long time to wait before learning.
Use the quantity of evidence from answered requests as a
clock. The first update may be worse on its own, but it could
make the next period more productive. The pilot compares the
same [fixed-size estimator](../experiments/traced_fragments/stream.py)
on first encounters only. An external scheduler still prepares
the stream and keeps related problems together for measurement.

* Use equal initial prices and, separately, the standard
  ones. Update after seeing as many priced actions in
  submissions as there are choices in the vocabulary, then
  each time that threshold doubles. Inspect progress between
  complete groups in small parallel batches. Include a simpler
  schedule based only on the number of source groups seen.
  Give it a first update at one quarter of the vocabulary
  size and double from there. No data from future problems
  or their difficulty enters either schedule. Charge updating
  the statistics on the final half as well, as the stream
  could continue. No other changes, no grades or restarts.
* Use 50k proposals and the same seed 0 order outside tune.
  Compare to fixed search and the ordinary horizon-dependent
  ridge schedule from the same prior. Look for more accurate
  answers early and at least half a point on the whole stream
  without increasing either total CPU or elapsed. Check the
  cumulative action statistic, the order of every fit and
  the grades independently. Check the same rule on other
  orders for positive results. Compare by source and require
  a positive 95% interval and positive 4+ change to claim
  an improvement over the finite-horizon learner.
* Even if both schedules miss the improvement gate, retaining
  the gains over fixed within one point and 10% of both
  clocks of finite-horizon ridge makes a schedule interesting
  as a simpler operating assumption. Prefer the group schedule
  if close. If this works test it on the [other
  machine](search-learning-across-machines.md), using only
  the discovery stream. This is a check on the learning
  procedure, without a dev or locked-test evaluation.

## Earlier updates help from an equal start

**Begin early when the initial policy is weak.** With
equal initial costs the [doubling schedule](../experiments/search_prices.py)
moves 69.57% to 70.73%, +1.15 points [0.66, 1.64]
over the horizon-dependent learner. It saves 3.13% total
CPU and 0.98% elapsed. All differences use unrounded rates.
This is the first-encounter training stream across shuffles.
The learner sees its submissions, including wrong ones, and
never the grades. The benchmark still groups and orders
requests in advance. The learner need only see the stream
up to its current batch.

| Initial prices, rule | First quarter | Whole stream | 4+ | CPU (s) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| Equal, fixed | 64.05% | 62.93% | 43.68% | 173.81 | 34.17 |
| Equal, known length | 66.58% | 69.57% | 51.97% | 126.40 | 28.36 |
| Equal, doubling | **69.05%** | **70.73%** | **54.12%** | 122.45 | 28.08 |
| Given, known length | 70.02% | 71.26% | 53.89% | 110.47 | 26.37 |
| Given, doubling | 69.95% | 71.42% | 54.82% | 117.11 | 27.62 |
| Given, fixed with 50% extra search | 69.18% | 68.44% | 48.88% | 118.04 | 26.76 |
| Given, fixed with 100% extra search | 70.60% | 69.80% | 51.83% | 135.29 | 29.09 |

The equal-start gain is +2.47 [1.31, 3.69] in the first
quarter, +0.42 [−0.10, 0.95] in the second half and +2.15
[1.19, 3.15] for 4+ steps. Against equal fixed search,
learning adds +7.79 [6.47, 9.12] and saves 29.55% of CPU
and 17.83% of elapsed time. Against the stronger given
table at twice the attempt budget the change is uncertain
(+0.93 [−0.25, 2.09]) with 9.49% less CPU and 3.45% less
elapsed. The costs include updates on the last batch, ready
for future questions. Larger fixed controls use earlier
timings on the same machine.

With the given starting prices, doubling improves only
+0.16 [−0.37, 0.70] over the known-length learner and uses
6.01% more CPU and 4.73% more elapsed. This passes the
retention gate only. Relative to given fixed search at
100k the new learner adds +1.62 [0.50, 2.77] and saves
13.43% of CPU and 5.04% elapsed. Intervals resample
generating programs jointly across shuffles. Leave the
default unchanged. Use `--stream-doubling` with
`--stream-ridge` for unknown horizons.

On order 0 the first update under the new rule happens
at 3.46% of the stream instead of 12.50%. Waiting for
enough *actions* in the submitted programs first updates at
4.35%. That schedule reaches 72.04% from given and 70.43%
from equal prices, vs 71.89% and 70.58% for doubling on
groups. Checking action totals in small batches costs
32.13 s and 33.30 s elapsed vs 28.92 s and 28.10 s.
This misses the 10% threshold vs the corresponding
known-length controls at 27.42 s and 28.45 s. No further
runs on that schedule. The comparison changes the first
update time, the number of updates and where later updates
fall. It does not attribute the gain to a particular one.

All order, stage, training-prefix and independent replay
checks agreed. See [figure](../reports/traced-open-search-20261220/doubling.png),
[usage](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
and the same checkpoint directory under
`launch/{open-ended.sh,open-repeats.sh,horizon.py,checkhorizon.py,pool-hz-cost.sh,plot-doubling.py}`,
`hz*-stats.json`, `hz-cost.json`, `audit-hz*.json`.

### Replaying the shared scheduler

The [maintained runner](../experiments/traced_fragments/run.py)
reproduces 100% of the order 0 paths, grades, attempt and
execution budgets, update prefixes and final parameters
for both initializations. Independent grading agrees.
See `launch/{check-open-ended.sh,verify-ho.py}`,
`ho-verify.json` and `audit-ho.json`. On [typed function
chains](search-learning-across-machines.md#doubling-on-the-second-machine)
the same schedule keeps accuracy but costs more elapsed
time than the registered target.
