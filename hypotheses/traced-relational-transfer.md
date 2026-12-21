# Can the search policy learn from relations alone?

## Prediction, 2026-12-21 Pacific

**Predict the next operations from how symbols recur.** Ignore
the identities, numerical values and meanings of all the atoms.
A consistent bijection on atoms should leave the policy's
prediction unchanged. This tests the dependence of
[ungraded search](traced-stream-learning.md) on features tied to
a particular language. Keep the executor and the actual examples
unchanged. The executor still knows the language.

[The relational bottleneck](https://arxiv.org/abs/2309.06629)
motivates separating relationships from object attributes.
Here a small fixed set of statistics feeds the same trained
linear classifier. This is a cheaper alternative to
[executing learned questions](traced-learned-probes.md).

1. Treat an example as trees with opaque leaves. Try structure
   (arity, depth and size), equality (overlap and multiplicity),
   and relative position (alignment and shared local order).
   Start with sizes, distinctness and overlaps, then include
   end points, sequence adjacency and within-column variation
   over examples. Aggregate by mean, dispersion and extrema.
   Include a control with only shape and no leaf relations.
   Test invariance under atom renaming directly. No feature
   named for an operation or a special constant. For a separate
   check, allow comparisons in a total order or add a block of
   relational statistics to the existing features.
2. Fit on the same ungraded submissions and compare to the
   regular policy, global frequencies and fixed search. Keep
   the ungraded functions and regularization 16. Use the
   50k and 10k tune budgets first, then 20 ms including all
   feature and prediction cost. If the representation is much
   weaker try regularization 4 or 64 or halve the scale of
   an added block. If the effect is competitive check the
   pooled excluded groups, then training only on KodCode.
   Train the library and estimator anew in each fold.
3. Predict that dropping the semantics retains at least 70%
   of the improvement over fixed at 10k and 50k on tune,
   positive on 4+ steps, with no more than 10% additional
   cost over the ordinary learner. Require the same fraction
   on held-out groups and positive transfer to other sources.
   Count it as a replacement only if within one point on
   both budgets and 20 ms. Only a separate registration may
   test dev. If it survives, try the whole system with equal
   initial prices, the same stream updates and no labelled
   teacher. Replay answers independently. Evidence under
   `checkpoints/traced-open-20261220/` in the main checkout.

## What survives a renaming?

**Most of the improvement in solve rate survives. The first
anonymous representations cost more than predicted.**
Keep the same ungraded solutions and discovered functions
for the learned variants. Only change the final estimator.
The original stream that supplied these training paths still
used the standard features and the standard starting table.

| Encoder | 10k | 50k | 4+ at 50k | CPU s at 50k | 20 ms |
|---|---:|---:|---:|---:|---:|
| Fixed costs, original language | 60.48% | 66.67% | 49.56% | 9.83 | 60.48% |
| Global frequency | 65.98% | 69.42% | 55.75% | 9.07 | 64.26% |
| Standard features | 69.07% | 72.16% | 61.06% | 7.32 | 69.07% |
| Shape only | 69.07% | 70.79% | 57.52% | 8.69 | 67.35% |
| Sets | 69.42% | 71.82% | 59.29% | 8.46 | 67.70% |
| Sets and endpoints | 68.04% | 71.82% | 59.29% | 8.30 | 67.70% |
| Also adjacency and position | 68.38% | 72.16% | 60.18% | 8.17 | 67.35% |
| Also total order | 69.42% | 72.51% | 62.83% | 7.49 | 68.04% |
| Standard and anonymous | 69.76% | 72.51% | 61.95% | 7.08 | 69.42% |

Shape, sets and position passed a consistent renaming check
on 100% of training inputs outside tune. Position matches the
full solve improvement at 50k but costs about 12% more CPU.
Sets retain over 90% of the improvement at both caps.
Allowing only order beyond equality reduces the CPU gap to
about 2%, with the advantage on 20 ms still going to the
standard features. The combined representation costs the
time for both encoders. No clear gain. All grades agree.
See `launch/{name-free.sh,rel.py}`, `ra-*.json`,
`ra-consistency.log`, `ra-*.npz` and `audit-ra.json` in
the experiment directory.

### Simpler encoders and an independent check

First test penalties 4 and 64 as well as the default 16 on
the sets and position representations. Compare a minimal
total-order variant, adding only monotonicity, extremum
agreement and order to sets. A simpler encoder can also use
statistics of how the input and output alphabets repeat
*across* examples. Test shared and novel fractions and
invariance of the intersection, union and size. Check
the order encoders with strictly increasing changes of
coordinates. Repeat control timings. Keep a fully anonymous
variant for a comparison even if it only meets the accuracy
criterion. Prefer the cheapest one within a point of the
standard model at 50k and 10k. Try to replace the standard
representation with a simpler one if closer to the time
target. Confirm on the held-out groups and KodCode transfer,
retaining the original 70% of improvement and 10% cost
criterion. Use only shown inputs and outputs. No adjustment
on dev.

## Sharing symbols across examples

The comparison of inputs and outputs within one pair leaves
out information. For example, whether every output introduces
the *same* new symbol survives renaming. Add the size of the
union and intersection relative to the participating sets and
flags for identical sets or sizes. Apply this to each of the
input, target, shared, missing and introduced sets. A separate
version permits a total order on leaves, using monotonicity
and comparison or agreement on the extrema. It ignores the absolute
values of the leaves.

| Encoder, penalty if changed | 10k | CPU s | 50k | CPU s | 20 ms | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 60.48% | 3.03 | 66.67% | 10.00 | 60.82% | 2.68 |
| Standard | 69.07% | 2.72 | 72.16% | 7.75 | 68.04% | 1.82 |
| Sets | 69.42% | 3.04 | 71.82% | 9.11 | 68.38% | 2.04 |
| Sets, 4 | 68.73% | 2.86 | 71.82% | 7.95 | 68.21% | 1.97 |
| Sets, 64 | 68.73% | 3.11 | 71.13% | 8.83 | 66.67% | 2.10 |
| Position, 4 | 67.70% | 3.00 | 71.82% | 8.14 | 67.53% | 2.03 |
| Position, 64 | 68.73% | 3.23 | 71.82% | 8.87 | 67.53% | 2.15 |
| Across examples | 69.76% | 2.92 | 72.16% | 7.84 | 68.38% | 1.95 |
| Simple order | 69.42% | 2.80 | 72.85% | 7.72 | 69.42% | 1.97 |
| Both | 68.73% | 2.78 | 72.16% | 7.44 | 68.73% | 1.93 |
| Position and order | 69.42% | 2.96 | 72.51% | 7.57 | 68.73% | 1.99 |

20 ms values average both run orders and also cap attempts
at 50k. Every anonymous encoder tested agrees under the
renaming. Order-based encoders agree under the increasing
coordinate change. All regrades agree, no late program
counted. See `launch/{simple-relations.sh,relb.py}`,
`rb-check.log`, `rb-*.json`, `rb-*.npz` and `audit-rb.json`.

Keep the comparison across examples as the primary anonymous
candidate. At 50k it has the lowest solver CPU cost among
fully anonymous variants within a point of standard. Keep sets with penalty 4 as
the simpler control, which is slightly cheaper at 10k. Use
both features plus order for the cheapest order-based variant
and simple order for the best tune score. Compare with
standard, global frequency and fixed search under the
held-out protocol above. If an anonymous learner passes
the transfer screen, check the full loop with uniform
initial prices. The previous submissions still depend on
the standard encoder in this held-out test.

## Holding out the generating program

**Anonymous relations retain more than 90% of the gain** at
both deterministic budgets on excluded groups. Each fold
gets its own training searches, vocabulary and fit. The
learner uses the same earlier ungraded submissions for
all feature comparisons within that fold, and the group
that produced a request cannot teach its own prices.

| Predictor | 10k | 50k | 4+ at 50k | 50k CPU s | 50k wall s | 20 ms |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, original language | 60.20% | 67.17% | 46.77% | 63.71 | 67.03 | 59.47% |
| Frequency with functions | 65.81% | 71.70% | 54.92% | 64.05 | 67.36 | 64.69% |
| Standard | 70.48% | 73.70% | 57.87% | 53.66 | 56.40 | 69.46% |
| Sets, penalty 4 | 68.83% | 72.82% | 56.04% | 59.00 | 62.11 | 68.19% |
| Across examples | 69.51% | 73.36% | 56.60% | 58.56 | 61.61 | 68.44% |
| Simple order | 69.26% | 73.16% | 56.74% | 56.56 | 59.59 | 68.44% |
| Across examples and order | 69.65% | 73.21% | 56.46% | 56.32 | 59.28 | 68.83% |

Relative to fixed search, anonymous relations across examples
give +9.30 points [7.61, 11.04] at 10k and +6.19 [4.57, 7.85]
at 50k, retaining 90.52% and 94.78% of the gain of standard
training. The gains on longer tasks are +15.03 [11.72, 18.43]
and +9.83 [6.63, 13.10]. With the functions held fixed they
add +1.66 [0.49, 2.81] over frequency at 50k. Relative to
standard the additional CPU is 4.26% and 9.12%, the additional
summed wall is 3.68% and 9.23%. At 20 ms the 1.02 point gap
to standard just misses the replacement criterion.

| KodCode training, other sources | 10k | 50k | 20 ms |
|---|---:|---:|---:|
| Fixed | 73.80% | 79.72% | 74.37% |
| Frequency | 80.56% | 82.54% | 80.85% |
| Standard | 81.97% | 85.07% | 81.41% |
| Sets, penalty 4 | 82.54% | 85.07% | 81.69% |
| Across examples | 83.38% | 85.35% | 81.97% |
| Simple order | 82.54% | 85.35% | 80.56% |
| Across examples and order | 83.66% | 85.63% | 82.82% |

Across examples adds +5.63 [2.74, 8.73] over fixed and
+2.82 [0.57, 5.22] over frequency at 50k in this source
transfer. The longer slice is sparse with no difference
among methods. CPU is 11.41% higher and wall 11.33% higher
than standard at 50k, exceeding the target here. Keep the
default. All grades replayed, and late returns received
no credit. See `launch/{relation-holdouts.sh,relb.py,pairfold.py}`,
`rc*-*.npz`, `rc*-*.json`, `rc-grouped.json` and
`audit-rc*.json` in the same directory.

### Follow-up on the short deadline and uniform prices

Because the 20 ms gap is close to the threshold, repeat
the fixed, standard and anonymous comparisons in rotated
order. Report the mean and range, leaving the initial test
above. The other-source cost and the first reading stand.

The anonymous policy passes the transfer screen but its
training paths still depended on the earlier learner. As
planned, now start with equal prices. Fit from only the
observed leaf relations and the learner's own first answers.
Use first encounters only at 50k. Include the ordinary refit,
the [fixed-size update](traced-stream-statistics.md) and the
refit with discovered functions. Compare each to the same
update on standard features. Check against both starting
tables and plain counting. Compare whole CPU and elapsed
including the fits. If the anonymous learner beats its
uniform control on both solve rate and cost, repeat orders
1 and 2, and evaluate the amount of its improvement explained
by frequency alone. Keep the 70% retention criterion, compare
paired intervals by group, and weigh the simpler update first.
No test or dev selection.

### Before freezing the anonymous encoder for dev

On the first equal-price training order, the anonymous ridge
learner reaches 69.07% vs 69.02% for standard ridge and
62.93% for keeping the equal costs. The updater stores
0.319 MiB of numerical statistics vs 0.613 MiB. With
discovered functions both representations reach 70.04%.
These are training-stream scores only. Finish the repeats
as planned.

Freeze the anonymous ridge predictor at the halfway point
of each order. Evaluate on the same traced dev inputs as
the fixed-size learner, including all feature and inference
work. Also evaluate the anonymous refit with functions.
Compare both with the starting uniform and the given fixed
prices, plus count-only and standard ridge fitted on the
same order. Report the warm solver and whole evaluation
job separately. The cost of acquiring each model is measured
on the training stream.

* Require identical predictions when the numerical leaves
  are renamed consistently. The execution language can
  still perform arithmetic. Test the maintained encoder
  against the isolated pilot and reproduce both the
  parameters and the trained vocabulary from the stored
  ungraded submissions on order 0.
* Primary is 20 ms at 50k attempts, with alternating order
  and reversed repetitions per order. Secondary at 50k without
  the deadline. Pair by generating program across runs.
  Require a positive 95% interval vs the given fixed
  prices and positive gain on 4+. Expect the anonymous
  ridge learner to retain 70% of the standard learner's
  gain over these fixed prices, and stay within 10% of
  the latter learner's solver costs. Compare to counting
  alone at both limits. Require lower or equal cost for
  any compute advantage. All models are frozen, all
  answers regraded independently. No locked test.

### Give counting a little more search

The first uniform stream gives 66.34% with frequency alone
and 69.07% with anonymous ridge, a gain of +2.73 points
[1.76, 3.71]. Counting is slightly cheaper (ridge uses
0.45% more total CPU and 0.83% more elapsed). Relative to
the stronger given initial table kept fixed at 50k, the
uniform-start ridge solver gains +1.90 points but spends
31.55% more CPU and 19.05% more elapsed. The gain over the
equal starting table already covers both clocks, saving
26.23% and 15.61% respectively. The full comparison
across orders is still pending. All regrades agree. See
`rd0-pairs.json`, `rd0-*.monotonic.json` and `audit-rd0.json`.

For the direct comparison of ridge to counting, give
counting 6.25% more attempts in fresh streams over all
orders, then 12.5% or 25% if required to cover both total
costs. Reuse the [typed-list comparison](search-learning-across-machines.md#what-counting-alone-explains)
rule. Report the first cap that covers both. Require positive
95% intervals and positive 4+ change to credit the extra
features on traced. Compare to the fixed standard table
at 75k and 100k too, using the earlier timing controls.
This distinguishes an advantage over learning only the
frequency distribution from recovering the human prior.

## Timing repeats and a shared implementation

The initial short-clock difference was sensitive to the
order of the runs. On pooled excluded groups at 20 ms the
rotated means are 59.91% fixed, 69.36% standard and 68.39%
anonymous. The latter varies from 68.29% to 68.44% and
improves over fixed by +8.48 points [6.84, 10.17]. Relative
to the standard encoder the change is −0.97 [−1.90, −0.05].
This gets inside one point by the mean but leaves a real
possibility of a larger loss. For KodCode training and other
sources the corresponding rates are 74.46%, 81.60% and
81.78%. All answers replayed. See
`launch/{repeat-relations.sh,repeats-relations.py}`,
`rj-repeats.json` and `audit-rj*.json`.

The [maintained stream](../experiments/traced_fragments/stream.py)
now accepts `--stream-relations` and saves the encoder choice
in the model. Training features agree with the pilot on
100% of the checked non-tuning training inputs. Rebuilding
the first order from its submissions reproduces 100% of
the parameters for anonymous ridge, the ordinary refit
and the refit with functions. This supplies the order 0
frozen models with the same encoder marker. The
[adapter](../experiments/traced_fragments/policy.py)
passes the rename check including examples with shared
new symbols. See `launch/relational-replay.py`,
`relational-port.json`, `adapter-check.log` and
`rd0-x*-port.npz`.

## Learning from anonymous relations on first encounters

**The question matters beyond action frequency.** Without
shown numeric identities, order or arithmetic in the predictor,
the [shared relation features](../experiments/relational_features.py)
retain 96.58% of the usual ridge improvement over the equal
starting table. Stable action IDs and an executor that handles
real values are still needed. The ungraded streams below have
identical group orders and no tuning groups. Rates average
across orders and include the period before the first update.
CPU and elapsed are for the entire process.

| Update from equal prices unless marked | Solved | 4+ | Second half | CPU (s) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| Stay equal | 62.93% | 43.68% | 61.81% | 173.81 | 34.17 |
| Count actions | 66.42% | 48.55% | 66.51% | 126.47 | 28.31 |
| Count actions with 6.25% extra search | 66.57% | 48.78% | 66.71% | 130.00 | 28.85 |
| Ridge, standard features | 69.57% | 51.97% | 70.86% | 126.33 | 28.37 |
| Ridge, relations | **69.35%** | **51.17%** | **70.30%** | **127.13** | **28.51** |
| Refit, standard features | 69.05% | 52.15% | 70.01% | 122.19 | 28.68 |
| Refit, relations | 69.09% | 51.59% | 69.94% | 122.82 | 28.47 |
| Refit with functions, standard | 69.85% | 52.76% | 71.61% | 124.30 | 29.01 |
| Refit with functions, relations | 69.91% | 52.67% | 71.61% | 125.75 | 29.07 |
| Given table, fixed | 67.17% | 46.77% | 66.42% | 96.84 | 24.02 |
| Given table, 50% extra | 68.44% | 48.88% | 67.69% | 118.04 | 26.76 |
| Given table, 100% extra | 69.80% | 51.83% | 69.03% | 135.29 | 29.09 |

At 50k attempts the anonymous learner gains +6.41 points
[5.22, 7.62] over the same starting prices, at 26.86% less
total CPU and 16.59% less elapsed. Compared with counting at the same
budget, ridge costs 0.52% more CPU and 0.70% more elapsed. Giving it 6.25% more
attempts covers both costs on every order. Against that
stronger control ridge gains +2.78 points [2.02, 3.56]
overall and +2.39 [1.19, 3.61] on 4+, at 2.21% lower CPU
and 1.20% lower elapsed. Intervals pair by source across
orders. [Typed lists](search-learning-across-machines.md#what-counting-alone-explains)
did not clearly pass the same test of conditioning.

The standard learner is slightly ahead, with a change of
−0.23 points [−0.76, 0.30] going to relations. Anonymity
adds 0.63% CPU and 0.48% elapsed. At a cost covering the
anonymous model, keeping the given table through 100k
is competitive (change −0.45 [−1.59, 0.67]). Anonymity
does not remove the cost of starting without a good prior.
All submitted answers agree on independent replay, including
the incorrect 22.10% of anonymous ridge submissions. No
grade enters training.

See `launch/{opaque-stream.sh,opaque-orders.sh,pool-rd-shuffles.sh,streamreport.py}`,
`rd-shuffles.json`, `ri-checks.json`, `rd*-*.monotonic.json`,
`ri*-count.monotonic.json` and `audit-{rd0,rd1,rd2,ri}.json`
in the same directory.

## Transfer of the halfway snapshot

**A smaller predictor suffices for much of the gain but misses
the 70% retention target at 20 ms.** The anonymous predictor
learns from the relations between examples, with no numeric
magnitudes or action semantics. It uses 48.03% less numerical
training state. Its 66.19% retention compares the gains of
both models over the given fixed table. Using only the attempt
cap gives 80.49% retention. All models start from equal
prices except the fixed table. The models and extraction
rules were frozen before this comparison.

| Traced dev | 20 ms | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Equal prices | 41.19% | 15.83% | 54.83% | 28.67% |
| Given fixed table | 50.47% | 22.17% | 59.50% | 34.67% |
| Count only | 51.00% | 24.44% | 58.83% | 34.78% |
| Ridge, standard | 56.31% | 30.44% | 61.78% | 36.67% |
| Ridge, relations | 54.33% | 28.06% | 61.33% | 36.67% |
| Refit with functions, relations | 56.00% | 28.89% | 62.11% | 36.33% |

At 20 ms and a 50k attempt cap, anonymous ridge beats
fixed by +3.86 points [1.91, 5.92], +5.89 [3.17, 9.05]
on 4+. Relative to counting it gains +3.33 [1.91, 4.89].
It trails standard ridge by 1.97 [0.82, 3.22] while using
2.53% more solver CPU and 2.60% more solver wall. The
version with an archive, refitting and function discovery
regains 1.67 points [0.21, 3.19] over anonymous ridge.
This changes both training and vocabulary.

Against the given table, anonymous ridge uses 6.62% less
solver CPU and 6.41% less summed wall. The full evaluation
cost increases 9.96% in CPU and 10.77% elapsed. Without
the deadline the advantage over that table is uncertain
(+1.83 [−0.15, 3.86]) at 39.06% more solver CPU and 40.29%
more solver wall. Against equal prices at 50k it gains +6.50
[4.26, 8.86] with 29.74% lower whole CPU and 27.19% lower
elapsed. Use standard features for the short deadline.
No locked test.

All grades replayed, with no credit for late responses.
Intervals pair by generating program over shuffled training
orders and rotated timings. The second clock comparison
was interrupted externally before the count-only cell for
order 1 ran. Preserved the logs, ran the remaining cells
with the same cap and included only completed jobs. See
[figure](../reports/traced-open-search-20261220/relations.png),
[usage](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs),
`launch/{opaque-dev.sh,finish-opaque-dev.sh,aggregate.py,plot-relations.py}`,
`interrupted-rx1-clock2-same/`, `rx-summary.json`, `rx*-*.monotonic.json`
and `audit-rx.json` in the same directory.
