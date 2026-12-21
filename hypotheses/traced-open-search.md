# Can a search improve its own vocabulary at fixed compute?

## First comparison, 2026-12-20 Pacific

Beat the [learned word policy](traced-fragment-search.md#reproducing-the-documented-budgets)
on `stack_pbe_traced_v1`. The previous advance made a fixed library
task-dependent. Reusing adjacent word pairs did little. Neither the
quantity of solved programs nor a shorter description on the same
data establishes that an invention saves work on the next problem.

Use three training-only screens, in order of implementation cost.

- **Fewer functions.** Keep only the operations predicted useful from
  the shown I/O by the verified-solution policy. Set prices outside the
  top 32, 64 or 96 to the chart limit. Also try a soft cutoff adding
  six cost units below the top 64. Compare to a global ordering from
  the same training data. Preserve the original order inside ties.
  I expect pruning to buy speed at the risk of losing rare operations.
- **New functions.** Generalize repeated expression trees including
  repeated arguments, constants and nonadjacent operations into typed
  functions of up to two variables. Learn from verified training paths,
  rank by saved expression nodes across different problems and charge
  the library definition once. Test the leading 32 and 96 positive
  savings at a constituent-price discount of one half and with a
  conditional refit on the compressed programs. No training identifiers
  in the solver. Compare to the unmodified policy and check transfer
  beyond complete-program replay. I predict a larger effect on long
  problems than the [pair experiment](traced-fragment-search.md#do-pairs-of-operations-transfer-as-reusable-words).
- **Backward search.** Use an inverse of a short suffix to infer an
  intermediate goal, then look it up among the forward results. Keep
  the final 10% reservation. Compare current terminal joins, fixed and
  learned ordering of depth-two inversions in that same reservation.
  Charge probes and validation. Expect the learned ordering to beat
  both controls on longer tasks. Credit only its increment over the
  same structure with fixed ordering to learning.

The library trials adapt [DreamCoder](https://arxiv.org/abs/2006.08381),
[Stitch](https://arxiv.org/abs/2211.16605) and
[AbstractBeam](https://arxiv.org/abs/2405.17514). The inverse trial
uses [FlashMeta's witness-function idea](https://www.microsoft.com/en-us/research/publication/flashmeta-a-framework-for-inductive-program-synthesis/).
Use [compression progress](https://arxiv.org/abs/0812.4360) as a
hypothesis about what to keep learning. A function earns its place
only by improving *new* searches. A follow-up can allocate mining
compute to tasks where the cost to solve is falling.

### Measurement and decision

Reuse the train-only mine/tune split by source solution. Original
artifacts under `checkpoints/traced-replay-20261220/` are the
`clean-mine{1,2}.rows.jsonl` harvests and `clean-p2.npz` model.
New evidence below is relative to `checkpoints/traced-open-20261220/`
in the main checkout. No locked test, no world-v3 evaluation tasks.
No reference program, source, step band or grading feedback at
inference. The only example information is the shown pairs.

Compare on tune at 20 ms and 50k maximum attempts per problem, with
`--lift --joins .1 --timed-joins`. The outer deadline includes feature
extraction, proposals, native execution, cleanup and returning a
mark-28 program. Separate processes in series. Check deterministic
10k and 50k caps without a clock, including summed solve wall time and
CPU. For the inverse comparison add 100 ms. Baseline replicates set
the timing noise floor before selection. Mark incomplete grades
unscored. Check selected results by fresh Python grading.

For selection weight the step bands 0–1, 2, 3, 4–5 and 6–8 equally.
Training has little support for 9+, so show that band separately
where relevant. Screen for a ≥2 percentage point gain at 20 ms over
the current learned solver, above its same-policy replication range,
with nonnegative mean change across 4–5 and 6–8. Repeat finalists in
alternating order and require the median gain to clear the gate. For
inverse ordering require at least +1.5 points overall and +3 on 4+
over both controls at either deadline, above replicate variation.
Alternatively a cheaper method can pass by saving ≥25% in both
solver wall time and CPU at the same attempt cap with no drop in
balanced accuracy or on the longer bands. Match against extra
baseline work covering both measures before claiming efficiency.

Freeze any candidate and its comparisons in this record before dev.
Use separate training-group confirmation or disjoint-source refits
before attributing transfer to learning. On dev use ordinary solve
rate over all bands and paired resampling by source solution.
Report offline learning costs separately and also charge them to
a single dev pass. A negative trial stops on train.

## First screens

At b3b5f36 the 20 ms control's band-balanced score ranged from
60.33% to 61.86%, so the 2-point floor applies. At 10k it scored
65.79% balanced, at 50k 71.65%. The first and last columns below
give equal weight to the five supported bands. CPU is the sum over
solver calls. No ungraded rows.

| Policy on tune | 20 ms balanced | 10k balanced | 10k CPU s | 50k balanced |
|---|---:|---:|---:|---:|
| Original, median when repeated | 60.90% | 65.79% | 5.44 | 71.65% |
| Top 32 | 60.74% | 61.40% | 2.90 | 63.66% |
| Top 64 | 59.72% | 62.83% | 4.02 | 66.17% |
| Top 96 | 61.76% | 65.46% | 4.62 | 69.64% |
| Delay below 64 | 60.55% | 64.26% | 4.11 | 67.86% |
| Top 64 by marginal price | 58.37% | 58.61% | 3.09 | 61.11% |
| Add 32 functions, half price | 62.63% | 67.13% | 4.41 | 70.74% |
| Add 96, half price | 61.65% | 67.18% | 4.00 | 70.88% |
| Add 32, refit | 64.07% | 66.83% | 4.91 | 71.13% |
| Add 96, refit | 63.44% | 68.37% | 4.62 | 70.32% |

Stop pruning on tune. Refitting on the shorter expressions merits
a repeat. At 10k, adding 96 functions and refitting also improves the
ordinary score from 67.70% to 70.79% and the balanced 4–8 score from
50.72% to 55.39%. Half price at 96 saves 26% on both time measures in
the first 10k pass. Retest that separately. No improvement at 50k.

The functions include doubling a variable, halving it, and filtering
positive values. The two library sizes reduce training expression
length by 8.81% and 15.10% respectively, including input copies.
The failed initial fit used the wrong tree traversal for the copy
leaf in a reporting statistic (`library-fit.log`). Fixed it before any
library scoring. Evidence at 27e6ffa plus the local inverse patch
during the library trials, disabled in both arms. See
`launch/{baseline,prune,abstract2}.sh`, `launch/{cut,abstract,score}.py`,
`library-fit2.log`, `library{32,96}.npz` and their named cell files.
Repeat with a fresh matched control on the same code before drawing
any timing conclusion.

## Learn how much computation to give a candidate

**Prediction.** A slow call on an implausible operand can use much
of a short deadline. The [fuel-price pilot](traced-fragment-search.md#can-the-policy-also-learn-how-much-each-word-costs-to-run)
delayed expensive operations across the board. Instead, replay each
word in each successful training solution on its actual shown
operands. Limit an attempted application to the largest observed fuel
for its word, or twice that, with a small floor. Use a common fallback
on unobserved words. Also check a robust upper quantile. This is
a search heuristic. It can miss programs. Keep the grader unchanged.

On tune, with the original learned policy, compare the unmodified
2,048 per-call search limit, fixed 64, 128, 256 and 512 and limits from
verified solutions. Include a control with the learned limits shuffled
within arity. Compare 20 ms, 10k and 50k, screening by the same
balanced scores and efficiency gate above. For this screen require
the gain over the original policy. For a *learning* claim also
require a positive gain over the strongest fixed limit at the same
deadline or a further 10% compute saving with no score loss. Test
a combination with learned functions only if at least one component
passes its own screen. All comparisons still on train.

## Confirmation plan after the library repeats

At 27e6ffa with the same disabled inverse patch across these cells,
the 20 ms balanced medians were **61.75% → 63.89% / 63.95%**
with the smaller / larger refit. The median of the *paired*
balanced changes was +2.14 / +2.20 points. The larger fit's median
balanced 4–8 score increased from 42.27% to 47.96%. Both clear the
registered timing and long-task criteria. Choose the larger refit
for confirmation because the 20 ms medians are close and that fit
also does better at 10k. See `control-20-r*.json`,
`refit-{32,96}-20-r*.json` and `launch/repeat-inverse.sh`.

**Prediction.** At 20 ms the 96-function refit will gain ≥1.5
percentage points on the pooled out-of-fold training comparisons
and have a positive 95% paired lower bound by source solution.
A 10k cap without timing tests the mechanism. Expect at least a
10% reduction in aggregate solver CPU and wall time there. Report
both changes regardless of outcome. Run the fixed-budget fit
and transfer checks even if the timed prediction fails.

- Form three folds from the mining pool with
  [solution_groups](../experiments/traced_values/carve.py) on
  training source IDs, merging code copies and question variants.
  Exclude whole groups touching the original tuning slice. Assign
  intact groups to folds to balance source family and difficulty,
  with a fixed seed. Neither policy receives these fields.
- Refit the first policy on in-fold successes from the policy-free
  50k search. Rerun the 100k conditional harvest in-fold on remaining
  problems. In the old pipeline this stage also revisited successes,
  whose later paths were ignored by the first-success rule. Fit both
  the current policy and the 96-function one to the same paths. No
  extra labels or optimization iterations for the library.
- Evaluate on each excluded fold at 20 ms and 10k. Interleave order
  across folds. Separately fit both policies from scratch on KodCode
  only, including the first policy behind the second harvest. Score on
  the other training families outside tuning, removing any group
  crossing that boundary. This is a source-transfer diagnostic.
  The old policy and previous screens have seen the mining pool.
  These are cross-validation checks on a frozen method, not new data.
- Independently regrade generated programs. Report ordinary score,
  balanced bands, timing, and a paired resampling interval. Require
  a positive point estimate on pooled confirmation at the budget
  considered before a further dev comparison. Keep the 20 ms timing
  prediction separate from any efficiency claim at 10k.

## Negative screens and reproduction

**Keep the function refit, stop inverse ordering and fuel limits.**

- At the 10k cap the half-price alternative maps 67.70% to 68.73%.
  Median CPU falls 25.40%, wall time 24.69%. The latter narrowly
  misses the registered 25% requirement. Use the refit as planned.
- At 20 ms the ordinary median rates for current joins, inverse
  suffixes with fixed priority and with learned priority are 62.89%,
  63.92% and 64.26%. At 100 ms they are 71.13%, 70.79% and 70.45%.
  At 10k the learned order gains 0.34 points. At 50k every method
  solves 73.20%. No further work on the inverse patch. Evidence at
  27e6ffa with `launch/inv.patch`, now removed from the solver.
  See `launch/{invs.py,repeat-inverse.sh}`, `inv-*.json` and `eff-*.json`.
- The library in [367fc08](../experiments/traced_fragments/library.py)
  reproduces every function, weight, prior and normalization constant
  from the pilot. Compare `verified96.npz` to `library96.npz`.
- At 367fc08, the 20 ms balanced score with learned execution limits
  rises from 61.51% to 62.33% (maximum demonstrated), 62.35% (twice
  maximum), or 60.82% (95th percentile). The best common limit is
  512 at 62.55%, and shuffling within arity gives 54.20%. At 10k the
  demonstrated maximum cuts CPU 37%, but lowers balanced accuracy
  from 65.79% to 64.12%. At 50k it drops from 71.65% to 68.87%.
  The other limits also lose accuracy at fixed work. See
  `launch/{limits.py,limit-screen.sh}`, `limits.json` and `lim-*.json`.
  The original limit of 2,048 remains in effect.

## Can the solver learn which examples guide the search?

[Pu et al.](https://proceedings.mlr.press/v80/pu18b.html) select a
representative subset of examples. Here the loss for omitting an
example is specific to search. Two fragments with different effects
can look identical on a subset, so keeping just the first one can
block a good path. The reward for a good selection is cheaper
execution, especially on failed branches. Use all shown examples for
policy features. Run the chart on a subset. On a match replay the
rest inside search, charging extra executions, attempts and time.
Reject any incomplete match. No task metadata or hidden inputs enter
the search.

Compare full, first, shortest by combined serialized length, and
shortest preferring distinct outputs. Try active widths two and three
in the original learned solver. **Prediction.** The best cheap
selection is at least 25% faster at 10k with little loss in accuracy,
and gains ≥2 points in balanced accuracy at 20 ms. Test at 50k as
well. These controls are a change to search. Credit to learning which
examples to use requires also beating them.

Train a cheap selector on mining searches with different subsets.
Score their relative utility within a task, using verified success
and the cost to find it, or the cost to run out of search. Train on
shown-example statistics to predict a good subset. Prefer a linear
rule if it works. Test the same widths. For a selection-specific
learning claim require ≥1 point over the best cheap selection at
matched time or ≥10% further savings at equal or better accuracy.
Require the original gate over full search for either claim, and
repeat at the chosen cap. If the function refit or this screen clears
its gate also test their combination. Freeze before dev.

## Grouped confirmation and frozen dev comparison

**The accuracy improvement survives refitting by group. The predicted
speedup does not.** The library improves over the previously learned
prices, with a smaller change than predicted at 20 ms. The intervals
below are paired by training source group, with the learned policies
held fixed. They omit training and timing variance.

| Panel | Budget | Original → refit | Change, points (95% interval) | 4+ steps | Solver wall / CPU change |
|---|---|---:|---:|---:|---:|
| Pooled excluded folds | 20 ms | 65.66% → 66.93% | +1.27 (+0.15 to +2.39) | 45.65% → 46.35% | −1.61% / −1.56% |
| Pooled excluded folds | 10k | 68.78% → 70.19% | +1.41 (+0.40 to +2.43) | 49.44% → 51.40% | −0.93% / −1.02% |
| Train on KodCode alone | 20 ms | 80.28% → 80.00% | −0.28 (−1.99 to +1.36) | 37.50% → 37.50% | −3.04% / −1.68% |
| Train on KodCode alone | 10k | 81.41% → 81.69% | +0.28 (−0.58 to +1.35) | 37.50% → 37.50% | −8.50% / −8.89% |

Balanced rates on the pooled comparison are 61.83% → 62.96% at
20 ms and 65.11% → 66.49% at 10k. The additional training-family
panel lacks 6–8 and 9+ support and gives no clear transfer result.
All training parent IDs matched their sources, and regrading agreed
on 100% of returned programs. The first aggregation attempts misread
a nested mismatch object and assumed a missing band existed. Neither
changed the search cells. Evidence at 367fc08 with documentation
changes in b439247. See `launch/{makefolds.py,fold-run.sh,foldstats.py}`,
`folds.json`, `audit-fold*.json` and `fold-results.json`.

**Freeze for dev.** Compare `verified96.npz` with the original
`clean-p2.npz` at a 20 ms outer deadline and 50k ceiling, in alternating
order. Predict ≥1 percentage point of improvement, positive at 4+
steps and beyond all whole training programs. Use the first pair
for the source-parent bootstrap, repeats for timing sensitivity.
At a 10k deterministic cap, predict a gain with little time change.
If the refit costs more in either aggregate solve time measure, give
the original 12.5k, then 15k or 20k if still short. Use the first
budget covering both measures. Check 50k without a deadline as
a diagnostic. Credit an accuracy gain with uncertainty excluding
zero only if the paired interval excludes zero. Regrade every return
and reuse the previous exhaustive matching-program audit on the
same data. No selection on dev. Future joint comparisons remain
conditional on the training screens above.

## Learned functions on traced dev

![Adding functions to the learned price model, paired comparisons](../reports/traced-open-search-20261220/library.png)

**No clear improvement on dev.** The apparent effect from grouped
cross-validation did not repeat at 20 ms. Keep the original learned
word prices as the baseline. At 9041827, with the original and
library policies trained on identical trajectories:

| Deadline or attempts | Before → after | Change, points (95% interval) | 4+ steps | Beyond whole-program replay | Summed wall / CPU seconds, before → after |
|---|---:|---:|---:|---:|---:|
| 20 ms, first | 57.83% → 57.67% | −0.17 (−1.98 to +1.68) | 30.33% → 31.00% | 46.85% → 46.20% | 5.95 / 5.67 → 5.88 / 5.59 |
| 20 ms, repeat | 57.33% → 57.50% | +0.17 (−1.71 to +2.05) | 30.33% → 30.33% | 46.42% → 45.99% | 5.98 / 5.70 → 5.87 / 5.58 |
| 20 ms, repeat | 58.17% → 57.83% | −0.33 (−2.23 to +1.59) | 31.00% → 31.33% | 47.29% → 46.42% | 5.94 / 5.66 → 5.88 / 5.59 |
| 10k | 59.83% → 60.33% | +0.50 (−1.21 to +2.21) | 32.67% → 34.00% | 49.46% → 49.67% | 15.05 / 14.35 → 14.73 / 14.07 |
| 50k | 62.67% → 64.00% | +1.33 (−0.52 to +3.24) | 36.00% → 37.67% | 52.93% → 54.01% | 52.88 / 50.65 → 54.48 / 52.09 |

The 10k baseline covers both solver time measures. At 50k the refit
uses 2.85% more CPU, so that row is only a fixed-attempt diagnostic.
Independent replay agrees throughout. All late calls (0.75% under
the deadline) were scored as misses. See `launch/devlib.sh`,
`devlib-*.json`, `pair-devlib-*.json`, `audit-devlib.json`,
`launch/plot-library.py` and the [reproduction commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).
The paired comparisons use the same original mining-program replay
audit, `checkpoints/traced-replay-20261220/audit-dev.json`.

## Subset results on train and confirmation plan

The learned selector recovers much of the loss from naive selection.
At 20 ms it falls below the gate against all examples. At 10k a
combination with the learned library qualifies on compute. It uses
36% less solver CPU with a higher balanced solve rate and 4–8 score
than the *original* learned baseline. It loses to the full refit on
accuracy. The advantage over cheap selection at matched compute is
still open.

| On tune | 20 ms balanced | 10k balanced | 10k ordinary | 10k 4–8 | 10k wall / CPU s | 50k balanced |
|---|---:|---:|---:|---:|---:|---:|
| All examples | 60.07% | 65.79% | 67.70% | 50.72% | 5.62 / 5.32 | 71.65% |
| First pair | 51.61% | 53.81% | 54.64% | 42.01% | 4.25 / 4.00 | 57.63% |
| Shortest triple | 58.86% | 60.83% | 63.23% | 41.63% | 3.41 / 3.20 | 66.33% |
| Learned pair | 60.58% | 61.03% | 63.23% | 44.38% | 3.64 / 3.40 | 66.29% |
| Learned triple | 61.84% | 63.70% | 65.29% | 46.68% | 4.09 / 3.89 | 69.46% |
| Refit, all examples | 63.50% | 68.37% | 70.79% | 55.39% | 4.86 / 4.63 | 70.32% |
| Refit, shortest triple | 62.95% | 63.96% | 65.98% | 48.15% | 2.94 / 2.76 | 66.77% |
| Refit, learned triple | 63.67% | 66.37% | 68.73% | 52.64% | 3.55 / 3.38 | 67.73% |

At 9041827 with `launch/subset.patch`, search on the mining pool
assigned each shown example to overlapping subsets using cyclic
windows in a random permutation. The fit predicts success and log
CPU milliseconds (plus one inside the log) relative to each task's
mean. Subtract 0.10 times predicted log cost from success. The lower
weight 0.03 and a preference for distinct targets did not improve
the screen. Collecting rewards for both widths took 57.99 s elapsed
and 442.41 CPU s. Independent regrading of the finalists and
controls agreed throughout. See `launch/{selectset.py,select-start.sh,select-combined.sh}`,
`chooser.{json,npz}`, `sel-*.json`, `sellib-*.json` and `audit-select.json`.

**Freeze the combination.** Repeat the 10k comparison in alternating
order. Check the first shortest-triple refit control at 10k, 12.5k,
15k or 20k covering the learned selector's wall and CPU. Refit the
selector on each previous fold's in-fold training data using the
corresponding pre-library policy to generate rewards, skipping the
unused pair outcomes. Compare on the excluded folds with the same
10k cap and at 20 ms. Use the same pooling rule as before. Predict
at least 25% savings at 10k, with ≤1 point loss, and better than the
original at 20 ms. Stop on train if 10k accuracy falls by more than
a point and 20 ms fails to improve by ≥1 point.

## Can the search defer execution without losing distinctions?

Evaluate a proposed solution
on a cheap example and stop at the first discrepancy. Complete the
column only when the expression is cheap enough to become an input to
another action. Merge only on the full shown effect. This should
preserve first-fit forward order, but inverse joins now have a smaller
completed chart. The same proposal gets one attempt, including its
later completion, and all actual executions count. Compare first
example, shortest by serialized I/O length and a cheap ordering
preferring rare outputs. Try a learned screen that permits early
termination only with likely root words. Fit this preference on final
operations from verified mining paths. Contrast to delaying no word,
and to a marginal root ordering from the same labels.

Use original learned prices for the first comparisons, tune only.
Predict ≥25% CPU and wall savings with no balanced loss at 10k or
≥2 points balanced at 20 ms. Recheck at 50k. Require ≥1 additional
point or 10% savings at equal accuracy to attribute a gain to the
learned root preference. If the new search works, compare fixed vs
learned word prices in that search too. Keep the previous timing,
long-task and confirmation criteria.

## Selector confirmation and frozen dev budgets

The 10k gain on tune repeats at 67.70% → 68.73%. Median solve times
fall from 5.52 s wall and 5.19 s CPU to 3.61 s and 3.47 s. With the
learned functions but always taking the shortest triple, 12.5k costs
less and solves 66.32%. The 15k control covers both measures at
3.89 s and 3.70 s and reaches 67.35%. The selector adds 1.38
points at that comparison. This is tuning evidence.

| Excluded folds | Original → functions and selector | Change in points (95% interval) | 4+ steps | Solve wall / CPU change |
|---|---:|---:|---:|---:|
| 10k | 68.78% → 68.29% | −0.49 (−1.65 to +0.68) | 49.44% → 48.88% | −27.65% / −27.84% |
| 20 ms | 65.85% → 66.34% | +0.49 (−0.72 to +1.71) | 45.93% → 46.07% | −4.08% / −4.06% |

At e46f991 plus the same subset patch, these meet the point estimate
efficiency criterion. The interval permits more than a point of
loss. Regrading agreed throughout. See `launch/{select-confirm.sh,selectfolds.py,holdstats.py}`,
`sr-*.json`, `choice*.npz`, `audit-hold*.json` and `hold-results.json`.

**Freeze for dev.** Test the 96-function fit and the learned triple
with weight 0.10. Compare to the incumbent using all shown examples
and no additional functions. Repeat the 20 ms timed comparison in
alternating order with 50k ceiling. Check the deterministic 10k cap.
Predict at least 20% lower solve CPU and wall time at 10k with
≤1 point loss. Try 12.5k and 15k with the selector and compare the
largest cap within both original 10k time measures. If 10k does not
fit, report that directly. Compare the learned selector to shortest
triple under the same 20 ms clock and to the same function fit using
all examples, and test the selector alone. Expect a positive change
at 20 ms against shortest and the incumbent. Require a positive
paired lower bound to claim an accuracy gain. Regrade every return.
Full policy training and the extra selector search are one-time costs
to be disclosed even if inference is cheaper.

## Selection on traced dev

![Accuracy and CPU with a learned example selector and learned functions](../reports/traced-open-search-20261220/selector.png)

**Less inference work, uncertain accuracy.** Using learned functions
and a learned triple at 10k attempts saves 32.20% of solve CPU and
32.00% of summed call time. The accuracy difference from using all
examples with the original policy is −0.33 points. The confidence
interval allows a loss greater than the predicted one-point limit.
Spending most of the saved time on more attempts does not establish
a solve-rate gain.

| Search | Solve rate | Change, points (95% interval) | 4+ steps | Beyond replay | Summed wall / CPU s | Process elapsed / CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Original 10k | 59.83% | — | 32.67% | 49.46% | 15.09 / 14.41 | 5.48 / 23.54 |
| Combined 10k | 59.50% | −0.33 (−2.15 to +1.47) | 32.00% | 48.59% | 10.26 / 9.77 | 3.56 / 18.65 |
| Combined 12.5k | 60.00% | +0.17 (−1.60 to +1.94) | 32.33% | 49.24% | 12.39 / 11.83 | 5.21 / 20.78 |
| Combined 15k | 60.00% | +0.17 (−1.69 to +2.02) | 32.67% | 49.24% | 14.22 / 13.58 | 5.44 / 22.86 |

The selector training run including both explored widths takes
58.76 s elapsed, 443.11 CPU s, on top of the word policy training.
Charging even that extra CPU to a single pass removes the savings.
The 96-function fit replaces the second word fit and costs 3.01 s
elapsed and 4.04 CPU s. A runtime improvement against the original
here measures the combined method.

| 20 ms, timed joins | First | Repeat | Repeat |
|---|---:|---:|---:|
| Original | 57.67% | 57.33% | 57.50% |
| Add functions | 58.17% | 58.00% | 57.83% |
| Learned selection alone | 57.67% | 57.33% | 57.50% |
| Functions and shortest triple | 55.67% | 56.00% | 55.67% |
| Functions and learned triple | 58.17% | 58.33% | 58.67% |

The first paired difference against the original is +0.50 points
(−1.42 to +2.46). With the functions fixed, learning which examples
to use beats the shortest triple by 2.50 points (+0.87 to +4.26)
and gains 2.60 points (+0.63 to +4.79) beyond training-program
replay. Against using all examples with the functions, the first
difference is 0.00 points (−1.04 to +1.03). The selector matters
once the subset is imposed. It has not demonstrated a solve-rate
advantage over unrestricted search. Keep as a pilot while testing
delayed evaluation. The held-out grader agrees on 100% of returns.
Late calls (1.50% under the clock) all counted as misses.

Evidence at 649e8c2 plus the archived `launch/subset.patch`,
`launch/{select-dev.sh,selectset.py,plot-selector.py}`, `devsel-*.json`,
`pair-devsel-*.json`, `audit-devsel.json`, `sel-{mining,fit}.time`
and `verified96.time`.

## Delaying execution on tune

Screening first on the shortest serialized I/O pair improves the first
20 ms run from 62.89% to 65.98% (60.43% to 63.67% balanced).
The input order and preferring rare outputs both reach 64.95%.
Across repeats the shortest ordering scores 65.64% each time,
against 62.89%–64.60% eager and 60.82%–61.17% delayed with fixed
prices. Allowing an immediate finish with just the top 64 learned
roots scores 64.60%, equal to the marginal control, and the top 32
score 64.26% vs 62.54%. Drop root filtering. Fresh grading agrees
on 100% of returns. Calls over the deadline never earn credit.

| Attempt cap | Eager → shortest | Balanced | Solve wall seconds | CPU seconds |
|---|---:|---:|---:|---:|
| 10k | 67.70% → 67.35% | 65.79% → 65.53% | 5.40 → 3.19 | 5.15 → 2.98 |
| 50k | 73.20% → 71.48% | 71.65% → 69.74% | 14.87 → 8.41 | 14.18 → 8.03 |

All lost solves at these caps used the final inverse lookup. Delaying
work keeps some complements out of the completed chart. See
`launch/{lazy-v2.patch,lazytest.py,lazy-screen.sh,lazy-reps.sh}`,
`lz-*.json`, `lzrep-*.json`, `rootfit.npz` and `audit-lazy.json`.

### Recovering deferred complements

Index pending expressions by their output on the screening example.
On an inverse lookup miss complete the matching bucket, lazily
refining on a second example if necessary. Continue to validate every
real solution on all shown pairs and charge all VM work. Check for
residual misses when the *left* operand was also pending. Compare with
the table above. Seek complete score recovery with ≥25% CPU and wall
savings on tune. Also try using the savings to raise the 10k cap to
15k or 17.5k. Repeat the 20 ms check if this works. If indexes are
too expensive under the clock, retain the simpler short-first method
as a comparator.

### Complement results and next check

Looking up an uncompleted complement on the first miss restores tune
accuracy to 67.70% at 10k and 73.20% at 50k. At 10k, solve wall and
CPU fall to 3.74 s and 3.56 s. At 50k they fall to 10.27 s and 9.81 s.
At 15k and 17.5k both score 69.42% (67.72% balanced), up 1.72 points
ordinary vs eager 10k while still using less of both resources.
At 20 ms the lookup swamps the small join window, dropping to
61.86%. Trying already completed matches first and charging again
for a second pass through any spare probes gets 65.64% at 20 ms but
only 67.35% at 10k and 71.82% at 50k. It can also return a spurious
answer before checking for a cheaper deferred fit. Evidence
`launch/lz-inv{1,2}.patch`, `inv{1,2}-*.json`.

Keep one pass. With a reserved join clock use only the complete
chart. Otherwise index pending complements. Check 10k, 15k, 50k,
20 ms and 100 ms. Repeat 20 ms alternating against eager, fixed
prices with delayed execution, and the learned function library.
Include 15k and 17.5k eager as work-covering controls for 10k and
15k if needed. Compare each change separately.

### Can demonstrated invariants safely defer work?

A rare operation may have low prior probability and still be useful.
Try allowing it immediately everywhere except where a simple feature
rules it out on *all* successful training uses. Check on tune first.

- Learn each operation's possible result types from replaying the
  mining programs. A word producing lists only need not be checked
  immediately against an integer goal. Allow unseen words, mixed
  words and sparse evidence by default. Also try stronger tests on
  the goal, including nonnegativity, binary outputs, sortedness,
  nesting and short lists. Apply these only to direct finishes.
  Complete skipped operations before they can be used in other
  programs. Contrast with a type-only control inferred by probing
  words on unrelated inputs, and no guard.
- Separately learn features of the *original* shown I/O that are
  constant across the training questions using a word. Such a rule
  could cut out whole irrelevant parts of the search. Try binary
  invariants holding for at least 8 or 32 distinct mining problems
  with a +4 or +8 word price on any violation. Compare to shuffled
  assignment of the same price penalties. Reuse the existing
  feature vector to keep this cheap.

Use the original training labels plus any fresh paths from the
existing lifted harvest, no tuning labels. Require at least 10%
extra savings on both measures with no accuracy loss or one extra
balanced point over simpler controls, including the long checks.
Screen at 20 ms and 10k, recheck winners at 50k. These are empirical
rules with no proof of soundness.

### Invariants and shortest-first control

The strongest screen on observed result properties reaches 68.04% on
tune at 10k against 67.70% with no screen, using 3.63 vs 3.58 CPU
seconds. Types inferred from synthetic probes and from mining paths
both score 67.70%, with higher cost. The original I/O rules reach
67.35%–67.70%, vs 65.98%–67.35% on the shuffled controls.
At 20 ms none beats the unrestricted 65.98%. Stop these variants.
Results in `launch/{invs.py,rules.sh}`, `observations.npz`,
`rules-fit.time` and `rule-*.json`.

The integrated version combining shortest-first delay and learned
functions reaches 70.79% at 10k, 71.48% at 15k on tune. Compare
against 67.70% and 69.42% respectively with the original policy.
At 15k combined the solver takes 4.37 s wall / 4.11 s CPU vs
5.61 / 5.35 for 10k original. The 20 ms ranges are 67.01%–68.38%
combined and 64.60%–65.64% with just the new search. Execution
alone is an engineering change, so compare pricing and functions
under the same engine. See `launch/lz-control.sh`, `lc-*.json`
and `launch/lz-diff.py`.

### Check both sides of the final join

Review found a pending *left* operand can still be missed, e.g.
incrementing the top argument before subtracting another input.
Try finishing the corresponding cost layer on demand during inverse
probes, accounting for every completion and probe. Check exact
agreement against eager first fits on synthetic data and at the
10k and 50k caps on tune. Include eager with shortest-first order
to isolate ordering from deferral. Time-reserved joins continue to
use only completed columns. Preserve the attempt-capped variant if
it restores agreement with ≥20% savings on CPU and wall. Check
20 ms and 15k as above. Independently, if shortest-first delay with
functions meets the original gates, confirm on the existing training
folds using both matching policies for each fold. Check both compute
measures at equal budget and at 15k vs 10k before freezing dev.

### Both operands on tune

The [implementation](../experiments/traced_fragments/search.cpp)
stores a pending expression once. It checks for a direct fit on the
shortest pair first, stopping on a discrepancy. Before the expression
can be used again it completes the column in the original cost order.
Only complete columns can merge. In an untimed join a pending
left operand can enter in its original position and pending right
operands with the required first result can finish on demand. With
a reserved join clock we probe the completed chart only.

Against eager search the returned program, grade, attempt count and
probe count each agree 100% on tune at 10k, 15k and 50k. Synthetic
checks agree 100% with and without joins. At 10k eager solve
wall / CPU cost is 5.55 / 5.30 s, eager with the same sorting
5.47 / 5.22, deferred 3.76 / 3.58. At 50k the respective costs are
15.22 / 14.50, 15.11 / 14.44 and 10.44 / 9.97. Comparison with the
same sort isolates the savings from delaying execution.
The independent grader agrees on 100% of returned programs. No timing
overruns scored. The timing comparison is still a distinct search
because of incomplete columns at the join cutoff.
Evidence `launch/{sortctl.py,diff-joined.py,lz-both.patch}`,
`two-*.json`, `audit-lc.json`, `audit-two.json` and
[regression tests](../tests/test_traced_fragment_lazy.py).

With learned functions solve rate on tune is 70.79% and 71.48% at
10k and 15k, but 72.51% at 50k against 73.20% without them.
Keep both variants in the grouped check. Use the same held-out folds
and family holdout as above. Measure 20 ms, 10k, and 15k delayed
against 10k eager. Compare to delaying alone at each cap.

## Confirmation outside the fitting groups and frozen dev checks

Using the splits from the [first library check](#grouped-confirmation-and-frozen-dev-comparison),
no fold model was trained or re-mined on its corresponding held-out
groups. The family check trains on KodCode and scores the held-out
sources within train. All 10k original-price programs and attempts
match with and without delayed execution. All grades complete,
independent replay agreement 100%.

| Panel | Before → after | Solve rate | Difference in points (95% interval) | 4+ change | Solver wall / CPU change |
|---|---|---:|---:|---:|---:|
| Excluded groups | 20 ms → delayed | 65.85% → 67.27% | +1.41 (+0.73, +2.13) | +1.54 | −11.92% / −10.29% |
| Excluded groups | 20 ms → delayed with functions | 65.85% → 68.14% | +2.29 (+1.15, +3.45) | +1.83 | −13.84% / −11.99% |
| Excluded groups | 10k → 10k delayed | 68.78% → 68.78% | 0.00 (0.00, 0.00) | 0.00 | −29.79% / −30.54% |
| Excluded groups | 10k → 10k delayed with functions | 68.78% → 70.19% | +1.41 (+0.40, +2.43) | +1.97 | −34.24% / −34.25% |
| Excluded groups | 10k → 15k delayed with functions | 68.78% → 71.31% | +2.53 (+1.49, +3.61) | +4.07 | −13.20% / −14.28% |
| Other sources | 20 ms → delayed with functions | 80.28% → 81.69% | +1.41 (+0.29, +2.76) | 0.00 | −11.93% / −13.92% |
| Other sources | 10k → 15k delayed with functions | 81.41% → 81.97% | +0.56 (−0.55, +1.72) | 0.00 | −20.59% / −21.34% |

Against delayed evaluation alone, adding learned functions at 20 ms
gains +0.88 points (−0.24 to +1.97) in the pooled folds. At 15k
the increment is +1.85 points (+0.82 to +2.88). Transfer of this
additional learning is still uncertain. See `confirm-grouped.json`,
`confirm*-*.json`, `audit-confirm*.json` and
`launch/{lz-grouped.sh,foldcomp.py}` with solver 67cb046.

### Freeze on 2026-12-20 Pacific

Primary comparison on the previously evaluated traced dev split
is the original learned solver vs delayed execution with the
96 learned functions, 20 ms per task with 50k attempt ceiling
and timed joins. Alternate the order, use the first pair for
the interval, repeats for sensitivity. Predict +1.5 points or
better with lower CPU. Also compare with original-price delayed
evaluation, fixed-price delayed evaluation, and learned functions
without delay. Check 10 and 50 ms as sensitivity with original,
delayed and combined learned solvers and a fixed delayed control.
Check the KodCode-only word policy against fixed prices on the
other sources at 20 ms. At inference the search sees only shown data. Training uses verified mining programs.

Without the deadline check 10k, 15k and 50k. Compare the combined
method at 15k vs original 10k on both summed wall and CPU, then
compare both 15k methods. If the original 10k does not cover the
combined cost, use 12.5k and then 15k for the original. Include a
fixed delayed control up to 20k, then 25k if needed. At 50k compare
the two delayed methods to the original 50k. Also test 75k with
both delayed versions for a higher-budget comparison. Summarize
actual cost. Recheck deterministic claims on fresh runs if coverage
depends on noise. Record the prior cost of mining and fitting
separately, including whether charging it changes the conclusion.
The same original-price comparison, tests on 4+ steps and beyond
exhaustive training-program retrieval, paired source intervals and
fresh independent grades apply. Downstream comparisons are diagnostic.
No method selection on dev. No locked test.

## Delaying execution on traced dev

**The new engine saves 30% of solver CPU for the same search.
Spending those savings on more search with learned functions gives
a higher solve rate.** The first 20 ms difference falls short of
the +1.5 point prediction. This dev split has been evaluated
repeatedly. The locked test is untouched. The paired intervals below
resample source parents and omit timing variation and selection
across budgets.

| Budget | Earlier learned → delayed with learned functions | Change, points (95% interval) | Solver wall / CPU change |
|---|---:|---:|---:|
| 10 ms | 54.17% → 56.00% | +1.83 (+0.16, +3.63) | −8.45% / −8.83% |
| 20 ms, primary | 57.17% → 58.50% | +1.33 (−0.63, +3.32) | −7.95% / −8.08% |
| 50 ms | 60.50% → 61.33% | +0.83 (−1.02, +2.73) | −11.70% / −11.83% |
| 10k → 10k | 59.83% → 60.33% | +0.50 (−1.21, +2.21) | −34.34% / −34.29% |
| 10k → 15k | 59.83% → 61.00% | +1.17 (−0.51, +2.89) | −11.14% / −11.39% |
| 50k → 50k | 62.67% → 64.00% | +1.33 (−0.52, +3.24) | −32.13% / −32.22% |
| 50k → 75k | 62.67% → 64.83% | +2.17 (+0.31, +4.13) | −6.97% / −6.98% |

At equal attempted work without changing the vocabulary, returned
programs and attempts agree 100% at 10k, 15k and 50k. Solve CPU
drops 30.50% at 10k and 30.04% at 50k. At 75k the incremental
effect of adding functions is +1.33 points (−0.80 to +3.38).
The 50k → 75k combined improvement is +3.00 points on 4+ steps
(−0.31 to +6.47) and +2.17 points beyond training-program replay
(−0.21 to +4.60). That comparison spends 40.79% more logical
attempts but 5.26% fewer VM executions, 50.15 → 46.65 solver CPU
seconds, and 60.68 → 58.03 full-process CPU seconds. The smaller
10k → 15k comparison also saves solve time and full CPU, though
whole-job elapsed time rises from 4.28 to 5.40 s.

**Separating learning.** At 20 ms with the same delayed engine
and no new functions, learning prices takes dev from 50.67% to
57.83% (+7.17 points, +4.44 to +10.05). Training on KodCode alone
takes the other sources from 52.03% to 57.45% (+5.42 points,
+2.51 to +8.64). The combined method reaches 58.50% against the
same 50.67% fixed control (+7.83 points, +5.21 to +10.61), gaining
6.72 points (+3.86 to +9.79) beyond replay. Adding functions to
the delayed learner alone gains +0.67 points (−1.19 to +2.52).
The original and combined solvers repeat at 57.67% vs 58.67%,
then 57.50% vs 58.83%. On the first run, adding delay alone to
the original gives 57.83%, adding functions alone gives 57.67%.
At 15k the combined method solves 61.00% vs 55.00% at 20k fixed
with 8.45% less solver CPU (+6.00 points, +3.47 to +8.72).

The model is reused. The [faster training reproduction](traced-fragment-search.md#matched-inference-with-the-faster-solver)
takes 46.62 s elapsed / 278.77 s CPU. Replacing its last fit
(3.87 / 3.62 s) with the library fit (3.01 / 4.04 s) gives an
estimated 45.76 / 279.19 s. Charging that to a single pass
eliminates the cost advantage against fixed prices. The original
slower harvest for the model used here cost more.

Evidence with solver 67cb046, `launch/lazy-dev.sh`, `ld-*.json`,
`ld-*.time`, `pair-{m*,10-*,15-*,20-*,50-*,75-*}.json`,
`verified96.time` and `audit-{ldtime,ldcaps}.json`. Full regrading
agrees on 100% of returns. Late calls (0.69% of timed solves) all
missed. Intervals use the same exhaustive replay audit as above.

### Repeating the higher-cap comparison

Repeat 50k original vs 75k delayed with functions in both orders,
also checking 10k vs 15k. Require identical programs and lower median
solver CPU and summed wall for each comparison to stand. Check the
larger control with the same delayed engine, fixed prices and no
functions. Use 75k, then 100k or 125k if needed to cover 75k combined
on CPU and solver wall. Recheck 10 ms in alternating order since
its diagnostic interval just excludes zero. Keep the existing
primary 20 ms result.

### Repeated costs on dev

![Dev solve rates by CPU cost and budget](../reports/traced-open-search-20261220/delayed.png)

All fixed-cap repetitions match the initial programs, attempts and
grades exactly. At 50k → 75k, median solve CPU drops from 50.15 to
46.81 s (−6.66%) and summed solve wall from 52.37 to 48.91 s
(−6.61%). Individual CPU savings range from 4.80% to 6.98%.
At 10k → 15k, median solve CPU drops 14.16 → 12.57 s (−11.2%),
summed solve wall drops 14.86 → 13.20 s. The first delayed fixed
control matching 75k combined on both resources is 100k, with 50.39 s
CPU and 52.97 s solver wall. It scores 61.83% vs 64.83%, +3.00
points for learning (+0.33 to +5.70).

The 10 ms repeat pairs score 54.33% → 56.00% and 55.00% → 56.33%.
Both intervals cross zero. Keep the earlier numbers as diagnostics
only. The grader agrees on 100% of returns. Late calls in these
short repeats (3.33%) receive no credit. Evidence in
`launch/{lazy-repeat.sh,plot-delayed.py}`, `ld-*r{2,3}-*.json`,
`ld-{75,100}-fixed.json`, `pair-100-fixed-75-learned.json` and
`audit-ldrepeat.json`. [Commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).

## Can a solver consolidate skills through replay? 2026-12-21 Pacific

[Progressive mining](traced-counterexample-teacher.md) has been
learning from the first verified solution to each problem. When the
vocabulary improves, a better algorithm may exist for an **old**
task even when the exact syntactic pattern never occurred in the
original program. Solve some of these tasks again. If the solver can
express them more simply with its new vocabulary, use that as a
new demonstration. The forecast is that old problems teach the
solver to use new functions on fresh problems.

This combines the wake and library updates of
[DreamCoder](https://arxiv.org/abs/2006.08381) and
[AbstractBeam](https://arxiv.org/abs/2405.17514) with the idea
in [PowerPlay](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00313/full)
that reducing the work of an old task can be progress. A shorter
archive alone is insufficient evidence. The target is cheaper or
more successful search on new problems.

1. **Replay without expanding the task set.** Keep the active
   student's full archive and library fixed. Revisit the training
   groups with the active policy, 10k attempts, rejecting incorrect
   fits and requesting counterexamples under the same ceiling.
   Apply the current syntactic compression to each earlier path
   before scoring. Compare old demonstrations, replacing a path
   only for a reduction in its predicted search cost, and replacing
   for a reduction in node count. Also try using both verified
   paths at half weight where possible. Compare the new use of
   learned functions and how much these replacements reduce cost.
   Do not attribute any effect to new problems in this comparison.
   Try 2k as a cheaper alternative if useful.
2. **Exploration.** Separately add new verified paths, including
   those that use the new vocabulary in an earlier learning round.
   Try a schedule with a 10k first pass followed by 40k on remaining
   problems, inducing functions before vs after this search. Compare
   the same budget with only fixed operations during mining.
   Allow a further 100k on the still unsolved training problems
   and compare to leaving the first policy unchanged. This asks if
   the learner improves the frontier even when the benchmark has
   finite support. Report additional cost and any failures.
3. **Retirement.** Remove unused learned functions and refit,
   preserving the meaning of all retained paths. Also try filtering
   the abstraction candidates by their actual reuse or reranking
   them using the savings predicted by the conditional model if
   the replay shows substantial competition among them.

Follow the same vocabulary and example visibility as the active
teacher. Keep total supervised word mass fixed at the baseline and
L2 at 16. Measure full costs separately. On tune compare to the
unchanged active student and a same-schedule student at 10k, 50k
and 20 ms with 50k ceiling. For a transfer claim require at least
+1.5 points at one matched cost, no loss at 4+ steps there and
at most half a point loss at the other fixed attempt cap, or 15%
less CPU and wall time without loss. Repeat close clocks in both
orders. Give cheaper controls 12.5k, 15k or 20k and 60k, 75k or
100k to cover both costs. Check finalists on the same held-out
training groups and across sources, requiring a positive overall
and 4+ step change before dev. Do not open the locked test.
Evidence under `checkpoints/traced-open-20261220/`.

## After replay, 2026-12-21 Pacific

**Learning early expands the frontier of training problems. Further
compression barely changes transfer.** Compare these two stages of
[teaching with counterexamples](traced-counterexample-teacher.md).
At 10k, learn prices and functions from verified tasks. At 40k,
solve only the remaining problems. This reaches 82.27% training
coverage and 66.85% on 4+ steps, vs 81.34% and 64.89% if function
induction waits until after the second search. Solver CPU is
110.93 vs 120.23 s, before charging the fits. At a further 100k
on unsolved problems the unchanged teacher solves 12.36% of
the remainder. Refitting the prices on both earlier stages solves
21.98%. Overall coverage is 84.46% vs 86.17% and 70.37% vs
73.88% on 4+ steps. The refit costs an extra 7.82 solver CPU s
in addition to fitting. On the full active student's remaining
tasks, a further 100k solves 15.36% for 89.59 solver CPU s.

For the separate consolidation test, spend 46.42 solver CPU s on
a 10k replay with the full active policy. Comparing only its
previously verified tasks, a new cheaper path is available 6.02%
of the time, reducing total predicted cost by 1.29% and expression
length by 0.82%. Optimizing length replaces 2.56% of paths, saving
1.13% of nodes. The share using an induced function changes from
42.73% to 43.64% or 43.92%. The control refit reproduces the old
weights exactly.

| Student evaluated on tune | 10k | 20 ms | 50k | 4+ at 50k |
|---|---:|---:|---:|---:|
| Same old labels | 71.48% | 67.35% | 73.88% | 64.60% |
| Replaced for price | 70.79% | 66.67% | 74.23% | 65.49% |
| Replaced for length | 71.13% | 68.04% | 73.88% | 64.60% |
| Use both trajectories | 70.79% | 67.35% | 73.88% | 64.60% |
| Use latest trajectory | 70.45% | 67.35% | 73.54% | 64.60% |
| Price, including new replay successes | 70.79% | 67.35% | 73.88% | 64.60% |
| Full student, extra 100k | 71.13% | 67.01% | 73.54% | 63.72% |
| Early functions at 10k then 40k | 70.79% | 67.01% | 72.85% | 61.95% |
| Same plus 100k with unchanged prices | 70.45% | 67.01% | 73.20% | 62.83% |
| Same plus 100k with refitted prices | 70.10% | 67.01% | 72.51% | 61.06% |

Retiring unused functions removes only 6.25% of the original
library or 9.38% after price-based replacement, with the same
overall rates. No policy passes the transfer criterion. Keep
the full active student and the cheaper recipes in the earlier
comparison. The extra replay cost is hard to justify here.
All training groups accounted for, all returned programs independently
graded with 100% agreement. See `launch/{skill-growth.sh,replay.py,replay-and-questions.sh,discovery-and-replay.sh}`,
`early*.json`, `advance.json`, `consolidate.json`, `replay-fit.log`,
`re-*.json` and `audit-{gr,gr2,re}.json` in the same directory.

## Do the new functions have to remain executable?

**Diagnostic registered on 2026-12-21 Pacific.** At 1M on
traced dev, learning functions improved on the old learner
with the same engine. Training on compressed paths changes
two things. It adds new executable actions and changes the
prices of existing ones. Does the agent still need to call
the new actions?

Keep the already frozen model, including the full softmax
normalization. Remove only the new functions from the executor
and give every surviving word exactly the same price it
would have had with the new functions present. Verify this
property on the shown inputs. Check the original library
learner and the one trained with corrections separately,
with the existing delayed, indexed 1M search. Use a fresh
paired control without the intervention. Repeat on excluded
training groups at 50k with the same vocabulary as the
existing fold comparisons. No selection of new settings.
No locked test. Charge CPU and summed solver wall in both.

I expect at least a point of loss on dev and a positive
effect of keeping the functions beyond whole-program replay.
Require a positive paired 95% interval and a positive change
on 4+ steps for a clear solve effect. Equal attempts isolate an intervention.
Check the measured costs before drawing timing conclusions.
Also inspect the new wins over the original price-only policy.
Distinguish learned calls applied to an intermediate result,
calls on leaves only, solutions without learned calls
and indexed solutions where the log may omit the body. Count
each of the former categories only if the path can be parsed
as an expression tree. A new caller is evidence of composition,
but call frequency alone cannot establish a causal effect.
If disabling all new calls keeps the gain, credit repricing.

## The contribution of executing learned functions

**Keeping the calls helps even beyond whole-answer replay.**
Disabling them leaves the vocabulary the model trained on in
the price normalization. Every remaining price agreed 100%
on every input, including the folds. All returned programs
passed independent replay of their recorded grades. With
calls available, both dev runs reproduced 100% of the programs
and attempt counts in the [cold comparison](traced-counterexample-teacher.md#training-and-one-dev-pass).

| Enabling learned functions | Disabled | Enabled | Gain in points, paired 95% by source | 4+ gain | Solver CPU | Solver wall |
|---|---:|---:|---:|---:|---:|---:|
| Dev, 1M | 63.50% | **69.00%** | +5.50 [3.36, 7.81] | +6.33 | −13.10% | −12.91% |
| Dev, trained with corrections | 65.00% | **69.50%** | +4.50 [2.27, 6.90] | +4.00 | −8.97% | −8.99% |
| Excluded training groups, 50k | 69.75% | 73.55% | +3.80 [2.52, 5.07] | +4.92 | −20.79% | −20.71% |
| Excluded groups, corrections | 71.02% | 75.69% | +4.68 [3.37, 6.01] | +6.46 | −22.64% | −22.54% |
| Other training sources after KodCode | 83.94% | 84.51% | +0.56 [−1.37, 2.51] | 0.00 | −17.87% | −17.78% |
| Other sources, corrections | 85.35% | 86.76% | +1.41 [−0.55, 3.50] | 0.00 | −16.28% | −15.37% |

Across source families the solve effect remains uncertain.
Timing here covers the solver only. Identical training cancels.
On dev the earlier learner trained without new functions
scores 66.50%. Repricing with the new model while disabling
its calls changes that by −3.00 points [−4.75, −1.35].
This explains why the intervention exceeds the actual
+2.50 gain over the earlier learner. Some old decompositions
become harder to find after training on compressed programs.
Training and vocabulary work together. Disabling calls after
training cannot say whether another training algorithm using
only the old actions could achieve the same results.

On dev problems with no solution in the verified training
archive, enabling the new calls raises 54.38% to 59.10%
(+4.72 points [2.22, 7.47]) and 55.73% to 60.00% after
corrections (+4.27 [1.54, 7.24]). Among wins here over
the disabled model, 48.00% apply a learned function to an
intermediate result, 48.00% have learned calls on leaves
only and 4.00% use an indexed solution without a complete
expression tree. With corrections these fractions are 46.15%,
46.15% and 7.69%. Among gains over the earlier learner
outside the archive, 58.82% and 48.00% apply a learned
function to an intermediate result, respectively. These are
descriptions of paths, separate from the intervention.

For example, a learned operation that sorts a list and
reverses it appears between extracting and reassembling
digits. The [illustration](../reports/traced-open-search-20261220/access.png)
uses a fresh input. Both the actual submitted program and
the sequence of actions returned 7531 from 3715. No verified
whole training program solved that dev problem. Both policies
lost it with calls disabled. The old learner missed it even
at 1.5M. This example was chosen after inspecting the gains.

Evidence in the same checkpoint directory under
`launch/{function-access.sh,off.py,offfold.py,offusage.py,word-example.py}`,
`of*-prepare.log`, `of-grouped.json`, `audit-of*.json`,
`ofd-summary.json`, `ofd-use.json`, `word-example.json` and
`launch/plot-access.py`.
