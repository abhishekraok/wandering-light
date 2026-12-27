# Can a teacher that challenges incorrect fits improve a cheap search?

## Before comparing teachers, 2026-12-20 Pacific

[Extended training search](traced-literal-invention.md#extended-training-search)
found verified programs on 58.03% of the problems still unsolved.
It used a cheap restriction on spurious solutions. When searching
on training tasks it required the program to satisfy more examples
than the eventual solver sees at inference. The earlier
[lifted teacher](traced-fragment-search.md#training-on-the-remaining-tasks-and-using-failed-fits)
and [cheap bootstrap learner](traced-fast-bootstrap.md) gave small
or negative gains from adding more solutions. This trial tests the
larger harvest and transfer to new **programs** at a fixed budget.

Compare the following teachers on the original remaining mining
groups at 100k proposals. Hold the inference vocabulary fixed at
the original lifted operations and 96 learned functions, with 10%
joins and delayed execution. No parameter invention for these
matched controls. Use the teacher trained on the original mining
labels. Its prices always see the original shown pairs only.

- Ordinary search with the original examples.
- Search with a spread of up to 16 examples including held-out
  *training* pairs. All output labels must pass the full grader.
- Also try active counterexamples to a failed search if enough of
  the misses are incorrect fits. A verified correct trajectory
  after challenging a spurious shortcut may be informative.
  Follow the counterexample-guided loop described in
  [Syntax-Guided Synthesis](https://people.csail.mit.edu/rishabh/papers/sygusFMCAD13.pdf).
  Compare total work, keeping per-task ceilings explicit.

**Distillation.** Add the newly verified trajectories to the
original mining programs. Initially keep the expression library
and refit the log-linear policy on all of the word counts, or
keep the originally fixed prices of the lifted operations.
Then expand learned words to their original trees and relearn the
library with the same size limit. Compare to the same fits without
the extra labels and with the ordinary teacher. Try mixing the
original policy with the refit. Also test labels from the new
constant teacher, dropping trajectories with unavailable words for
fair comparisons. Use L2 strength 16 with deterministic full-batch
optimization. Match total target mass when comparing different
data sizes, with a same-sized training subset control if the
distinction matters. This is retrospective learning on training
tasks only, never on grading outcomes of earlier evaluation tasks.

**Prediction.** Expect a large increase in verified trajectories,
and at least 1.5 points on ordinary solve rate at 10k or 20 ms
(50k ceiling) on tune with a positive change on 4+ steps.
Require no more than a 0.5 point loss at 50k and positive change
when the control spends any extra inference time as search (15k,
20k or 75k as needed). A speed win requires 15% lower solver CPU
and wall with no solve loss. Use the simplest within 0.5 points.
Separate the effect of the extra examples from additional mining,
and report all training costs separately. Use the held-out source
folds and check transfer from KodCode before considering dev.
Require a positive change over the original on the pooled folds
and at 4+ steps. No locked test. All raw data and scripts under
`checkpoints/traced-open-20261220/` in the main checkout.

## What the teacher verifies

**Challenging mistakes recovers nearly all of the benefit at
about half the CPU.** Require a new fit to match the first
available *training* counterexample and all previous ones.
Restart until no new error appears, the example limit is reached
or the original 100k attempts are spent. Subtract each previous
search from the available budget. No corrections at inference.

| Teacher on the unsolved groups | Verified | 4+ steps | Wrong shown fit | Search CPU s | Full CPU s |
|---|---:|---:|---:|---:|---:|
| Ordinary | 30.42% | 32.63% | 48.52% | 82.12 | 96.26 |
| Spread extra pairs | 55.38% | 50.79% | 6.55% | 284.05 | 296.40 |
| Active counterexamples | 54.29% | 49.21% | 20.75% | 128.15 | 146.10 |

Verified mining coverage overall goes from 68.78% to 78.28%,
86.07% or 85.73%, respectively. The active teacher converts
23.87% of the remaining groups from an initial incorrect fit to a
verified program. The spread and active teachers spend 62.41%
and 65.33% of allowed attempts. Processing extra examples on
every candidate is expensive. Search time includes challenging
the answers, full time also includes the final grader. Some
overlap with proposal pilots on separate cores. Independent
grading agrees on 100% of returns. See
`launch/{teacher.py,ce-collect.sh}`, `ce-{ordinary,spread,challenge}.json`,
corresponding rows and times, and `audit-ce.json`. This measures
training coverage. Transfer requires a separate comparison.

## First refit on tune

Use one example per verified training task. Map the old solutions
through the compression pass, keep the new teacher's actions in
that vocabulary and fit the same conditional model including
the lifted actions. Normalize total word weight to the original
sum. Refitting with only the old labels and prices (lifted
actions excluded) reproduces the old weights exactly.

| Teacher | 10k | 20 ms | 4+ at 20 ms | 50k | 50k CPU s |
|---|---:|---:|---:|---:|---:|
| No new labels, original policy | 70.79% | 67.01% | 53.10% | 72.51% | 9.34 |
| Ordinary search | 70.45% | 68.04% | 54.87% | 72.85% | 7.98 |
| Spread training examples | 70.10% | 69.07% | 56.64% | 72.85% | 8.11 |
| Active counterexamples | 71.48% | 70.10% | 58.41% | 73.88% | 8.16 |

This first comparison passes the 20 ms screen. The active teacher
has the largest gain and costs less than the spread teacher. The
small score difference between them could be noise. The ordinary
search refit also saves time. Expanding the learned words and
relearning the functions gives 69.42% at 10k and 72.16% at 50k
with the active teacher. Mixing the previous and new full
policies gives 71.48% and 73.20%. Fitting on only expressible
trajectories from the extended constant teacher gives 70.79%
and 73.88%. For the comparison with no new labels, trying to fit
the prices of lifted actions without any examples of them hurts,
reaching 68.38% at 10k. No incremental advantage from changing the
vocabulary. Some deterministic 10k runs overlap the constants
pilot on separate cores. Independent replay agrees on 100% of
returns. Evidence in `launch/{distill.py,ce-collect.sh,literal-and-students.sh}`,
`distill.log`, `student-*.npz`, `st-*.json` and
`audit-{st10,stfull}.json`.

### Plan to check the active teacher

Repeat 20 ms with the original policy and the three full refits in
alternating order. Compare a random subset of the new challenge
labels matched to the ordinary teacher's training size, keeping the
original normalization. Try selection seeds 0 and 1 and check
whether the sign agrees. No claim that counterexamples are
better per label without this comparison. The primary comparison
is the student using the entire challenge set vs the original
policy, with the same learned functions. The original screen
qualified it for a held-out check. Use separate mining, challenges
and refits for every preexisting training fold. Use 10k, 50k
and 20 ms with the 50k ceiling. Compare to refitting on the
ordinary teacher too. Check KodCode transfer. A pooled improvement
on 4+ steps as well as overall is required at matched cost.
For combinations with other methods use the original solver with
the same changes except the new teacher as control. Freeze before
dev.

## Challenge vs ordinary search, 2026-12-21 Pacific

**Refitting buys accuracy and speed. The evidence for the extra
step of challenging incorrect fits is smaller.** The active and
ordinary teachers both use the same lifted words as the solver,
whereas their prices were fixed in the previous policy.

| Held-out training groups | Original | Ordinary refit | Counterexamples | 4+ steps with counterexamples | CPU change vs original |
|---|---:|---:|---:|---:|---:|
| 20 ms | 68.05% | 70.04% | 70.38% | 52.11% | −5.13% |
| 10k | 70.19% | 71.36% | 71.94% | 54.63% | −14.54% |
| 50k | 73.55% | 74.96% | 75.69% | 60.96% | −17.15% |

![Verified search and corrections on held-out training groups](../reports/traced-open-search-20261220/teacher.png)

Over the ordinary refit alone the active teacher gains +0.73
points [0.24, 1.23] at 50k and +0.58 [0.10, 1.09] at 10k. The
20 ms difference is +0.34 [−0.35, 1.04]. These are secondary
comparisons and include the larger harvest from active search.
See `launch/plot-teacher.py` and the PNG metadata for the
contrasts and source digests.

At 20 ms the change from the original is +2.34 points [1.38, 3.31].
At 50k it is +2.14 [1.32, 3.01] with 17.23% less summed wall and
a 3.65 point gain on 4+ steps. Ordinary gets +1.41 [0.67, 2.20].
Intervals resample the original generating solution, paired 95%,
unadjusted. On other sources with only KodCode training the 50k
rates are 84.51%, 86.20% and 86.76%, with +2.25 [0.81, 4.11]
for the active teacher and 8.43% lower CPU vs original. At 20 ms
the same order gives 80.28%, 80.28% and 81.97%. The schedule was
paused after the second fold. Each fold had fresh interleaved
controls. The untimed gains matter more than small clock differences.

On tune the repeated 20 ms scores for original, ordinary, spread
and active are 69.07%, 68.04%, 68.73%, 70.10% in one pass and
69.07%, 68.73%, 68.38%, 68.73% in the other. The ordinary-size
challenge subsets reach 69.76% and 69.07%, then 69.42% and 68.73%.
At 50k both subsets reach 73.54% vs ordinary at 72.85%, and at
10k they reach 70.79% and 70.45% vs ordinary at 70.45%. No strong
conclusion about information per label. Independent grading
agrees on 100% of the recorded answers. See
`launch/{ce-folds-a.sh,ce-folds-b.sh,challenge-and-constant-folds.sh,challenge-remaining.sh}`,
`cr*.json`, `gf*-*.json`, `gf-grouped.json`, `student*.npz`,
`audit-cr.json` and `audit-gf*.json`.

### Can the learning loop be made much smaller?

The main question is what earns its cost on future problems.
The best teacher above comes after two earlier rounds of search
and several fits. In [PowerPlay](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2013.00313/full)
the solver can expand by finding an easy remaining lesson or by
making an old solution cheaper. Separate those mechanisms in a
finite training pool. This experiment does not invent tasks.

1. **One pass.** Begin with fixed prices and the full vocabulary
   available to the search, delayed evaluation and 10% joins.
   Train on verified trajectories with and without counterexamples.
   Use 2k and 10k attempts per training problem, extend to 50k if
   the longer pass adds useful skills. Challenge only on training
   groups. As before, spend the remaining attempts on each restart
   after adding a failing example. Fit once, with and without
   inducing functions. Normalize the full-batch loss to the same
   original supervised word mass with regularization 16 within
   each comparison. Test scaling the regularizer with the actual
   mass as a simpler alternative. If the additional searches help,
   compare also on matched random subsets of active labels and
   with the same total teacher CPU spent on ordinary search.
2. **Progressive budget.** Use the cheap learner to revisit only
   unsolved training groups. Keep the first verified path. Try
   2k then 8k or 2k then 48k, and an intermediate 8k stage if
   warranted. Keep the original action set for mining so no
   translation of learned words is necessary. Fit the same final
   learner. Compare to spending the same maximum per problem in
   one pass, and to the earlier full teacher. Also check the reuse
   of new vocabulary separately. No hidden examples at inference.
3. **Cost and transfer.** The target is within half a point of
   the active student at 20 ms or 50k on tune with at least 50%
   less training CPU and no more than 10% extra solver CPU and wall.
   Also inspect 10k and 4+ steps. Repeat clocks for finalists. Advance
   simple winners to the same held-out groups. Require improvement
   over the original learner at fixed time or equal attempts with
   lower CPU and wall, also positive on 4+ steps, and check transfer
   to other sources. Preserve the full teacher if it is materially
   better. Compare charging training once separately from the
   repeated-use case. Use a fresh registration before dev.

All pilots under `checkpoints/traced-open-20261220/`. The main
comparisons exclude inferred constants and special handling of
list outputs. Keep the generic search and learning rules isolated.

### One pass and first progressive harvest

**A refit during mining improves verified coverage.** These are
training scores. Run 2k or 10k attempts per group with fixed
prices. Reprice the primitive and lifted actions from verified
training counts. Only try still-unsolved groups in the second
stage. Each stage starts with the original shown pairs. The
active teacher can ask for a counterexample in either stage.
Require final verification on all training pairs as usual.

| Mining budget per group | Ordinary | With counterexamples | 4+ ordinary | 4+ with counterexamples | CPU s ordinary / active |
|---|---:|---:|---:|---:|---:|
| 2k | 46.96% | 49.44% | 17.84% | 18.82% | 26.29 / 32.57 |
| 10k | 60.20% | 64.83% | 35.96% | 38.76% | 67.93 / 73.64 |
| 2k then 8k | 66.10% | 71.65% | 43.68% | 49.16% | 65.14 / 83.27 |
| 50k | 67.17% | 73.84% | 46.77% | 52.95% | 117.19 / 147.05 |
| 2k then 48k | 71.75% | 79.54% | 52.39% | 61.10% | 123.62 / 157.54 |
| 10k then 40k | 73.70% | 81.34% | 56.04% | 64.89% | 138.67 / 165.78 |

CPU here includes the launch and stock grade for each search,
excludes fitting and any independent audit. The measured solver
CPU for 50k and 10k then 40k is 116.66 and 120.23 s on the active
teacher. Some overlap with feature collection on disjoint cores.
Account for the additional fit in comparisons. On tune with a
50k inference cap, the new 2k and 10k active teachers with
functions and matched mass reach 65.29% and 70.45% vs 73.88%
for the full student. At 10k they reach 62.54% and 67.35%
vs 71.48%. One pass at 10k without normalizing gets 70.10%
and 67.35% respectively. Without functions that is 69.42%
and 65.64%. Insufficient by the registered criterion.

All expected mining rows are present. For the later searches,
the entire difference between the initial and attempted groups
is explained by earlier successes as intended. Independent
grading agrees on 100% of returns. See
`launch/{discovery-and-cheap.sh,progressive-harvest.sh,teacher.py,mono.py}`,
`sm-*.json`, `sp-*.{json,npz}`, `fit-sp.log`,
`audit-{spfirst,spp,sm}.json`.

### Is it learning or the restart?

Check restarting with **unchanged** prices on the same remaining
problems at 10k then 40k with counterexamples and 2k then 8k
with and without counterexamples. Compare a marginal frequency
refit and conditioning on the task, using the same labels. Keep
the existing optimizer and the original 10% joins. With a new
verified frontier at 2k then 8k, also try a third 40k stage.
Compare to a larger ordinary budget per group, starting with
10k then 60k, so the teacher can spend as much CPU as the
active version. Extend further if needed for a training-cost
claim. For any winning active refit check subsets of its whole
harvest matched to the ordinary harvest size, seeds 0 and 1.
Credit improvement to data quality only if the sign holds in
both, else report as combined effects. The decision about final
inference still uses the earlier tune and held-out tests. Prefer
the simplest schedule that passes.

### Reproduction with the integrated teacher

The opt-in training loop in [run.py](../experiments/traced_fragments/run.py)
and matched refit in [policy.py](../experiments/traced_fragments/policy.py)
reproduce the full teacher and the 10k then 40k pilot. Programs,
attempts, join charges and grades each agree 100%. The word lists,
function definitions, centering, scales, priors and classifier weights
match exactly for both final models and the intermediate fit. The
production policy also stores the original optional failure penalty.
It is disabled in these comparisons. Independent regrading agrees
on 100% of returns. A replay timeout remains unscored. See
[commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
and `launch/teacher-reproduction.sh`, `tc-{main,c10,c10b}.json`,
`{full-student,tc-mid,tc-final}.npz` and `audit-{tc,tc2}.json`.
Only the teacher can request a counterexample, from a training
problem outside the tuning split.

## What did the restart buy?

**The gain in training coverage comes mostly from predicting the
useful actions for each problem.** With counterexamples, the
10k then 40k schedule reaches 73.11% verified on training groups
when it restarts from unchanged prices, 74.28% from learning only
global word frequency, and 81.34% with conditional prices. On
4+ steps the rates are 51.97%, 56.04% and 64.89%. These costs
differ. The corresponding solver CPU times are 112.03, 105.67
and 120.23 s excluding fitting. At 2k then 8k, the same control
sequence gives 63.42%, 64.05% and 71.65% with counterexamples
or 59.08%, 60.20% and 66.10% without them.

Repricing twice, at 2k then 8k then 40k, gives 81.59% with
counterexamples and 73.89% without, with 65.87% and 57.02%
on 4+ steps. Solver CPU alone is 100.26 vs 70.67 s. The full
mining jobs use 145.36 vs 121.71 CPU s before adding the fits.
The larger ordinary 10k then 60k control reaches 74.33% overall,
56.88% on 4+ steps, with 100.66 solver and 153.73 full CPU s
before fitting. These are training outcomes. System load was
variable, and the runs overlap some checks or single-thread fits
on other cores. The replay audit accounts for earlier successes
exactly and agrees on 100% of recorded answers. Evidence in
`launch/teacher-reproduction.sh`, `sp-{c10f,c10p,c2f,c2p,o2f,o2p,c2z,o2z,o10x}.json`,
`fit-sph.log` and `audit-sph.json`.

### Which training gains transfer?

**Much of the gain on the tuning groups survives a single
ordinary pass.** Training coverage alone would have suggested
using the teacher with the most corrections. At 50k attempts the
most successful teachers in training do a little worse on tune
than the single ordinary pass. Each final fit below uses the
same library limit and the same unscaled objective unless marked
matched. That alternative normalizes to the original supervision
mass. The intermediate refits use no learned functions.

| Teacher for the next search | 10k | 20 ms | 50k | 4+ at 50k | Solver CPU at 50k |
|---|---:|---:|---:|---:|---:|
| Original policy with learned functions | 70.79% | 65.64% | 72.51% | 63.72% | 12.17 s |
| Full active teacher | 71.48% | 67.35% | 73.88% | 64.60% | 10.96 s |
| Ordinary 50k | 69.42% | 67.35% | 73.20% | 63.72% | 9.63 s |
| Active 50k | 70.10% | 66.32% | 72.85% | 62.83% | 9.67 s |
| Ordinary 10k then 40k | 70.45% | 67.01% | 73.20% | 62.83% | 10.10 s |
| Same with matched mass | 70.10% | 67.35% | 73.54% | 62.83% | 10.04 s |
| Active 10k then 40k | 70.45% | 66.67% | 73.20% | 62.83% | 10.05 s |
| Ordinary 2k, 8k, 40k | 69.07% | 67.70% | 73.20% | 61.95% | 9.97 s |
| Active 2k, 8k, 40k | 69.42% | 68.04% | 72.85% | 63.72% | 9.40 s |
| Ordinary 10k then 60k | 70.10% | 67.70% | 73.54% | 62.83% | 10.75 s |

Without learned functions the single ordinary pass reaches
65.98%, 64.60%, 71.48% in the same order of budgets, or
66.67%, 65.29%, 72.85% with matched mass. The cheaper 2k then
8k active student with functions reaches only 70.45% at 50k.
Scale and small clock differences make the ranking uncertain.
Clocks here are single runs under variable load. Independent
grading matched 100%, with late returns counted as misses.
See `launch/{progressive-transfer.sh,mono.py}`, `pm-*.json`,
`sp-*.npz` and `audit-pm{10,ms,50}.json`.

**Check simplicity first.** Repeat the deadlines in both
orders including the [early library update](traced-open-search.md#can-a-solver-consolidate-skills-through-replay-2026-12-21-pacific).
If the single ordinary pass still meets the tune criterion
on the mean of the repeats, confirm that recipe on the same
held-out training groups including KodCode transfer. Include
its active counterpart. These two teachers have fixed prices
and no cross-task state. Their initial training searches can
be shared across folds by restricting which verified rows enter
induction and fitting. All subsequent learned searches and fits
are separate per fold. Compare the least expensive progressive
fit that also passes, preferring fewer stages and no mass
calibration. Keep the full student as reference.

### Deadline repeats and smaller learners to confirm

The ordinary single fit with function induction reaches 67.01%
and 66.32% at 20 ms, mean 66.67% vs 66.84% for the full active
teacher and 65.81% for the earlier library policy. It matches
the full student on 4+ steps at 53.54% and uses nearly identical
solver CPU and summed wall. Training cost is approximately
120.61 CPU s, compared to more than 420 CPU s even with the
[faster reproduction](traced-open-search.md#delaying-execution-on-traced-dev)
and the less expensive challenge job. These are estimates from
separate runs, including fitting and excluding the audit. Allow
for load and startup overhead. The corresponding single active
pass averages 65.81%.

Among the progressive recipes, the relatively cheap 2k, 8k,
40k ordinary teacher averages 66.67% and only 50.44% on 4+.
The active version gives 67.01% and 53.98%. Learning functions
early gives 67.18% and 53.10%. On this evidence ordinary once
is the simpler competitive option. The repeated clocks had
2.29% late misses and all independent grades agree. See
`launch/discovery-and-replay.sh`, `pmt{a,b}-ms-*.json`,
`audit-pmt.json`, `fit-spp.log`, `sp-o50.time` and `ce-challenge.time`.

Confirm ordinary once and active once. Include 2k, 8k, 40k
ordinary as the cheapest progressive fit in the repeats.
For 2k then 48k, which also merits a repeat from the first
screen, check against the same single fit, progressive and
full teacher. If similarly competitive, include it as the
two-stage control. Use the same held-out folds, same fresh
controls and the same run order reversal as for the full
teacher. Score the actual models, with no label-mass adjustment
that would require training from another recipe.

### Cheapest progressive control

Repeating 20 ms with 2k then 48k ordinary training gives 68.38%
and 67.70%, averaging 68.04% vs 67.35% for the single ordinary
pass and 67.18% for both 2k, 8k, 40k ordinary and the full
active student. Average 4+ scores are 54.42% except for
the three-stage ordinary fit at 51.33%. This is close enough
to advance both the two-stage and three-stage versions.
Every recorded answer regraded identically. See
`launch/cost-folds.sh`, `pmx{a,b}-ms-*.json` and `audit-pmx.json`.

## What transfers from the cheaper teachers?

**Keep the full refit as the main candidate.** Pool the
excluded training groups. In the last column train only on
KodCode and evaluate on groups from other families. The
original is the earlier two-pass library. The full refit
adds search with counterexamples and learns prices for
the complete vocabulary.

| Teacher | 20 ms | 10k | 50k | 4+ at 50k | Transfer at 50k |
|---|---:|---:|---:|---:|---:|
| Original | 67.85% | 70.19% | 73.55% | 57.30% | 84.51% |
| Single pass | 69.41% | 70.77% | 74.14% | 58.29% | 85.63% |
| Single pass with counterexamples | 69.70% | 71.12% | 74.72% | 59.27% | 85.92% |
| 2k then 8k then 40k | 69.75% | 71.12% | 74.72% | 59.13% | 84.23% |
| 2k then 48k | 69.31% | 71.16% | 74.91% | 58.99% | 83.94% |
| Full refit | 70.29% | 71.94% | 75.69% | 60.96% | 86.76% |

At 50k, two-stage training improves on the original by
1.36 points [0.25, 2.47], using 18.26% less solver CPU and
17.85% less summed wall. The full refit uses 16.26% less CPU
and 15.93% less wall than the original. Its advantage over
two-stage training is uncertain on the pooled groups at
+0.78 points [−0.24, 1.80], stronger on other families at
+2.82 [0.87, 5.01]. It also spends more solver time on the
transfer set, 5.24% more CPU than the original there. Single-pass
correction vs single-pass ordinary gives +0.58 [−0.05, 1.24]
on the pooled groups. Intervals are paired 95% by generating
solution, without selection adjustment. These results show
why verified coverage during training is a poor proxy for
transfer. The [stream experiment](traced-stream-learning.md)
separates learning while solving from revisiting old tasks.

All independent grades agree, all intended groups are present
and no late return counts as a solve. A separate profiling
job on other cores overlapped part of the clock runs. See
`launch/{cover-resume.sh,pairfold.py}`, `gs*-*.{json,npz}`,
`audit-gs*.json` and `gs-grouped.json` in the experiment folder.

## Freeze the counterexample student for dev, 2026-12-21 Pacific

**Prediction.** The [held-out training gains](#challenge-vs-ordinary-search-2026-12-21-pacific)
will carry over, especially at short budgets. The main
comparison is the full student (`full-student.npz`) vs
the original learned policy with the *same* 96 functions
(`verified96.npz`), delayed execution, lifted operations and
10% reserved for joins. The student was fitted on additional
training solutions acquired through counterexamples. Neither
solver sees private examples, grades or other evaluation tasks.
This is a new method on a previously inspected dev set. No
parameter or method selection from dev. No locked test.

- At 20 ms including pricing, program construction and return,
  use a 50k attempt ceiling and timed joins. Run fresh alternating
  orders, seeds fixed, three repetitions. Primary read is the mean
  change. Check individual signs and a paired 95% bootstrap by
  source, keeping repeats together. Target +1.5 percentage points,
  positive on 4+ steps and on problems beyond whole-program
  replay, with no increase in mean solver CPU or summed wall.
  Report a possible effect separately from a clear one if the
  source interval crosses zero. Check that late answers never
  score. Compare to a matched ordinary refit without challenges
  before attributing the change to feedback. Include fixed
  prices and the earlier policy without learned functions.
- At 10k, 50k and 75k attempts try the same policies. Include
  the older eager 50k learner for continuity. Check at 100k
  for spending the savings, extending fixed and the original
  library control to 125k or 150k as needed. Cover cheaper
  short controls also with 12.5k, 15k or 20k as needed.
  Compare 10k, 50k, 75k and 100k students with the nearest
  original cap covering **both** CPU and solve wall. Repeat
  close cost comparisons with reversed order and use the
  median. Report whether the previous 64.83% at 75k improves
  at its compute. A speed claim needs 15% savings on both
  clocks and no loss in solve rate. Use VM executions as a
  separate diagnostic. Compare 4+ steps, other sources and
  tasks beyond full replay. Check all returned programs by
  independent grading.
- As secondary checks, compare at 1M attempts with the same
  list decomposition as the earlier 66.50% policy. Include
  direct search and both learners under the new engine.
  Check the 1.5 s deadline with list decomposition as well,
  with a 1M ceiling. Avoid optimizing the decomposition.
  Check transfer at 20 ms and 50k after training only on
  KodCode, scoring the other traced families. Separately
  evaluate frozen models on just the world-v3 dev half
  at 20 ms and 50k. Transfer is diagnostic.
- Report the full training cost separately. Also try to
  reproduce the exact policies from scratch with delayed
  execution and no second search of earlier successes.
  Independently regrade the harvest and compare the actual
  induction, paths and parameters. If they differ, revert to
  the original training commands for the cost. Charge library
  construction separately for reuse and show what happens if a
  single pass must pay for every prior training search and fit.
  Count all jobs from launch with the same native build, and
  solver CPU and elapsed time inside calls separately. Compute
  includes unsuccessful calls. Apply all normal safety limits.

Replay uses the union of original and additional verified
training programs for the active teacher. For analysis of
ordinary vs active also check the union of both harvests.
Use a separate stream registration for models trained on
unverified paths. Keep evidence under the existing checkpoint
folder. Only the original vs full student at 20 ms is primary.
All other contrasts are descriptive.

## Training from scratch with and without duplicated work

**The deployed parameters reproduce exactly with less work.**
All times include fitting, startup, search and ordinary
grading from a fresh process per step with the same native
build available. The original recipe harvests 50k then 100k
and fits the library. The final stage challenges incorrect
fits on the remaining problems with 100k. The cheaper recipe
uses delayed evaluation throughout and skips solved groups
in the second search too. This preserves the first verified
path. Both recipes use the same final challenge stage.

| Cumulative through | Original CPU s | Original elapsed s | Cheaper CPU s | Cheaper elapsed s |
|---|---:|---:|---:|---:|
| First prices | 131.69 | 21.79 | 66.45 | 12.99 |
| Original library | 309.85 | 51.58 | 156.93 | 29.82 |
| Full counterexample student | 488.39 | 81.58 | 309.00 | 55.60 |

The regraded programs, actions, grades and attempt counts
agree on every common search. The words, induced functions,
priors, normalization and weights of the original and cheaper
builds match the models used on dev. One unused statistic
changes when previously solved problems are skipped. Its
estimate of failure risk includes unsuccessful later paths.
Risk pricing was disabled in these evaluations. Use the
original build for experiments using that statistic. Training
costs are separate from validation solve costs. The above
jobs ran at different host loads, so read the magnitude of
the savings as approximate.

See `launch/{memory-and-cold.sh,original-training-cost.sh,watchfit.py}`,
`{ct,co}-*.monotonic.json`, `{ct,co}-*.npz` and
`audit-{ct,co}-mine.json` in the experiment folder.

## Correcting a training fit helps at 20 ms on dev

**57.78% → 59.44% at the same deadline.** Teaching the same
library with counterexamples clears the registered 1.5 point
target. The improvement over a matched extra round of ordinary
search is smaller. New [paired figure](../reports/traced-open-search-20261220/dev.png)
and [commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).
The student only changes prices. Inputs at evaluation are the
shown examples. All policies below use delayed execution.

| Training at 20 ms inference | Solve | 4+ steps | Beyond replay | Solver CPU s | Summed wall s |
|---|---:|---:|---:|---:|---:|
| Fixed prices | 49.83% | 21.44% | 38.43% | 6.29 | 6.66 |
| Original prices without functions | 57.28% | 30.33% | 44.57% | 5.46 | 5.78 |
| Original prices with functions | 57.78% | 30.89% | 44.79% | 5.43 | 5.74 |
| Extra ordinary verified search | 58.28% | 31.78% | 45.32% | 5.31 | 5.63 |
| Challenge wrong training fits | **59.44%** | **33.00%** | **46.74%** | 5.28 | 5.59 |

The paired change vs the original library is +1.67 percentage
points [0.49, 2.88], positive in each alternating comparison.
The 4+ change is +2.11 [0.23, 4.17]. On other source families
the change is +1.26 [0.09, 2.63], still with mixed training.
Mean solver CPU falls 2.65%, summed solver wall falls 2.59%
and VM executions rise 1.69%. Including launch and grading,
CPU changes by −0.31% and elapsed by −0.51%. Treat this as a
gain in solve rate at a fixed deadline. There is no evidence
here of a large speedup.

Extra ordinary search uses the same attempt allowance as the
challenge pass. Challenging wins by +1.17 points [0.24, 2.14].
Corrective search did cost more at training time. After excluding
all problems solvable by replay of a verified program from either
archive, the advantage is +1.42 [0.48, 2.50]. Against the original
library on that subset, it is +1.95 [0.57, 3.44]. Replay uses the
full grader, including hidden pairs, solely as a diagnostic. The
original pool covers 23.17% of dev and agrees with the earlier
audit on 100%. Adding challenge paths reaches 25.83%. The union
with the ordinary paths has the same coverage. The overall
difference could reflect both improved coverage and better search.
The subset rules out direct reuse of a complete archived answer
as the sole explanation.

Intervals are paired 95% percentiles over connected sources,
keeping repeated executions of each problem together. Source
overlap of train with dev is 0.00%. Intervals condition on the
recorded timings. No adjustment across secondary comparisons.
Every answer was independently regraded, with 100% agreement.
No late answers received credit. These are repeated measurements
on a previously seen dev set. No locked test.

Evidence in `checkpoints/traced-open-20261220/` in the main
checkout includes `launch/{counterexample-dev.sh,aggregate.py,devgroups.py,archive.py,archive-replay.sh,plot-dev.py}`,
`ad-*.json`, `audit-ad.json`, `audit-{orig,active,both}-replay.json`
and `archive-union.log`. The first separate replay was interrupted.
A fresh union replay completed with 0.00% uncertain classifications.
The shell stopped during subsequent stream comparisons. Those
were completed separately with `launch/finish-archive.sh`.

## Repeated dev costs at fixed work

**The 75k student reaches 65.67% with less median solver
CPU and wall than 64.83% for the original library.** The
difference of +0.83 points [−0.36, 2.14] is inconclusive.
Similarly, at 50k the difference is +1.00 [0.00, 2.05].
The clearer benefit of learning from counterexamples is
[at short deadlines](#correcting-a-training-fit-helps-at-20-ms-on-dev).

| Attempt cap | Fixed | Library | Student | 4+ student | Library CPU / wall s | Student CPU / wall s |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 51.83% | 60.33% | 61.17% | 35.00% | 11.29 / 11.97 | 10.12 / 10.72 |
| 50k | 59.50% | 64.00% | 65.00% | 39.33% | 35.30 / 37.07 | 31.56 / 33.14 |
| 75k | 61.67% | 64.83% | 65.67% | 40.33% | 48.38 / 50.44 | 44.32 / 46.55 |
| 100k | 61.83% | 65.00% | 65.83% | 40.67% | 61.19 / 64.24 | 55.53 / 58.23 |

The library at the same cap covers both student costs
throughout. At 75k the reductions are 8.39% and 7.72%,
below the speed threshold. VM executions fall only 1.18%.
The 75k change at 4+ is +1.33 [−0.68, 3.56], on problems
beyond replay +1.35 [−0.23, 3.09] and on other sources
+0.54 [−0.79, 1.92]. An extra round of ordinary verification
gives 60.67%, 64.83% and 65.17% at 10k, 50k and 75k.
For context, fixed search given enough extra attempts to
cover both solver clocks scores 54.00% at 15k, 61.67% at
75k, 61.83% at 100k and 62.33% at 125k.

The [earlier eager learner](traced-open-search.md#repeated-costs-on-dev)
at 50k reaches 62.67% with 53.32 CPU and 56.03 summed
wall seconds. At 75k the student gains +3.00 [0.85, 5.29],
+4.33 [0.94, 8.08] at 4+ and +3.60 [0.90, 6.45] beyond
replay. Solver CPU falls 16.88%, summed wall falls 16.92%
and VM executions fall 6.38%. With process start and grading
the reductions are 12.38% and 11.49%. This combines learning
functions, corrections and delaying execution. The student
at 100k exceeds both costs of the 50k eager reference.

All repeated cells reproduced programs, actions, attempts,
executions and grades exactly. Use clock medians for repeated
cells at 50k to 100k, single measurements at lower caps,
125k and for the extra ordinary pass. Host load varied.
Regrading agrees on every returned program. Evidence
`launch/cost-repeats.sh`, `adr*-*.json`, `adr-summary.json`
and `audit-adr.json` in the same folder.

## Does learning transfer to other problem sources?

Training solely on KodCode and scoring only CodeIO and
hand-written traced dev tasks, the counterexample student
beats fixed prices at 20 ms. The gain over the same library
without corrections is uncertain. The advantage shrinks at
a larger attempt cap.

| Traced dev outside KodCode | 20 ms | Solver CPU vs fixed | 50k | Solver CPU vs fixed |
|---|---:|---:|---:|---:|
| Fixed | 51.40% | — | 61.52% | — |
| KodCode library | 58.27% | — | 63.69% | — |
| KodCode student | **59.35%** | −12.22% | 63.41% | +2.44% |
| [Halfway, ungraded](traced-stream-learning.md#the-cost-of-not-seeing-grades) | 56.37% | −9.82% | 62.33% | +27.07% |
| Final fit, ungraded | 57.36% | −11.97% | 63.41% | +8.54% |

Against fixed the student gains +7.95 points [4.71, 11.54]
at 20 ms and +1.90 [−1.65, 5.36] at 50k. Against the library
these are +1.08 [−0.18, 2.44] and −0.27 [−1.94, 1.30].
The clock comparisons restrict costs to the same held-out
sources as the scores.

World-v3 **dev** is a more distant check. With all traced
training sources, the student changes fixed 20.16% to 22.61%
at 20 ms, +2.45 points [−0.26, 5.30], and fixed 27.52% to
26.36% at 50k with 30.51% more CPU. Halfway without grades
reaches 23.13% and 28.68%. The 50k cost is 34.11% higher
than fixed. Intervals include zero for both gains. No
training on world dev, no use of world evaluation or the
traced locked test. All regrades agree with no late
answers credited. See `launch/cross-family-dev.sh`,
`a{x,w}-summary.json`, `audit-{ax,aw}.json`,
`studentx-challenge-full.npz`, `nbx-online-blind.npz`
and `gkx-half.npz` in the same folder.

## What survives at a long budget?

This initial 1M comparison uses the earlier list decomposition
throughout the table. See [the repeated comparison](#repeating-the-deadline-comparison)
for timing with the same engine in both learned policies.
The gap to the earlier solver is clear. The additional
effect of teaching the library with counterexamples is small.

| Frozen policy | 1.5 s | 4+ | Solver CPU s | 1M only | 4+ | Solver CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, delayed | 65.33% | 41.33% | 163.70 | 65.33% | 41.67% | 357.73 |
| Earlier prices, eager | 66.17% | 41.33% | 206.38 | 66.50% | 41.67% | 788.48 |
| Learned functions, delayed | 68.17% | 44.33% | 165.36 | 69.00% | 46.00% | 463.27 |
| Counterexample student, delayed | **68.33%** | **44.67%** | 155.38 | **69.50%** | **46.33%** | 411.51 |

Both comparisons cap proposals at 1M. At the additional
1.5 s deadline, the student gains +3.00 points [0.50, 5.56]
over fixed, +2.17 [0.16, 4.31] over earlier and +0.17
[−0.89, 1.24] over the original library. It uses 5.08%,
24.71% and 6.03% less solver CPU respectively. This is a
single timed order. Treat small gaps as inconclusive.

With only the attempt cap the student gains +3.00 points
[0.84, 5.26] over the earlier policy. It gains +4.67
[1.27, 8.42] on 4+ steps and +3.60 [0.91, 6.48] on dev
beyond verified whole-program replay (56.40% → 60.00%).
The savings are 25.80% of VM executions, 47.81% solver
CPU and 47.93% summed solver wall. Part of the cost-only
comparison ran during other untimed jobs on separate cores.
The student uses **15.03% more** solver CPU than fixed at
the same attempt cap. The +0.50 [−0.67, 1.69] vs the
original library is uncertain. The same student without
list decomposition gets 69.17% vs 68.83% without
corrections. With the older eager reference that gives
+2.67 [0.51, 4.92] even without the specialized decomposition.

All answers regrade identically. No answers returned past
the deadline count. A previously used dev set, no locked
test. See `launch/{million-dev.sh,aggregate.py,plot-large.py}`,
`ah-*.json`, `ah-summary.json` and `audit-ah.json`.

### Charge training to this one pass

**Prediction.** At long budgets, spending all prior learning
costs on additional fixed search still leaves a solve gap.
Test this with a fresh monotonic clock from process launch,
the same prebuilt native code, identical decomposition and
independent grades. Use the cheaper exact rebuild above and
charge each training search, fit and library construction.
The primary cold comparison is the 1M counterexample student
with all that training vs fixed at the smallest larger cap
covering its total job CPU **and** elapsed. Test fixed 1M,
1.5M, 2M, 2.5M, 3M and if needed 4M or 5M. Stop extending
when both clocks are covered or fixed stalls on resource
limits. Include the learned library before counterexamples
with its own cost, and the original price policy with the
delayed engine. As a separate check, try the full ungraded
fit from seed 0, including the entire price-only training
stream and final fit. Give no credit for the training answers.

Repeat close timing comparisons in reverse order and use
medians. The host load during the initial 1M comparisons
differed, so use a fresh block for the primary cold read.
Also repeat 1.5 s with orders rotated, both original and
delayed price policies as controls. Keep the ungraded learner
separate. No changes in parameters. A positive paired effect
with a 95% source interval above zero, positive on 4+ steps,
and both costs covered is evidence of an improvement at cold
start. Otherwise label the gap uncertain. Include the paired
beyond-replay check. Check that the role of execution order
is separable from that of learning functions. No work on
the locked test.

### Charge training to the older learner too

The first cold runs reproduce every training path and all
fit parameters. The delayed original learner reaches 66.50%
at 1M, vs 69.00% for the learned functions alone and 69.50%
with corrections. All three use the same delayed engine and
the same list decomposition. The warmed comparison to the
original learner gives +2.50 points [0.78, 4.37] for functions
alone and +3.00 [0.84, 5.26] with corrections. The comparisons
including training vs fixed are still running. At 2M, fixed
search has yet to cover both clocks for the latter.

**Stronger cold control.** A free choice of how to use compute
includes spending it on a simpler learner. Give credit for
the same fast rebuild to the original price-only policy.
Fit it on the same first and second searches, leaving out
the function discovery step. Check equality to the original
parameters. Charge the appropriate full training cost in each
case. Compare at 1M, and for policies costing more, allow the
original 1.25M, 1.5M and then 2M if needed to cover both clocks.
Use the first covering control and repeat close comparisons
with reversed order. Keep the same decision rule and report
the closest single-run comparison as well if timings vary.
Predict the learned functions alone will still gain at least
two points. This is a follow-up to an observed fixed-attempt
result. Keep all policies and solvers frozen.

## Training and one dev pass

![Solve rate and full cost](../reports/traced-open-search-20261220/cold.png)

**At long budgets the learned functions pay for their own
training.** With the same 1M cap and the same engine, adding
a library and learning prices on the shorter expressions
reaches 69.00% vs 66.50% for the original price learner. With
all training charged to this single pass it uses 2.63% less
CPU and 2.34% less elapsed time. The paired gain is +2.50
points [0.78, 4.37], +4.33 [1.38, 7.66] on 4+ steps. The
time difference is small, with the same sign in every order.
A smaller gap on the previous short-budget cold tests did
not pay for training.

| Search | Attempt cap | Dev | 4+ | Train CPU s | Combined CPU s | Combined elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 1M | 65.33% | 41.67% | — | 330.48 | 44.19 |
| Fixed | 1.5M | 65.50% | 42.00% | — | 510.05 | 68.17 |
| Fixed | 2M | 65.33% | 42.00% | — | 642.96 | 85.81 |
| Fixed | 2.5M | 66.00% | 42.33% | — | 831.09 | 110.62 |
| Earlier learner | 1M | 66.50% | 41.67% | 141.39 | 576.05 | 85.12 |
| Learn functions | 1M | 69.00% | 46.00% | 141.84 | 560.92 | 83.12 |
| Also challenge incorrect fits | 1M | **69.50%** | **46.33%** | 277.87 | 668.37 | 101.95 |
| Ungraded final fit | 1M | 67.33% | 44.00% | 105.54 | 483.26 | 82.31 |

The primary corrected student gains **+3.50 points [1.19,
5.90]** over fixed at 2.5M, the first control covering both
clocks. It saves 19.58% total CPU and 7.84% elapsed. The
4+ gain is +4.00 [0.60, 7.66]. Beyond replay of any verified
training answer, it improves 56.63% → 60.00%, +3.37
[0.69, 6.24]. The simpler library learner clears its own
covering budget of 2M by +3.67 [1.57, 5.88], with 12.76%
less CPU and 3.13% less elapsed. The ungraded learner also
costs less than 2M fixed but its +2.00 [−0.50, 4.41] is
uncertain. Beyond replay of its own ungraded submissions
it gains +2.05 [−1.23, 5.24]. These learners differ in how
they collected their training programs.

**What changed?** The corrected learner finds programs fitting
the shown examples on 91.33% of tasks vs 91.67% for fixed at 2.5M.
Among returned programs, 76.09% vs 72.00% pass hidden
grading. Transitions between wrong and right answers account
for +3.17 [1.00, 5.43] of the +3.50 points. Transitions between
no program and a right answer explain +0.33 [−0.48, 1.17].
Likewise for the library learner vs the earlier price learner,
+2.33 and +0.17 of +2.50. These are descriptive paired
transitions. They motivate a [separate test of feedback
from rejected answers](traced-relative-feedback.md).

Full jobs include startup, data loading, training searches,
fits, deployment and grading with the same prebuilt engine.
The later independent audit is outside both budgets. All
solvers defer work and use identical list decomposition.
We summed stages within each order before taking medians.
The entire build and close comparisons ran in rotated order.
The 1M and 1.5M fixed readings are single controls. Fitted
weights, words, output programs and attempts reproduce exactly
across the repetitions. Every grade agrees on independent
replay. The unused optional failure statistic differs in the
faster rebuild. The intervals resample generating programs,
conditioning on the trained model. Dev has informed prior
investigation and the locked test remains untouched.

See `launch/{cold-dev.sh,cold-repeat.sh,cold-price.sh,fullcost.py,transition.py,plot-cold.py}`,
`cd-costs.json`, `cd{,r2,r3}-*.{json,npz}`, `cd-summary.json`,
`cd-2500-summary.json`, `cd-ungraded.json`, `cd-changes.json`
and `audit-cd*.json` under the campaign directory.

### Cold comparison to extra search by the original learner

The earlier price learner at 1.25M nearly matches the cost
of learning functions with corrections at 1M. It uses 665.22
vs 668.37 CPU seconds and 97.38 vs 101.95 elapsed. At 1.5M
it covers both (759.33 and 111.06 seconds). Both controls
reach 66.50% vs **69.50%**, +3.00 points [0.84, 5.26].
The corrected learner saves **11.98% CPU and 8.21% elapsed**
against the covering control, including generating its own
training data and fitting. On 4+ it gains 41.67% → 46.33%
and outside the whole-answer archive 56.40% → 60.00%.
This establishes a gain for the combination over the earlier
learner. The increase from adding corrections to learned
functions alone is still uncertain.

All returns replayed. See `cd-prev-1500-summary.json`,
`cd-extra-costs.{log,json}`, `launch/plot-cold-coverage.py`,
`audit-cd-prev-1500.json` and
`audit-cd-prev-1250-1500r2r3.json` in the campaign directory.

## Repeating the deadline comparison

![Matched engines with and without a deadline](../reports/traced-open-search-20261220/large.png)

**The gains survive a common 1.5 s deadline.** Under the
same fast engine, the earlier prices give 66.17% and
learning functions gives 68.11%, +1.94 points [0.28,
3.70]. The 4+ change is +3.33 [0.61, 6.38]. The corrected
learner gives 68.28%, +2.11 [0.11, 4.21] over earlier
and +0.17 [−0.89, 1.22] over learning functions alone.
The latter difference remains uncertain. Outside the
archive of verified submissions, 55.96% → 58.35% with
corrections, +2.40 [−0.08, 5.04]. Unlike the result
without the deadline, this interval includes zero.

| Policy | Dev | 4+ | Search CPU s | Job CPU s | Job elapsed s |
|---|---:|---:|---:|---:|---:|
| Fixed | 65.33% | 41.33% | 165.06 | 173.87 | 23.31 |
| Earlier, eager | 66.17% | 41.33% | 207.46 | 217.85 | 29.62 |
| Earlier, delayed | 66.17% | 41.00% | 180.35 | 190.88 | 25.87 |
| Ungraded final fit | 66.72% | 42.78% | 153.10 | 163.52 | 22.29 |
| Learn functions | 68.11% | 44.33% | 166.82 | 177.70 | 24.12 |
| Also correct training fits | 68.28% | 44.56% | 157.42 | 168.74 | 22.89 |

All policies use the same decomposition and 1M attempt cap.
Only the eager control uses the old execution order. Changing
the engine alone saves 13.07% solver CPU for the original
model with no net gain. Adding functions to the fast version
saves another 7.51%. Using corrections saves 12.72% relative
to the fast original. The corrected learner beats fixed by
+2.94 points [0.44, 5.51] with 2.95% less job CPU and 1.82%
less elapsed. The ungraded gain over fixed is uncertain at
+1.39 [−1.08, 3.78].

These costs cover deployment, including process startup and
grading for the job columns. As a separate projection, charge
the [measured training jobs](#training-and-one-dev-pass) to the
corresponding orders before taking medians. The earlier fast
learner uses 332.18 CPU and 52.00 elapsed seconds. Functions
alone use 319.33 and 50.70, saving 3.87% and 2.50%. With
corrections the totals rise to 446.90 and 72.27. At this
deadline the extra correction pass does not pay back in one
deployment. The training times came from the earlier block.

Scores average rotated orders and times are medians, with
paired intervals over generating programs. All grades
checked, no late credit. No changes to the learned policies.
See `launch/{long-deadlines.sh,deadline-accounting.sh,project-clock.py,plot-large-repeat.py}`,
`cl-{summary,extra,self,projected}.json` and
`audit-cl.json`. The earlier single timing remains above
for comparison.

## Does the order of learning matter at a fixed practice budget?

### Before shortening the whole curriculum, 2026-12-26 Pacific

The [two-stage learner](#what-transfers-from-the-cheaper-teachers)
spent 2k attempts searching and then up to 48k with learned
prices on unresolved requests. It learned functions only
afterwards. [Shortening the final pass](traced-choosing-what-to-practise.md#shorter-final-searches-preserve-transfer-on-tune)
of the full student looks promising. Try combining the two.
The question is when an extra round of learning beats extra
attempts with the previous policy. This applies to any
solver that can use its discoveries to change its vocabulary.
Related ideas include [bootstrapping search](https://arxiv.org/abs/2305.16945)
and [learning a library from solved problems](https://arxiv.org/abs/2006.08381).

* Primary schedule **2k, 48k, 50k**. Start with the original
  language and prices. Learn prices, then search the remaining
  requests using them. Learn recurring functions and new prices.
  Allow counterexamples on the third pass and refit the prices
  over all the verified solutions. Stop working on each request
  after a verified success. All stages use delayed execution and
  cached calls. Use the original lifted operations and 10%
  joins during the last pass with learned functions and at
  deployment. Use those same fixed operations and joins on
  both single 100k controls, to isolate corrections.
* Hold the maximum total attempts fixed. Compare 50k then
  50k with functions and corrections on the second pass,
  and a single 100k search with or without corrections.
  Read the policies learned at 50k cumulative work as well.
  For references use the full 50k, 100k, 100k, and that
  same schedule with the final pass shortened to 50k.
  For a closer control on feedback, try 2k, 48k, 50k
  without counterexamples in the final search. All
  methods verify answers and induce a library for deployment.
  Count training grades, learning, loading and deployment.
  A per-request ceiling does not equalize total cost.
* Predict the primary schedule will save at least 20%
  on both CPU and elapsed against the full teacher at
  50k deployment, within 0.5 points overall and one
  point at 4+ on tune. Compare at 10k too. Compare 1M
  for the primary, references, and the simplest shorter
  recipe within those accuracy margins at 50k. Prefer
  fewer passes, then fewer attempts and no corrections
  on a tie. Record training coverage and use of new
  functions separately from solving new problems.
* Confirm qualifying schedules with independent fits
  on the complementary training groups. Rotate timing
  order and pay for all training stages. When reinvesting
  savings, use the same cap grid and paired comparisons
  as for [shortening the last pass](traced-choosing-what-to-practise.md#before-repeating-all-changed-stages).
  Require a positive lower 95% bound by source and a 4+
  improvement at an affordable point to claim a solve
  gain. A cheaper recipe has to retain the accuracy
  margins above. Attribute benefits to spending time
  on learning between passes only against the controls
  at covered cost. No dev selection or locked test.

Private scripts and outputs under
`checkpoints/learning-value-20261221/`, prefix `stg`.

## Can a solver avoid making the same mistake after it learns?

### Before replaying failures, 2026-12-26 Pacific

Refreshing the policy or library changes the order of
search. Each new search currently starts from the original
visible examples. On training tasks, a previous proposal
may already have earned a counterexample when it was graded.
How useful would that earlier piece of information still be?
This asks whether a negative test has value after a change
of representation. It complements [selecting retries](traced-choosing-what-to-practise.md#which-earlier-answers-predict-useful-retries).

* Use the existing three stages in `md` on the mining side,
  plus the corresponding independently trained `rr` runs
  as sensitivity checks. From each rejected answer in the
  first two stages, recover the first **training** pair that
  rejects it. A solver keeping the pair online could record
  it when grading. Replay that test on the next proposal on
  the same task. Compare reuse of the most recent rejection,
  the first rejection and the union. Use a random training
  pair per distinct remembered test as control, averaging
  over choices where cheap. Also ask if the code itself repeats.
  Never test on a hidden pair in tune or dev here.
* Measure the share of attempts ending at a rejected answer
  which a previous counterexample would have exposed.
  Include earlier restarts inside the third stage. Distinguish
  this from actual savings. Knowing the answer is wrong does
  not tell the learner where to find a better one. At best
  that test can remove a restart, and a longer set of examples
  can raise the price of search. Measure potential for
  recovering new labels separately from attempts.
* Predict the union of earlier mistakes will identify at
  least twice the failures of a random panel. Require an
  opportunity of at least 10% of all third-stage attempts,
  or at least 2% of all training tasks where that last
  stage ends in a wrong fit the earlier tests reject.
  Otherwise stop. If promising, compare carrying the actual
  tests to equal numbers of random tests in live training,
  keeping the original visible features and validation.
  Require a benefit to new searches with the training
  cost included before proposing a change.

Evidence under `checkpoints/learning-value-20261221/`.

## Older tests catch frequent mistakes but little expensive work

**Do not change the training loop.** Earlier counterexamples
could have rejected 71.93% of the wrong answers on the
second pass. Yet the searches ending in these mistakes
spent only 1.34% of all second-pass attempts. Reuse matters
even less for the final fit. Across all training tasks,
just 0.15% ended the last pass with an incorrect answer
also rejected by a remembered test.

| Stage | Rule-out method | Rejections detected | Share of stage attempts ending there |
|---|---|---:|---:|
| Second | Same expanded program | 57.89% | 0.88% |
| | Prior test | 71.93% | 1.34% |
| | Random test | 44.49% | 0.84% |
| Third | Same expanded program | 28.34% | 1.62% |
| | Earliest remembered test | 47.17% | 3.76% |
| | Most recent test | 47.57% | 3.65% |
| | All remembered tests | 49.19% | 3.92% |
| | Same number at random | 46.79% | 10.63% |

Only 2.81% of requests reaching the final stage had
distinct counterexamples from both earlier searches.
On the independent fits the opportunity is 4.31% to 5.20%
of final-stage attempts. The share of training tasks
ending in a wrong answer those tests catch is 0.15% to
0.29%. Neither clears the screen.

Reconstructed the expanded code of each intermediate
rejection and checked the counterexample index by replay
on the training pairs. The random column is the exact
expected detection rate under uniform sampling without
replacement. The final pass already adds tests on each
restart. Later failures can repeat a pattern or pass a
remembered test that was already included. The difference
from random therefore mixes the difficulty of the program
with the redundancy of the tests. No assumption that a
random pretest would save this much work. See
`launch/carry.py`, `reuse-errors.json` and `reuse-errors.log`.

## A brief first search leaves enough experience to learn, 2026-12-26 Pacific

[Training, use of learned functions, transfer and cost](../reports/learning-value-20261221/teaching-stages.png)

**The shorter schedule met its cost target on tune.** Search
for 2k attempts, learn prices and try another 48k on misses.
Learn functions, then allow up to 50k with corrections on
what remains. Solve rate at 50k deployment was 74.91% vs
73.88% with 50k, 100k, 100k training. Total CPU fell 37.82%
and elapsed 29.34%. The solve change of +1.03 points has
a paired 95% interval of [−1.74, 3.75]. Training solves
fell from 85.73% to 81.73%. All variants verify their
training submissions and build a library before deployment.

| Practice limits | Final corrections | Training | 10k | 50k | 4+ at 50k | Use learned calls |
|---|---|---:|---:|---:|---:|---:|
| 50k, 100k, 100k | Yes | 85.73% | 71.48% | 73.88% | 64.60% | 47.91% |
| 50k, 100k, 50k | Yes | 84.56% | 71.48% | 74.23% | 65.49% | 47.22% |
| 2k, 48k, 50k | Yes | 81.73% | 71.13% | 74.91% | 65.49% | 49.08% |
| 2k, 48k, 50k | No | 75.01% | 70.79% | 74.91% | 67.26% | 49.54% |
| 50k, 50k | Yes | 82.95% | 70.45% | 72.85% | 62.83% | 49.06% |
| 100k | Yes | 77.69% | 71.48% | 73.54% | 62.83% | 47.66% |
| 100k | No | 69.80% | 71.82% | 74.57% | 66.37% | 48.39% |
| 2k, 48k | No | 62.83% | 68.04% | 73.20% | 64.60% | 48.83% |
| 50k | No | 58.11% | 69.76% | 73.54% | 64.60% | 50.47% |

The last column is conditional on a correct 50k answer.
The 100k single-pass controls include the lifted operations
and backward joins in practice. The single 50k control
learns from the original forward search. At 50k deployment
it loses 0.34 points while saving 75.24% CPU and 72.89%
elapsed. At 1M its loss grows to 1.72 points, 75.60% vs
77.32%, saving 60.70% CPU and 60.87% elapsed. The primary
schedule at 1M matches the overall 77.32% but falls from
72.57% to 70.80% at 4+, saving 32.91% CPU and 25.72%
elapsed. Halving only the last pass gives 76.98%.

The result leaves a simpler explanation open. One pass
at 100k without correction saves 56.04% CPU and 58.51%
elapsed at the primary deployment cap. That method comes
within 0.34 points of the new schedule, with higher 4+.
Even a tie with substantially less learning could be
interesting. Use the cheaper controls in confirmation.

The full and shortened final-pass checkpoints reproduced
their earlier fits, paths, grades and work. Every final
training submission and deployment was independently
regraded. See `launch/{stages.py,stageplay.py,stage-practice-stg.sh}`,
`stg-train.json`, `stg{50,10,1000}-read.json` and
`audit-stg*.json` in the campaign folder.

### Before confirmation on excluded training sources

Keep the primary schedule. Compare it to the same stages
without corrections and the 50k and 100k single searches
without corrections. Those schedules all meet the registered
50k screen. Share the base and last-pass controls with the
[study of shorter final practice](traced-choosing-what-to-practise.md#before-repeating-the-full-schedule-on-excluded-groups).
Apply the same clocks, cap increments, source intervals and
timing replication rule. Report 50k first. Include the 1M
and 10k budgets to check whether the ordering changes.
No extra comparisons on tune for selection. Check if
the primary improves on simpler schedules at comparable
cost before crediting updates between passes.

## One pass and a larger deployment on excluded sources

![Deployment budgets after timing repeats, with practice included](../reports/learning-value-20261221/one-pass.png)

**The simplest competitive schedule uses one 100k search
per training request, verifies the first submission and
learns functions and prices once.** Use the lifted vocabulary
and backward joins in that search. No corrections. Training
accuracy falls from 85.48% to 69.80%. At the same deployment
cap of 50k the trained learner loses 0.97 points. But when
the full cost of its training and one deployment must fit
the original budget, it can spend 400k on each new request.
This raises solves from **75.69% to 77.30%**, a change of
+1.61 points [0.67, 2.59]. Longer programs improve from
60.96% to 64.04%, +3.09 [1.26, 4.92]. Total CPU falls
17.72%, elapsed 30.57%. The next rung, 800k, uses 9.70%
too much CPU despite having time left on the other clock.
The single-pass control with just the original forward
menu loses more accuracy at equal attempts.

The primary 2k, 48k, 50k schedule loses 1.12 points at
unchanged deployment and misses its cost-only goal. At
400k it reaches 76.67%, +0.97 [0.10, 1.86] over the full
schedule at 50k. It has no clear advantage over the single
100k pass. Spending the same practice allowance without
correction gives 76.62% at 400k.

These are the **first** times. See the [timing repeats](#repeated-timings-confirm-the-single-pass-at-50k)
for the final costs. The brief schedule at 400k,
the half-length final pass at 200k and the single forward
pass at 800k are within 3% of budget on at least one
clock. Repeat timing in rotated order as planned, charging
the full training again and deploying the original models.
Repeat near either budget crossing and the thresholds for
a cost-only claim. Use the median of complete bills on
each clock. Long and short reference runs are pending.

The first validation stopped after fitting the first fold.
Its sum differed at floating point precision from a running
addition used by the trainer. Matched the trainer's order
of addition, checked equality, reused those completed fits
and continued. The rebuilt reference weights, definitions
and vocabulary matched earlier fits in every fold. All
deployment grades replayed. Source intervals condition on
the fitted learners and do not adjust for trying several
schedules. See `launch/{stagefold.py,stages.py,train-fresh-sfv2.sh}`,
`train-fresh-sfv.log`, `sfvf*-train.json`, `sfv50-read.json`
and `audit-sfv50*.json`.

### What did a single pass learn?

The one-pass control is ahead at a smaller bill in the
first 50k comparison. [The earlier 50k study](traced-stream-learning.md#confirm-whether-learning-during-work-improves-the-next-policy)
compared practice at fixed prices with a stream of updates.
Here separate *what the learner retains* from when it
solved the problems. Also ask how much its shorter training
still buys when amortized over more work. Do this before
testing a frozen recipe on dev.

* Use only the existing 100k single-pass harvest from
  each training fold. Keep the original first-fit grades.
  Fit prices with the same objective and lifted vocabulary,
  omitting library induction. Compare to the trained
  library and the initial fixed solver. Use the existing
  held-out 50k deployment with the library as reference.
  Reinvest in price-only and fixed controls on the same
  deployment grid. Pay for training and verification
  wherever used. Also check fixed and price-only against
  the larger 400k deployment with the library. Sum folds.
  Charge the same original mining bill to both learners.
* Apply the [whole-program replay test](traced-open-search.md#the-contribution-of-executing-learned-functions)
  to the union of the full corrected teacher and single
  pass's verified training programs in each fold. An
  excluded task is outside replay only if no full
  program from either harvest solves it unmodified.
  Report single pass at 400k vs full practice at 50k,
  also with the first covering controls above.
  Keep this extra diagnostic separate from the
  solver and its bill.
* Predict the one-pass learner beats fixed after covering
  the cost of training at 400k. At 50k covering training
  matters more. Expect less than a point over the price
  learner. Require a positive lower paired 95% bound by
  source and positive 4+ movement at covered cost for
  an improvement. Compare mistakes versus misses.
* Estimate the effect of reuse on the existing schedules.
  Use the reference at 50k, then 1M and 10k, with the
  training bill paid once every 1, 2, 5, 10, 20 or
  100 deployments and the limiting case of free practice.
  Within each reference grid choose the largest alternative
  cap within both budgets. Also estimate a lottery of
  adjacent whole-deployment caps that fits in expectation
  using the same measured clocks. Compare both to the
  original reference at its stated cap. Predict less
  than half the initial improvement after ten uses of the
  learner. Keep estimates separate from measured runs.
  This assumes the same deployment distribution throughout.

## Frozen test of buying more search with a single practice pass

Registered 2026-12-26 Pacific. The training comparison
selects a single 100k first submission with joins, keeping
only verified programs, then inducing functions and fitting
prices in one step. Freeze the choice now. Finish the
timing and learning controls on training groups before
launch. This is a transfer check on the same traced dev
set used in earlier work. Leave the locked test alone.

* Primary reference is the full corrected student
  (50k, 100k, 100k practice) at 50k deployment. Charge
  all training to one deployment. Predict the new learner
  can afford at least 200k attempts and gains at least
  one point overall with a larger gain at 4+ steps.
  Compare at equal attempts too. The **primary** comparison
  is the last affordable cap on both clocks. A solve
  improvement requires a positive lower paired 95% bound
  by source and a positive change on 4+ steps. Require
  the same evidence against fixed search at its first
  covering cap to credit learning. Measure changes in
  missing and wrong submissions and check requests outside
  replay of either teacher's verified programs separately.
* Include a high-budget sensitivity check with the reference
  at 1M. Use indexed search for all arms in that comparison
  to match the [earlier 69.50% dev measurement](traced-learning-without-requests.md#holding-the-corrected-student-fixed).
  Expect less than half the advantage in points as search
  accounts for more of the bill. Treat gains here as
  exploratory. No model, cap or rule selection using
  dev grades.
* Use the same lifted vocabulary, 10% joins, delayed
  evaluation and call cache at deployment. Fixed starts
  with the original prices, without a trained library.
  At the 50k reference give the new learner caps of 50k,
  100k, 200k, 300k, 400k, 500k, 600k, 800k, 1M, then double.
  For fixed try 200k, 400k, 600k, 800k, 1M, 1.25M, 1.5M,
  2M, then double. At the 1M reference give the new learner
  1M, 1.1M, 1.25M, 1.5M, 1.75M, 2M then double. Fixed gets
  1.5M, 2M, 2.5M, 3M, 4M then double. Stop when the new
  learner covers the reference and fixed covers the chosen
  learner. If no affordable cap, compare at equal attempts
  without claiming a budget win.
* Median total CPU and median total elapsed across three
  complete timings. Sum training, fitting and deployment in
  each order before taking the median. Warm native build,
  separate fresh processes, rotated order, first weights
  deployed throughout with checks against the other fits.
  Include regular grading. Audit replays stay separate.
  Keep scripts and evidence in the same checkpoint directory,
  prefix `sdv`.

## The entire net gain is outside whole-program replay

![Whole-program replay on excluded groups](../reports/learning-value-20261221/beyond-replay.png)

**Most of the improvement comes from producing an answer
where the previous method ran out of search.** Compare the
single pass at 400k to full practice at 50k on excluded
training groups. These are the caps from the first timing
comparison above. Keep the same comparison for this
diagnostic even if timing repeats move a boundary.

* No verified program found in either training schedule
  solves 79.25% of requests unchanged. On that subset
  accuracy rises from 70.99% to 73.02%, +2.03 points
  [0.87, 3.21]. At 4+ steps the gain is 56.05% to 59.48%,
  +3.43 [1.44, 5.50]. Where replay can solve the question,
  both achieve 93.66%, a difference of 0.00 [−1.17, 1.17].
* Overall the share with no submission falls from 7.84%
  to 4.63%. The share with a wrong submission **rises**
  from 16.46% to 18.07%. The change in solves amounts to
  +1.46 points where only one method returned a program
  and +0.15 where both did. Better evidence for picking
  the right answer still matters.
* Outside replay, 42.26% of correct single-pass solutions
  call a learned function. This records use. Whether the
  functions pay for themselves needs the price-only and
  fixed comparison. This subset can include tasks closely
  related to practice. The check only excludes exact
  execution of a complete training answer.

Checked each fold's training membership, digests and
regraded submissions against the original grader. Replay
screened on the first displayed example, then tested each
survivor against the full specification, with no unknown
outcomes. It ran separately from the solvers on other CPU
cores, overlapping a later timing block. See
`launch/{archive-replay.sh,aptouch.py,fieldrates.py}`,
`audit-arc*.json` and `arc-summary.json`.

## With more search, one pass mainly saves time

At a 1M reference on excluded groups the first bills put
the corrected student at 77.93% overall and 64.61% at 4+.
A single 100k practice pass with joins reaches 77.69% and
65.03% at the same deployment limit. The overall difference
is −0.24 points [−1.02, 0.53], saving 26.93% CPU and 34.16%
elapsed. At the last affordable point of 1.5M it reaches
77.79% and 65.31%, −0.15 points overall [−0.93, 0.63].
**No solve advantage here.** No other shortened schedule
beats the full student at an affordable limit in the first
timing either.

The 1.1M and 1.25M timings reverse order for several
methods. Part of the former overlapped the replay audit
on other cores. In addition to the planned close timings,
repeat the single-pass student at the reference, the last
affordable cap and the next cap for each budget. Use
the median on both clocks, including if a different
pair brackets the median budget. Keep the first readings.
Dev remains fixed as registered. See `sfv1000-read.json`
and `audit-sfv1000*.json`.

## How long do the training savings help?

![Changing the deployment horizon and the base compute](../reports/learning-value-20261221/training-lifetime.png)

**The largest difference comes when the reference spends
most of its time training.** With 10k deployment the full
student gets 71.94%, 54.63% at 4+. The single pass with
joins gets 70.87% and 53.65% at that limit. It can afford
320k, giving 77.11% and 63.76%. That is +5.16 points
[3.95, 6.44] and +9.13 [6.68, 11.66], using 19.62% less
CPU and 33.14% less elapsed. At 640k it exceeds the CPU
budget by 4.28%. All shortened schedules gain at least
four points after spending the savings. This compares
training schedules, with no evidence here about whether
learning beats fixed search. All 10k comparisons use
excluded training groups. Independent replay agrees with
all grades.

For an estimate of repeated use, divide the measured
training clocks by the number of deployments, leaving
the workload and measured cost of serving it unchanged.
Against 10k, even with ten uses the single pass can pay
for 40k each time, a gain of 2.58 points [1.51, 3.68].
Against 50k the same projection gives −0.34 [−1.22,
0.53]. Randomizing between neighboring caps to match
both clocks in expectation gives +2.59 and −0.01.
Against 1M there was no gain to amortize.

These are first timings. Retain them for comparison to
the rotated repeats. See `sfv10-read.json`, `audit-sfv10f*.json`,
`launch/stage_reuse.py` and `sfv{10,50,1000}-reuse.json`.

## Repeated timings confirm the single pass at 50k

**The largest affordable search with one 100k practice
pass is still 400k.** At a reference deployment of 50k
on excluded sources the full learner takes 492.22 CPU s
and 96.28 elapsed s. With one practice pass and 400k
deployment the medians are 404.70 and 65.63 s. That
saves **17.78% CPU and 31.83% elapsed** while raising
75.69% to 77.30% (+1.61 points [0.67, 2.59]).
The new schedule costs less in every repetition. The
next cap of 800k exceeds CPU by 11.83%. Training alone
saves 56.19% CPU and 59.56% elapsed.

Every training search, fitted set of weights, chosen
definition and repeated deployment trajectory agreed
with the corresponding original. Used fresh runs of
the whole practice schedule, deploying the first fits
throughout. Near the cost boundaries take medians of
complete bills on each clock. The [figure above](#one-pass-and-a-larger-deployment-on-excluded-sources)
now shows the repeat-based result.

Only one affordable cap changes. The [half-length final
pass](traced-choosing-what-to-practise.md#the-timing-repeat-changes-the-affordable-cap)
drops to 100k. The reuse projection still gives +0.05
points after five deployments and −0.34 after ten for the
one-pass learner. See `launch/{stageclocks.py,stage-clocks-sfr.sh}`,
`sfr{1,2}f*-train.json`, `sfr50-{read,reuse}.json` and
`audit-sfr{1,2}50*.json`.

## Repeats at the two ends of the budget range

**One practice pass still buys +5.16 points at the 10k
reference. There is no demonstrated solve gain at 1M.**
The [figure](#how-long-do-the-training-savings-help)
now uses the repeated timings. On excluded training
groups the 320k deployment gives 77.11% vs 71.94%,
saving 18.50% CPU and 33.28% elapsed. The next cap
of 640k uses 6.49% too much CPU. Even amortized over
ten deployments the projection at 40k gives +2.58
points [1.51, 3.68]. With a hundred deployments it
falls to −1.07 points at 10k.

At 1M, keeping the same search cap saves 26.93% CPU and
34.32% elapsed at 77.69% vs 77.93%. Spending more still
buys 1.5M attempts, 77.79% overall and 65.31% at 4+,
saving 9.29% CPU and 18.22% elapsed. The interval on
the overall difference [−0.93, 0.63] includes both a
useful gain and a loss. Going to 2M exceeds CPU by
8.94%. Repeats confirm the search trajectories. All
independent replays agree. Times away from the cost
boundaries still use the first measurements, including
some nonmonotonic costs. These are grid choices under a
budget, with no claim of an optimal split.

See `sfr{10,1000}-{read,reuse}.json`,
`audit-sfr{1,2,x}{10,1000}*.json` and the same scripts
as for 50k. The [frozen dev comparison](#frozen-test-of-buying-more-search-with-a-single-practice-pass)
checks whether the savings transfer and whether the
trained system beats spending all the time on search.

## One pass teaches more than operation prices

![Cost of learning new functions](../reports/learning-value-20261221/paying-for-functions.png)

**Keep the functions.** At 400k with one 100k practice
pass, the learner beats giving price learning twice as much
search and fixed search four times as much. The price
control uses the very same verified programs. At equal
attempts the two training approaches cost nearly the same
and learning functions adds 1.75 points [0.69, 2.84].
Each control below gets the first attempt limit that covers
both total CPU and elapsed time. Rates are on excluded
training sources.

| Search | Solved | 4+ steps | Gain from functions in points [95%] | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|
| Functions and prices, 400k | 77.30% | 64.04% | — | — | — |
| Prices, 800k | 75.94% | 61.66% | +1.36 [0.30, 2.44] | 25.32% | 23.94% |
| Fixed, 1.6M | 74.82% | 59.83% | +2.48 [1.17, 3.84] | 27.35% | 12.53% |

The gain over prices exceeded the prediction. Learning
functions slightly *reduces* submissions from 95.71% to
95.37%. When both submit, the learner gets a net +1.32
points across the full workload. The wrong-answer rate
falls from 19.78% to 18.07%. Against fixed, the two
submit equally often and the net change when both submit
is +1.95 points. Of correct answers in the new search,
42.72% call at least one learned function. The comparison
also changes prices through the new encoding of solutions,
so it cannot isolate execution of the calls alone.

Outside the [combined replay set](#the-entire-net-gain-is-outside-whole-program-replay)
the learner gets 73.02% vs 71.36% fixed, +1.66 points
[0.12, 3.18]. Against prices alone at 72.03%, the interval
for +0.98 points [−0.25, 2.26] includes zero.

At 50k the same learner gets 74.72% vs 74.14% fixed at
800k, +0.58 points [−0.72, 1.90]. There is no clear
advantage over fixed here. Against prices at 50k the gain
is +1.56 points [0.55, 2.58], but both clocks differ
by only 0.18%. The repeated library timings move the
price-only control to 62.5k, giving 73.55% and a gain
from functions of +1.17 [0.14, 2.23]. The 400k cost
is the same to rounding with both sets of timings. The
800k and 1.6M controls use single timings.

All grades replayed. See `launch/{apc.py,aptouch.py,apadj.py}`,
`apc-proof.json`, `audit-apc*.json` and `apc-adj.json`.
The last sensitivity first failed on a misplaced import,
corrected before the calculation.

## Do the functions add value on dev too?

Register this additional control after the source-group
experiment, during the frozen training repeat, before
reading either new dev comparison. Keep the primary
test of shorter practice unchanged. The follow-up checks
**what** the single practice pass buys. Use its frozen
weights and its largest affordable deployment exactly as
in the [dev plan](#frozen-test-of-buying-more-search-with-a-single-practice-pass).
Compare to price learning on those very same training
solutions, without inventing functions.

* For each timing order share that order's mining bill
  with the single-pass learner. Fit on the same verified
  first submissions using the original vocabulary. As
  above, deploy only the first fit and verify agreement.
  Keep lifted operations, 10% joins, delay and call cache.
  Use the primary deployment cap, then 1.25, 1.5, 2 times
  that cap and double until both median CPU and elapsed
  cover the learner. Use the same rule at the longer
  indexed budget as a sensitivity. No dev grades for
  any decision. Charge for training, startup and grading.
* I expect at least one point from learning functions at
  the primary budget with a larger effect at 4+ steps.
  Require a positive source-paired lower 95% bound and
  a gain at 4+ against the first covering control.
  Report the equal-attempt comparison too. Measure
  changes when both submit, when only one submits and
  outside the existing replay set. Additional evidence
  prefix `sdp`. No locked test.

## Can each request supply its own test?

Registered 2026-12-26 Pacific. [One practice pass](#one-pass-teaches-more-than-operation-prices)
beats longer fixed search. It gets one external bit of
feedback on each fit. Is that bit essential? If a small
part of a request is enough to find an answer, we can
check it on the remaining examples at no labeling cost.
[Akyürek et al.](https://proceedings.mlr.press/v267/akyurek25a.html)
turn subsets of examples into new prediction problems.
Here use that split to decide whether an invented program
is worth learning across *other* requests.

* Start with only shown training data. For each mining
  request draw a random half of its examples, search on
  those, and accept the first answer for learning only
  if it passes on the rest too. Restore original order
  within each subset. Also try holding out one example
  and searching on the shortest half by input plus
  output size. Use no retries. In every case the final
  fit sees all shown pairs for feature extraction. Use
  the single 100k practice schedule and the same function
  induction and price learner as above.
* Compare with showing every example and keeping all
  submitted programs, as well as the original externally
  verified control. Check the full-show first programs
  and work against the original. Separately test each
  admitted program on real grading pairs, **after**
  fitting. Compare the quality and quantity of the
  experience. The whole split, search, visible checks,
  fitting and deployment count, including evaluation of
  deployment answers. Audit is separate. No grades from
  the independent checks or identities in the model.
* Screen on tune at 50k, with 10k as a sensitivity,
  using 10% joins, delay and the call cache. Predict
  the random half increases precision by at least two
  points over showing everything and preserves at least
  80% of the useful experience. Continue a self-test
  rule if it adds half a point over showing everything
  at 50k with better 4+ accuracy, or if both solve rates
  stay within half a point overall and total CPU and
  elapsed both fall at least 10% at 50k. Require no
  drop above one point on longer requests. Keep simple
  imitation as a candidate if it is within one point of
  the external verifier at both budgets.
* For a survivor repeat on excluded sources. Include
  the full-show and externally verified controls. Give
  cheaper controls 25%, 50%, 100% more deployment search
  then double until both budgets are covered. Require
  a positive lower source-paired 95% bound and a gain
  at 4+ for a solve advantage. For dispensing with the
  external verifier, report whether the paired interval
  excludes losses above one point. No dev or locked
  evaluation here. Evidence prefix `hold` in the same
  campaign directory.

## Reinvesting practice savings on traced dev

![What the extra search buys](../reports/learning-value-20261221/shorter-practice-dev.png)

**At the 50k reference, one pass raises solves from
65.00% to 67.50%, saving 5.40% CPU and 21.71% elapsed.**
The source-paired gain is +2.50 points [0.49, 4.66].
For 4+ steps the gain is +4.33 [1.37, 7.64]. With the
savings spent on search, the learner also beats fixed
search by +3.33 points [1.17, 5.57] overall and +3.67
[0.00, 7.64] at 4+. That comparison saves 26.91% CPU
and 14.91% elapsed. The [frozen primary comparison](#frozen-test-of-buying-more-search-with-a-single-practice-pass)
passes both tests.

| Training and deployment limit | Solved | 4+ steps | Wrong | No answer | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Corrected, 50k | 65.00% | 39.33% | 17.17% | 17.83% | 246.81 | 44.83 |
| One pass, 50k | 63.50% | 37.67% | 17.83% | 18.67% | 124.25 | 20.76 |
| One pass, 400k | **67.50%** | **43.67%** | 22.33% | 10.17% | 233.47 | 35.10 |
| Fixed, 1.25M | 64.17% | 40.00% | 24.67% | 11.17% | 319.44 | 41.25 |

**The allocation matters.** At equal deployment attempts
the single pass trails by 1.50 points [−3.34, 0.33].
It saves 49.66% CPU and 53.69% elapsed there. The
cheaper training finds answers once at 100k, keeps
verified submissions and learns both prices and
functions. The corrected learner refits between
passes and gets more feedback. The choice also changes
the operations used during training. This comparison
cannot isolate the value of feedback.

At 400k the single pass still costs less in every
timing order. At 500k it exceeds the CPU budget.
Fixed at 1M costs 248.42 CPU s but only 32.17 elapsed s,
so 1.25M is its first cap covering both clocks. Timings
include practice, model fitting, search and grading.
Use separate medians for each clock. Independent checks
confirmed every grade, model, repeated program and
deployment limit. Early in measurement a comparison
stopped because the older configuration omitted the
optional inverse model field. The current default records
it as null. Accounted for this difference and resumed
with the same completed timings.

The comparison reuses traced dev. It establishes a
gain at this total budget and one deployment. The
[longer-budget result](traced-selective-reuse.md#reinvesting-savings-on-traced-dev)
uses a different budget and enables indexed search.
The locked test remains untouched.

See `launch/{stages.py,stagedev.py,sdvreport.py,plot-shorter-practice-dev.py}`,
`sdv{0,1,2}-train.json`, `sdv50-read.json`, `sdv50k*`,
`audit-sdv50k*.json`, `dev-timings-sdv50.log` and
`dev-timings-continued-sdv50.log`. Separate checks of
whole-program replay and prices alone follow.

## What changes with a long deployment budget?

**Keep the corrected learner as the long-search reference.**
With 1M attempts and indexed search it reproduced the
earlier 69.50%, including every submitted program, grade
and attempt count. The shorter learner can afford 1.5M.
It reaches 68.67%, a change of −0.83 points [−2.61, 0.89]
with 1.56% lower CPU and 10.46% lower elapsed. This
sensitivity provides no evidence it improves on the
corrected student. It beats the first covering fixed
search by +2.67 [0.82, 4.60] overall and +3.33 [0.34, 6.67]
at 4+, saving 24.20% CPU and 20.07% elapsed.

| Training and deployment limit | Solved | 4+ steps | Wrong | No answer | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Corrected, 1M | **69.50%** | **46.33%** | 21.83% | 8.67% | 534.22 | 82.17 |
| One pass, 1M | 68.50% | 45.33% | 23.33% | 8.17% | 391.28 | 56.00 |
| One pass, 1.5M | 68.67% | 45.67% | 24.00% | 7.33% | 525.87 | 73.58 |
| Fixed, 3M | 66.00% | 42.33% | 25.67% | 8.33% | 693.79 | 92.06 |

At 1M the one-pass solution saves 26.76% CPU and 31.85%
elapsed. Its −1.00 point difference [−2.79, 0.74] leaves
meaningful risk of losing solves. Increasing the limit to
1.75M costs 596.19 CPU s and 82.68 elapsed s.

**Where the benefit stops.** Hold the one-pass model
fixed. Going from 50k to 400k produces an answer on an
additional 8.50% of requests. That includes 3.50% correct
and 5.00% wrong, as shares of all requests. Changes where
both submit add another 0.50 points. Going from 1M to
1.5M answers an additional 0.83% of requests. Every one
of those new answers is wrong. The 0.17 point gain comes
entirely from changed answers where both programs
match the shown examples. Neither increase loses a submission.
This decomposition is descriptive.

**Sensitivity to timing.** At 2.5M, the preceding fixed
limit, the score was also 66.00% and the elapsed time was
only 0.58% below that of the 1.5M single pass. The win in
solve rate is stable to this choice. The time saving is
specific to the grid. For the 50k reference, dropping
the fixed control from 1.25M to 1M gives 63.83%.
This check used the archived results after the comparisons
were fixed. The budget comparison on dev also changes
whether indexed search runs. The
[excluded-source sweep](#repeats-at-the-two-ends-of-the-budget-range)
keeps indexing off throughout.

**If mistakes carry a cost.** At the smaller total budget,
the share correct among submissions drops from 79.11%
to 75.14%. Giving no credit for abstaining, the extra
solves break even when each mistake costs 48.39% of a
correct answer's value. This is the observed solve gain
divided by the rise in wrong answers, using unrounded
rates. Against fixed search one pass both solves more and
makes fewer mistakes at either budget.

### What did the functions buy?

![Traced dev comparisons with both times charged](../reports/learning-value-20261221/practice-budget-dev.png)

**The point estimates favor learning functions. The dev
control misses the prespecified uncertainty test.**
Use the very same verified first submissions and charge
the same discovery cost. Fit just the original operations'
search prices instead of also adding learned calls.
At 400k, learning prices alone gets 66.33% and already
costs slightly more than 67.50% with functions. The
difference is +1.17 points [−0.17, 2.58]. On 4+ steps
41.33% becomes 43.67%, +2.33 [0.00, 4.89]. This agrees
in direction with the [excluded-source comparison](#one-pass-teaches-more-than-operation-prices).
Here, the interval includes no effect.

At this budget 42.72% of solves use a new call. The
controlled estimate is much smaller. Relative to prices
alone, functions solve an additional 2.00% of requests
and lose 0.83%. Of the net gain, 0.83 points come from
choosing better when both submit and 0.33 from solving
requests the other policy leaves unanswered.

At the larger budget, prices alone at 1.5M reach
68.00%. Functions add +0.67 points [−0.83, 2.24] and
cost 5.85% more CPU and 5.50% more elapsed. At 1.875M
the price control covers both clocks and reaches 68.33%.
The difference shrinks to +0.33 [−1.12, 1.81], +0.67
on 4+. A +0.50 point change where both submit is partly
offset by −0.17 points from missing an answer the
price control gets right. Outside replay the difference
is +0.23 points [−1.62, 2.07].

### Where memorization falls short

For each dev request, try every distinct verified
solution from either practice procedure until one
passes the grader. Keep the same mask across budgets.
On the **73.83%** where none work, the corrected learner
and the first covering fixed search each score 53.95%
at the primary comparison. One pass scores 57.34%, a
gain of +3.39 points [0.83, 6.09] over the corrected
learner. Learning prices alone scores 55.98%, leaving
+1.35 [−0.23, 3.07] from adding functions. At the longer
budget the corrected learner gets 59.82%, one pass
58.92% and fixed 56.43%. The shorter training schedule
helps on requests that need a different solution, but
its effect still depends on the budget. This check
allows near matches and reuse of partial programs.

The price-only comparison includes rechecking all grades,
submission identities, training inputs, timing bills
and model fits. As above, only the first model in each
arm is deployed. No decisions from these grades. No
locked test. See the same evidence directory, including
`launch/{sdp.py,sdpcheck.py,aptouch.py,sdadj.py,sdextra.py,plot-practice-budget-dev.py}`,
`sdv1000-read.json`, `sdv1000k*`, `sdp*k*`,
`audit-sdv-archive.json`, `sdv{50,1000}-proof.json`,
`sdp{50,1000}-{read,proof}.json`,
`sdv-cost-sensitivity.json`, `sdv-marginal.json`,
`dev-timings-sdv1000.log` and `dev-price-control-sdp.log`.

## A practice request can supply its own test

![Learning from checks inside the shown examples](../reports/learning-value-20261221/self-tests.png)

**Keep back one example.** Compared with learning from
every shown fit, this improves 70.79% to 73.20% on tune
at 50k, +2.41 points [0.34, 4.63]. Accuracy on 4+ steps
rises from 59.29% to 65.49%. Total CPU falls 22.13% and
elapsed falls 18.80%. On practice requests, a later
independent check finds 82.86% of admitted programs
correct, up from 79.17%. Correct solutions enter training
on 66.88% of requests versus 69.80%, or 95.81% as much
useful material. The programs themselves may differ. No external grade trains this learner.

* The predicted random half gives higher precision, 86.84%,
  but yields only 75.99% as much correct material, short of
  the 80% target. It qualifies on solving, 72.16% overall
  and 63.72% at 4+, saving 37.68% CPU and 31.33% elapsed.
  Showing the shortest half qualifies on cost, 70.45%
  and 61.95% with savings of 54.04% and 44.70%.
* External verification gives 74.57% and 66.37%. It costs
  3.37% more CPU and 5.99% less elapsed than keeping
  all fits. At 10k the scores are 69.07% with all fits,
  68.04% with a random half, 70.10% with one held out,
  69.07% with the shortest half and 71.82% with verification.
  Plain imitation misses the one-point target.
* Used seed zero, omitting one uniformly or keeping half
  rounded down. The size rule uses the combined serialized
  length of input and output. Restored order within each
  subset. These are single timings including preparing
  shown-only data, searching, checking, fitting and
  deployment. The verified teacher uses the original
  payload. Same first answers and attempt counts when
  seeing all examples. The labels analysis ran after
  fitting and deployment. See `launch/{holdtrain.py,hodeploy.py,hocheck.py,plot-self-tests.py}`,
  `holdt-{train,labels}.json`, `hold-screen.json`,
  `holdtb*`, `audit-hold*.json` and `self-test-hold.log`.

### Before repeating the internal checks

Check all three rules on the same excluded training
groups. Use the one-example omission as primary. I expect
smaller gains over all fits than on tune and the largest
cost saving from short examples. Rotate within fold, pay
for each fold's entire learner and sum each clock over
folds. Start at 50k with 10k as sensitivity. For each
rule against learning all fits and against the external
check, give the cheaper side 25%, 50%, 100% extra attempts,
then double until both clocks are covered. Include the
last affordable limit. Estimate uncertainty as above,
resampling sources. Use the [registered solve and error
margins](#can-each-request-supply-its-own-test). Once
fitted, check how much correct material passes the filter.
No dev. Prefix `hof`.

## Can internal checks teach the next batch?

Registered 2026-12-26 Pacific. The initial accuracy gain
from omitting one example failed to repeat at equal
search limits on excluded sources. A different use
is to avoid reinforcing a learner's own bad answers
*while it is still collecting experience*. With
[learning from scratch](traced-learning-without-requests.md#what-the-solver-can-learn-without-grades),
early mistakes can influence the next batch and persist
in the functions the solver invents.

* Start with equal prices. Learn the backward rules by
  running the machine on generated values. Use the
  doubling stream with a final export, ridge updates,
  growing library, the same memory limits, 50k attempts,
  10% joins, delay and call caching. Use the previous
  shown-only projections with the same partition seed.
  Keep a program if it passes on all shown examples,
  training on the full visible features. No external
  acceptance labels. Include preparation, rule discovery,
  verification, fitting and deployment with grading.
* Compare omitting one example with showing all or half.
  For each omission repeat the same procedure with the
  program accepted regardless of the internal check.
  Also use the ordinary verifier with every example
  visible and external training grades as a reference.
  Confirm full visibility without grades matches the
  original ungraded submissions and learned model. Check
  the outcome of the internal test independently.
* On tune with order zero use 50k as primary and 10k
  as a sensitivity. Predict withholding one improves
  over accepting every attempted fit on that subset
  but may lose to full visibility. Repeat all orders
  for an omission if it beats full visibility by half
  a point or stays within half a point saving 10% on
  both clocks, with at most one point lost at 4+. Also
  repeat for a gain of a point after reinvesting the
  savings. Use 25%, 50%, 100% more search then double
  to cover both clocks. Require a positive paired 95%
  lower bound by source against full visibility at
  covered cost, and a 4+ gain, before confirmation on
  excluded sources. Keep the distinction between learning
  to filter and searching on fewer examples. No dev.
  Evidence prefix `hss` in the same directory.

## Self-tests buy search at short deployment budgets

![With a 10k reference all the self-test variants can buy enough search to win, with 50k the changes are small](../reports/learning-value-20261221/self-test-cost.png)

**The gain at equal attempts did not transfer.** On
excluded training sources the primary omission loses
0.68 points [−1.33, −0.05] to accepting all shown fits
at 50k. At 4+ it loses 1.40 points. Spending the
savings buys 62.5k and brings the change to −0.10
[−0.76, 0.58]. Against external verification it buys
100k. The change is −0.24 [−1.14, 0.68], missing the
one-point margin. No self-test clears that margin
against external verification at this budget.

| Training rule | Same 10k | Same 50k | 4+ at 50k | CPU vs all at 50k | Elapsed |
|---|---:|---:|---:|---:|---:|
| Accept all shown fits | 70.48% | 73.89% | 58.01% | — | — |
| External verification | 70.87% | 74.72% | 59.83% | +17.10% | +6.48% |
| Leave one out | 69.90% | 73.21% | 56.60% | −5.98% | −1.63% |
| Search a random half | 70.29% | 73.31% | 56.46% | −20.04% | −15.27% |
| Search the shortest half | 68.10% | 71.94% | 54.92% | −33.27% | −24.50% |

**The smaller reference budget changes the decision.**
With the cost of external verification and 10k search,
omitting one example buys 40k and raises 70.87% to
72.97%, +2.09 [1.01, 3.19]. The random half buys 80k.
It reaches 73.99%, +3.12 [1.84, 4.41] and raises 4+
from 53.65% to 58.01%. It uses 15.51% less CPU and
7.74% less elapsed. Wrong answers rise from 15.64% to
18.75%. The shortest half buys 160k and reaches 73.70%.
With the cheaper all-fits control as reference the random
half buys 40k and raises 70.48% to 73.02%, +2.53
[1.43, 3.63]. At the 50k all-fits reference it buys
100k, a change of +0.39 [−0.53, 1.29].

The entries use the largest tested cap **within** both
cost limits. A more expensive rung can mislead. Against
external verification at 50k the random half at 200k
takes almost the same CPU but 4.62% more elapsed.
The first cap covering both is 400k, 31.51% more CPU
and 29.86% more elapsed. Use neither as an affordable
gain. All intervals pair by generating source and hold
timings fixed. Single timing per cell. In particular
an elapsed margin of 0.05% for the primary omission
against all fits at 10k is not robust.

### The filter works on training examples

The archived labels were checked after the grid closed.
Across complementary fits, verification precision when
omitting one ranges from 82.16% to 83.53%, compared
with 78.51% to 80.25% for accepting everything. It
keeps 95.72% to 95.88% as much correct material. So
it consistently raises precision even when it loses
downstream. Compared with the all-shown submissions,
99.76% of its accepted programs are identical and it
excludes 8.56% of answered requests. Only 39.35% of
those excluded answers were correct. For the random
half the corresponding figures are 99.04%, 31.05% and
62.46%. These filters mainly change **which** answers
are learned. Each request occurs in overlapping training
sets. The pooled rates also match the original single
harvest because no submitted program depends on earlier
training in this setup.

See `launch/{hofold.py,hodiag.py,plot-self-test-cost.py}`,
`hof*-train.json`, `hof{10,50}-read.json`, `audit-hof*.json`,
`hof-filter.json`, `hold-filter.json` and
`self-verify-folds-hof.log`.

### Before comparing breadth of evidence with depth of search

To attribute a gain to internal testing, compare two
simpler explanations.

* Perhaps there is too much search in practice. Repeat
  the full-visibility and external controls with 25k or
  50k practice attempts in place of 100k. Keep the
  lifted vocabulary and joins throughout. The [earlier
  50k pass](#one-pass-and-a-larger-deployment-on-excluded-sources)
  used neither in practice. Keep all sources, visible
  checks and fits as above, changing only practice depth.
* Perhaps *searching on fewer examples* is enough.
  Using the same one-omission and half-omission fits
  at 100k, learn even from the programs failing the
  internal check. Use all shown features as before.
  Pay for the check in both arms, so only the training
  decision differs. Test at the same deployment caps.
* Use the same excluded groups and training-inclusive
  10k and 50k references as above. Give each depth
  control 50%, 100% more search then double until it
  covers each reference on both clocks. Compare at the
  last affordable tested caps. Keep 10k as the target
  here, where omitting half helped. I predict 50k
  practice with all examples will be competitive
  and checking the half will matter at equal limits.
  Before crediting the check require a positive paired
  95% lower bound and higher 4+ for the random half
  over both ignoring its test at the same cap and
  the shorter 50k practice at the all-fits budget.
  Report the 25k control and external verifier reference
  too. No dev. Evidence prefix `hdp`.

## A check can change what the next batch learns

On order zero, dropping one example during practice
and testing it before learning qualifies for repeats.
At 50k on tune, showing everything scores 72.51%.
Omitting one scores 73.20% with the check, 71.82%
when learning even from failures. The check changes
15.81% of later practice submissions. At the last
affordable 75k, the checked learner reaches 73.54%,
+1.03 points [−0.71, +2.81] against showing everything.
At the smaller 10k reference it buys 40k and reaches
72.85% against 68.38%. Omitting half buys more search
and reaches 72.85% and 72.16% at the respective budgets.

Rebuilt all training updates using the original shown
features and each projected path. Replayed grading on
the projection separately. The all-visible learner
checks its own submissions too. In the pooled comparison
also check the price against the [loader without grading](traced-practice-horizon.md#shortening-ungraded-practice-helps-on-tune)
if it reproduces the same searches. Give each internal
test a control that trains even on failures at exactly
the same deployment cap when available. The registered
primary comparison is still with full visibility at
the 50k reference. See
`launch/{splitstream.py,hssrun.py,hssproof.py,self-test-stream-hss.sh}`,
`hss0b{10,50}-read.json`, `hss0-proof.json` and
`audit-hss*.json`. 2026-12-26 Pacific.

## How much external supervision is necessary for a short job?

Registered 2026-12-26 Pacific. The [depth controls](#before-comparing-breadth-of-evidence-with-depth-of-search)
suggest a simpler recipe. With the verified one-pass
learner at 50k as budget reference, a visible-only
learner practising at 50k could afford 200k at
deployment and reached 75.84% against 74.72%,
+1.12 points [0.10, 2.14]. It used 9.41% less CPU
but only 1.86% less elapsed time. This is a secondary
comparison on known training groups. The deployment
limit doubles across the interesting part of the
price grid. A more careful comparison could overturn
either the cost or the interpretation.

**Repeat the costs and isolate the training decision.**
Use the same excluded training sources and a fresh
fit for each learner in each repeat. Keep the lifted
vocabulary and fixed backward rules throughout,
10% joins, lazy execution and call caching. Fit 96
functions and the prices jointly on accepted first
submissions. No correction. Compare a single practice
pass at either 50k or 100k. Either accept fits to
the visible examples alone or require external
verification. Use physically projected training data
with no held-out pairs or solution for the former,
including for fitting. Charge projection, practice,
grading, fitting, deployment and grading there.
Check parity of the first program with and without
access to verification and against earlier runs.
Replicate outcomes, learned arrays and work with
independent grading.

* Use three new timing rotations. Sum costs over
  folds before taking the median. Rotate training
  and deployment order. Always measure at 50k. To
  spend savings relative to 100k verified practice
  followed by 50k deployment, try 75k, 100k, 125k,
  150k, 175k, 200k, 250k and 300k then double as
  needed. Stop each series at the first cap covering
  both full job clocks. Use clocks alone to choose
  the last affordable limit. Check affordability
  if it must hold in every timing repetition.
* The primary contrast is 50k visible practice
  against that 100k verified reference. I expect
  at least half a point gained overall and better
  4+ at the affordable cap. Require that and a
  positive paired lower 95% bound by source to
  justify a new, separately registered dev test
  of the cheaper budget. Also compare with shorter
  verified practice and longer visible practice at
  their own affordable limits. Report wrong answers.
  Attribute an advantage to dispensing with grades
  only if it also beats the 50k verified learner
  with a positive lower bound and better 4+.
  Repeats measure timing noise only. This reuses
  the same requests. No dev in this stage. Prefix
  `hrs` in the same evidence directory.

## Shorter practice beats saving examples for tests

![Most of the advantage survives ignoring the test. Halving the practice search limit buys more accuracy.](../reports/learning-value-20261221/shorter-practice.png)

**Use all visible examples and stop the teacher earlier.**
The held-back half raised the solve rate from 70.48%
to 73.02% when 100k practice followed by 10k deployment
set the budget. Keeping even the answers that failed
the check reached 72.72% with the same 40k deployment.
The test itself added 0.29 points [−0.63, 1.21].
For programs of length 4+ the change was 55.76% to
56.04%. Both arms fit the reference budget.

Keeping all examples visible and shortening practice
to 50k paid for 80k deployment. It reached **74.62%**,
1.61 points [0.59, 2.65] above testing, and 59.55% on
4+. Wrong answers fell from 18.27% to 18.17%. It used
4.82% less CPU and 3.64% less elapsed than the original
reference. Even 25k practice and 160k deployment reached
74.48% but gave 19.48% wrong. With the larger 50k
deployment reference the shorter 50k practice still
improved 73.89% to 75.01%, +1.12 [0.34, 1.92],
versus 74.28% with testing or 74.09% ignoring it.

External verification changed the available budget.
At the verified 10k reference of 70.87%, the 50k
practice variants reached 74.62% with visible
examples alone and 74.57% with verification. Both
afforded 80k. Verified practice at 25k afforded
160k and reached 74.91%. At the verified 50k reference
the 50k visible variant also beat shorter verified
practice by 1.02 points [0.10, 1.96], but the limits
jumped from 100k to 200k between these two learners.
[Repeat this last comparison](#how-much-external-supervision-is-necessary-for-a-short-job)
with finer steps before attributing the advantage
to doing without grades.

These are single timings with the previous paired
bootstrap by source, on the same training folds.
The ignore controls pay for the check and use the
tested policy's limit even if slightly dearer.
Ignoring one omission ran 0.11% over elapsed at
the smallest ungraded reference. No dev use.

See `launch/{practicedepth.py,hdpcompare.py,plot-shorter-practice.py}`,
`hdp*-train.json`, `hdp{10,50}-read.json`,
`hdp-compare.json`, `depth-and-examples-hdp.log`
and `depth-compare-hdp.log` in
`checkpoints/learning-value-20261221/`.

## Shorter practice helps with either source of feedback

![Full-job accuracy changes from halving practice with or without verification](../reports/learning-value-20261221/grades-and-depth.png)

**The earlier 200k deployment does not fit on repeat.**
With 50k practice learning every fit to the visible
examples, it costs 4.63% less CPU but 2.42% more elapsed
than the 100k verified practice / 50k deployment
reference. It overshoots elapsed in every repetition
(+4.63%, +3.17%, +1.39%). At 175k it fits every time.

| Practice | Deployment | Solves | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| 100k verified | 50k | 74.72% | 59.83% | 17.05% | — | — |
| 50k visible | 175k | 75.69% | 61.52% | 18.46% | −9.66% | −1.24% |
| 50k verified | 150k | 75.55% | 60.96% | 18.07% | −1.01% | −0.77% |
| 100k visible | 75k | 74.77% | 59.41% | 18.36% | −7.05% | −0.11% |

* The primary change is +0.97 points [0.00, 1.96].
  The lower bound is **exactly zero** before rounding.
  The longer-program change is +1.69 [−0.42, 3.70].
  Wrong answers rise by 1.41 [0.47, 2.37]. **No dev**
  for this comparison under the registered criterion.
* Halving practice gains +0.83 [0.05, 1.64] with
  verification and +0.93 [0.19, 1.68] with visible
  examples alone. At the shorter practice budget the
  advantage of learning without grades is unresolved,
  +0.15 [−0.74, 1.02]. Without buying more search
  the shorter visible learner actually trails the
  long verified reference by 0.83 points at 50k.
* Requiring both clocks to fit every repetition
  changes only the 100k visible learner, to 50k
  and 73.89%. The first cap covering both clocks
  for 50k visible practice reaches 76.18% at 250k,
  using 2.71% more CPU and 8.32% more elapsed.

Three new timing rotations, whole-job medians after
summing the same training folds. Reconstructed the
earlier models, checked first-answer parity across
feedback conditions, and verified every deployment
against independent grading. Source-paired 95%
intervals reuse the same questions across timings.
See `launch/{hrs.py,hrslib.py,hrscheck.py,plot-grades-and-depth.py}`,
`shorter-supervision-hrs.log`, `hrscheck.log`,
`hrs-verified.json` and `audit-hrs*.json` under
`checkpoints/learning-value-20261221/`.

## Cheaper practice explains most of the gain from internal tests

![Internal checks compared with two controls](../reports/learning-value-20261221/test-during-practice.png)

**No clear advantage for checking.** On tune across all
orders, keeping one example back and learning only from
programs that pass it changes 13.80% to 18.42% of later
practice submissions. Holding out half changes 28.05%
to 30.58%. The matched comparisons below show little
evidence this improves the final policy over admitting
every submitted program from the reduced examples.

| Full reference | Omit | Affordable cap | Full | Checked | 4+ full → checked | Gain over full in points [95%] | Gain over ignoring the check [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| 50k | One | 100k | 72.16% | 73.20% | 62.83% → 65.19% | +1.03 [−0.31, 2.27] | +0.23 [−1.01, 1.45] |
| 50k | Half | 200k | 72.16% | 72.62% | 62.83% → 64.01% | +0.46 [−0.91, 1.86] | +0.69 [−0.54, 2.07] |
| 10k | One | 40k | 68.38% | 71.82% | 54.28% → 61.95% | +3.44 [1.34, 5.59] | +0.46 [−0.79, 1.65] |
| 10k | Half | 160k | 68.38% | 72.39% | 54.28% → 63.42% | +4.01 [1.64, 6.51] | +0.46 [−0.71, 1.74] |

Full checks its own visible fits. Each checked learner
gets the largest tested deployment cap fitting both median
costs. Ignoring the test uses the same deployment cap as
checking. At equal 50k, full and omitting one tie at
72.16%. Omitting half gives 70.68%, and using external
grades in practice reaches 72.51%.

* The [faster ungraded reader](traced-practice-horizon.md#shortening-ungraded-practice-helps-on-tune)
  reproduces full visibility. With its 50k budget, omitting
  one now buys 62.5k for 72.62%, a gain of 0.46 points
  [−0.89, 1.69]. Omitting half stays at 72.62%. A random
  half of whole practice requests reaches 74.00%.
* At its 10k budget omitting half still helps, up to
  71.48% at 80k, +3.09 [0.84, 5.44]. A random half of
  requests reaches 73.88%, beating this by 2.41 points
  [0.70, 4.18]. The primary 50k test misses the criterion
  and the smaller budget favors an existing simpler
  method. Stop here. Keep the [excluded-source comparison](traced-practice-horizon.md#shorten-ungraded-practice-before-choosing-what-to-skip)
  as the guide to practice depth.

All training updates and visible checks replayed. Audited
the frozen answers and matched the full-visibility
trajectories across readers. Paired intervals resample
sources, retaining every order. See
`launch/{self-test-orders-hss.sh,hssrun.py,hssproof.py,hsseffect.py,plot-test-during-practice.py}`,
`hss012b{10,50}-read.json`, `hss012-proof.json`,
`hss-effect.json` and `audit-hss*.json`. 2026-12-26 Pacific.

## Before reproducing the short run from the guide

Check the verified 100k practice and 400k deployment
and the fixed 1.25M comparison from the public guide
against the archived outputs. See the
[paired reproduction plan](traced-practice-horizon.md#before-checking-the-documented-commands-on-dev).
This checks the existing measurements after integrating
the optional stream controls. No new selection.
2026-12-26 Pacific.

## Shared commands reproduce the short comparison

The verified pass reproduced **67.50%** and the covering
fixed search reproduced 64.17% on traced dev, including
every returned program and independent grade. See the
[combined check and evidence](traced-practice-horizon.md#guide-commands-reproduce-the-short-dev-results)
for the training-slice checker correction. 2026-12-26 Pacific.
