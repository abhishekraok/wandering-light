# Can the solver learn which stack fragments to try first from its own searches?

**December 20.** At 20 ms per task, learning from the solver’s own
successes on 1,412 training tasks raises traced dev coverage from
**302 to 345 of 600**. Repeats gain 45 and 43. The [final command
check](#reproducing-the-documented-budgets) gains 42, 52 and 47.
At 10k attempts it solves 359 vs 324 for a fixed-cost search using
15k attempts and more CPU and elapsed time. Training from scratch for one batch does
not win. At the original 50k cap the gain is 19, below the predicted
24. With list decomposition at 1M the solver reaches 399/600, with
an inconclusive learning effect there. The locked test set is unread.

[Matched comparisons](#matched-inference-with-the-faster-solver)
· [Larger controls](#repeating-the-10k-policy-against-larger-fixed-controls)
· [Training cost](#when-training-counts-against-the-budget)
· [Five deadlines](#what-learning-buys-at-each-deadline)
· [List solver](#list-decomposition-at-matched-deadlines-on-dev)
· [Commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).

![What the policy gains at 20 ms, by difficulty and source](../reports/traced-fragment-search-20261220/figure.png)

## Registration, 2026-12-20

**Prediction.** Learning the costs of stack words from verified training
searches will buy at least 4 percentage points on traced dev at fixed solve
compute. I expect part of the gain to survive on tasks requiring at least four
Python steps, and on tasks whose solutions were never found verbatim in
training. A gain only on repeated programs would change the conclusion to
retrieval. A gain only over a different search algorithm would establish
nothing about learning.

[Retraining the small policy](traced-search-then-train.md) helped a slow beam.
[Mining frequent words](learned-library-words.md) helped a fast one, but
rarely reached the longer tasks. Here the unit to reuse inside a search is a
stack program fragment that preserves the input stack and leaves one value
on top. Keep one cheap representative per observed stack effect. Compose
fragments using ordinary stack operations and quotations from mark-28.
Search and return stack programs throughout. The solver only sees shown
stacks. No Python expression search, translated labels, previous models,
task names, reference summaries or held-out feedback at inference.

**Learning.** Bootstrap by solving clean training tasks, keep programs passing
the stock grader on shown and hidden cases, then fit word costs from those
programs. Contrast fixed costs, a learned marginal frequency prior and a
policy conditioned on properties of the shown examples. Try another pass
over unsolved training rows if the first helps. Tune using only the 291
source-group slice defined by [tuning](../experiments/learned_words/run.py).
Mine from the other 2,053 rows of train (gzip f605bfc0). Track coverage,
wrong fits and time. Before reading dev, freeze the algorithm, parameters,
budget, training set and comparisons here. No use of the locked test split.

**Primary comparison.** Switch learning off in the same search with the
same vocabulary, legality checks, duplicate handling, stopping rule and
per-task work cap. Compare paired held-out solves with the unmodified
grader on all 600 dev rows (gzip c2ff6e0a). Report timing as well as
attempts, including startup, fitting-program selection, grading and output,
one fresh process per cell on CPUs 0–7 under 12 GiB with no swap.
Training is offline and costed separately. Repeat a same-seed tuning cell
to measure noise. Require the gain to exceed that noise, meet the 24-task
prediction and pass a two-sided paired sign test at 5%. Report both directions
and paired uncertainty. Use a larger fixed-cost control as well if needed
to cover learned inference time. Missing grades stay missing.

**Scale.** Also compare against the strongest published single beam (32%
on dev at 1M attempts) and the [local portfolio](../reports/traced-stack-dsl-review-20261213/README.md)
(59%, selected on dev, 778 s on eight CPUs). Aim to beat the latter inside
its wall budget. Those are context, not the causal estimate. If a solver
transfer check is warranted, use only the world-v3 development half. Raw
evidence goes under `checkpoints/traced-replay-20261220/` in the main checkout.

## Fixed-cost pilot on train

The first [fragment search](../experiments/traced_fragments/search.cpp) with
[fixed costs](../experiments/traced_fragments/words.py) solves 159/291 in
17.11 s at 50k word applications per task, including 39 wrong fits among
198 programs returned. The other 93 spent the budget. All 291 graded.
This is the tuning slice only (`fixed50-tune.json`, working tree at 744faad).
The next run uses the same costs to harvest the mining split. Each attempt
applies one stack word to an ordered tuple of zero, one or two fragments
across shown examples, stopping on invalid input. Copying an input is free
in the attempt count. Report cache misses (actual VM runs) separately.

The 50k fixed-cost search on the other 2,053 training tasks yields 1,193
verified programs (58.1%) in 134.43 s. 246 further shown fits failed
held-out and 614 spent the budget (`fixed50-mine.json` at 3b941b9).
Fit additive-smoothed word frequencies and a regularized log-linear correction
on summary features of the shown stacks. Compare both on tune at 50k. Also
check a 65% mixture with fixed costs and a 1.6× conditional correction.

## Word costs on the tuning slice

| Costs at 50k attempts | Solved / 291 | Gained / lost vs fixed | Shown fits | Wall seconds |
|---|---:|---:|---:|---:|
| Fixed | 159 | — | 198 | 17.11 |
| Same seed repeat | 159 | 0 / 0 | 198 | 29.32 |
| Marginal | 167 | 11 / 3 | 206 | 35.52 |
| Conditional | **189** | **35 / 5** | 225 | 29.50 |
| 65% conditional, 35% fixed | 187 | 32 / 4 | 226 | 22.70 |
| 1.6× conditional correction | 181 | 31 / 9 | 225 | 27.17 |

The repeat matches all 291 rows apart from time. Concurrent jobs varied
during the sweep, so these times cannot establish a fixed-time gain.
Conditional pricing cut attempts from 6.00M to 3.94M and VM executions
from 8.85M to 6.40M. Solves at 4–5 and 6–8 steps went from 35 and 4 to
45 and 10. The slice has one 9+ task. No missing grades. Logs at 0f9fda6:
`policy1.npz` (fit in 12.16 s), `{marginal,policy,blend,sharp}50.json`.
Fixed control and repeat are `fixed50-{tune,repeat}.json`.

**Second round.** Run the full conditional policy at 100k on mine, keep
first-pass labels and add newly verified ones, then refit and compare at
50k on tune. Expect over 100 new labels and a smaller gain, 0–6 tasks.
Keep the simpler first fit on a tie. Because all budgets exit at first fit,
a larger cap with fixed costs can be compared to a smaller one by truncating
at the earlier attempt number. Measure actual timings in separate runs.

## Second harvest and control check

At 0967bd9 the conditioned policy verifies 1,409/2,053 in 230.28 s at
100k attempts (`policy100-mine.json`), with 219 new successes and 3 lost.
The union gives 1,412 labels (`policy2.npz`, 4.16 s to fit). Its tuning
read at 50k is 190/291 in 25.24 s with 231 fits (`round2-50.json`).
Three gained and two lost, so **little evidence for another iteration**.
Use the refit for follow-ups as specified. There is no extra solve in
the long bands. The two mining passes change both policy and offline budget.

The tuning rule groups by question ID. Applying the carve's
`solution_groups` to the 1,765 source IDs giving clean training rows
yields 1,677 groups with zero crossing the mining/tuning split. For
uncertainty also swap outcomes jointly within the normalized parent IDs
in [compare.py](../experiments/traced_fragments/compare.py).

**Correction before further runs.** Review found that `dot` is directional
on unequal lengths. It runs out of elements in one order. Both arms will
try both orders. The earlier cells used the same incorrect pruning and
all reported successes still passed the independent grader.

## Follow-up registration on train only

- Test whether finishing by joining two already visited stack effects helps
  at 50k attempts. Reserve 10% for inverse lookups and verification in
  both arms. I expect at least three more solves at 4+ steps in the trained
  arm, primarily paired outputs. Drop it if the overall count falls.
- Test whether a small cost for long stack words helps within a time limit.
  Add 0.5 or 1 times the natural log of the expanded length to each
  price before rounding. A time win without a solve gain only counts as
  efficiency. Compare the 50k cells and the 250k frontier on tune.
- The first two rounds still find few long programs. Test a policy trained
  on intermediate goals drawn from the solver's own stack executions, and
  separately allow more control flow through generic quotation composition.
  Keep supervision on mine. Compare to the second-round fit at the same
  search work. Keep changes for dev only if they buy solves on tune or
  match within two tasks at a lower measured cost. Record final choice here.

The direction fix changes no solves at 50k. Fresh fixed and second-round
cells score 159 and 190 in 18.88 and 24.65 s. The log-length penalties
0.5 and 1 give 187 in 19.56 s and 184 in 18.16 s. Some time saved, fewer
solves. Keep the original pricing. Evidence `fixed50-v2.json`,
`r2-50-{v2,l05,l1}.json`, working tree at fe1494a.

## Intermediate goals and terminal joins

At d8e8fbc, replaying proper fragments of the 1,412 solutions as extra
targets gives 2,788 training goals (`hindsight.npz`, fit in 6.66 s).
It solves 191/291 in 28.54 s at 50k, +3/−2 versus 190 (`hind50.json`).
Little change. Joins do better. Reserving 5k of 50k attempts to look up
complements to known stack effects, including a VM check of the cheapest
match, scores 199, +9/−0 over the refit (5 new at 4+ steps). It returns
26 more fits, 17 of which fail held-out. With fixed costs it scores 182
(+23/−0). Learning's paired gain with joins in both arms is 25 gained and
8 lost (`join50.json` and `join-fixed50.json`, 21.95 and 18.43 s).
Keep joins for the strong comparison. A separate direct-only contrast
will distinguish gains from bringing two fragments together.

**Generic quotation experiment.** Lift scalar words under maps, filters
and conditionals. Project indices and items out of enumerated lists. Score
new words at fixed cost 13 until learned. Compare on tune under matched
search work in both arms. Harvest the remaining 641 mining tasks (only
those without an earlier verified label) at 100k with joins and these
quotations. Refit on the union, keeping the older label. Expect +5–10
tuning solves from better coverage of control flow but little incremental
gain from the refit. A failure to beat the earlier arm favors the smaller
vocabulary. All candidates expand to ordinary mark-28 before grading.

## Larger budget and richer vocabulary on tune

At 250k, the fixed direct solver scores 180/291 in 72.09 s, the learned
direct solver 195 in 101.73 s (+23/−8). Six learned searches hit the VM's
storage limit. `base250.json` and `policy250.json` record the exact source
digests (d8e8fbc and a working tree adding optional words, disabled).
Hence keeping end-to-end wall measurements matters. We will recycle
temporary stack cells once their result values have been saved and verify
the change against the earlier programs. The value table stays bounded.

At 50k with joins, adding 48 quotations to 156 words takes the second
fit from 199 to 213/291 in 23.36 s (+14/−0, 12 new at 4+ steps). The
same extended library with fixed costs scores 194/291 in 19.66 s.
Learning gives +27/−8, including a net +9 at 4–5 and +7 at 6–8.
`lift50.json` and `lift-fixed50.json` at 8ddc20b. These decisions were
made on tune, and nominal attempts do not equate time.

**Next training check.** Many first fits fail on unseen cases. Test a
discount for words whose shown fits often fail held-out. On mine, use
one count per word per distinct candidate per task, shrinking the word's
failure fraction toward the overall fraction with ten pseudo-observations.
Add the resulting excess log failure odds to the word price (multipliers
1 and 2). Prediction +2–4 tasks on tune with fewer false fits. Keep the
adjustment only with an improvement in both figures. Also check how the
final policy does on world-v3 dev without any adaptation.

## Training on the remaining tasks and using failed fits

At 8ddc20b the larger library, joins and second fit verify 147 of the 641
remaining training tasks in 182.05 s. Of 494 shown fits 347 fail unseen
cases. Refit on all 1,559 labels (`lift100-mine.json`, `policy3.npz`,
4.28 s). The refit at 50k buys no gain. 211/291 vs 213, +2/−4. Adding
excess failure log odds with weights 1 and 2 scores 210 and 207, with
53 and 54 wrong fits vs 52. Keep the **second fit**, the new words at
their fixed price and no failure penalty. The residual harvest is therefore
unnecessary to reproduce the chosen solver. Evidence at becc46c:
`round3-50.json`, `r3risk{1,2}.json`.

Recycling temporary stacks matches every output, work count and grade of
the preceding 50k fixed and trained cells. Times fall to 5.31 and 7.54 s.
On the 250k direct policy check the six VM capacity stops now spend the
budget. No program or grade changes. 14.41 s vs 101.73 s under different
loads, no remaining arena stops (`scratch-{fixed50,lift50,direct250}.json`).
Measure 100k and 250k with the chosen extensions on tune. Also check the
marginal control with the extended library.

## Stronger controls and selection registration

The conditional policy at 100k and 250k attempts scores 213 and 217 in
9.17 and 14.35 s, fixed prices 201 and 206 in 7.26 and 11.07 s.
A 250k repeat matches every non-time field including the program.
Word frequency alone scores 194 at 50k, the same count as fixed prices.
Files `{fixed,learn}{100,250}lift.json`, `learn250lift-repeat.json`,
`marginal50lift.json`. These are still tune. Alternative policies solved
14 of the 74 remaining misses in aggregate. All 14 already had a wrong
fit in the trained 250k run. Failure log odds for individual words did
not fix this.

**Learn to select among shown fits.** Run the same conditional search
with the larger vocabulary on the 2,053 mining rows. Continue up to
eight direct fits per task at 50k total attempts. Retain the usual single
join if none. Grade all these alternatives only on mine. Fit a regularized
linear score for choosing the right program from its competitors. Use
program statistics and consistency on unlabeled variations of shown
inputs if needed. Compare to always choosing the first on the same
pool. No access to other grades at inference. Predict +4 tasks on
tune, larger at high ambiguity. Keep the selector only with at least
three net tuning gains and no more than two losses at 50k. Account for
any extra time. The simpler first-fit comparison stands independently.
The search policy itself saw mining examples, so expect some selection
bias in the training candidates. No tuning groups feed the learner.

## Replication and transfer plan, before dev

Regenerate the chosen two-pass harvest with corrected dot orientation and
temporary stacks, both passes on the 156-word vocabulary without joins.
Use these fresh weights for the final solver so reproduction starts from
one revision. Compare to the old two-pass solver on tune before dev. Report
any changes. No candidate selection for this replication.

**Transfer across sources.** Separately learn from only the KodCode
portion of the first, policy-free harvest (919 verified programs in the
original run). Apply this one model on all of traced dev. Compare the
combined CodeI/O and hand-written subset against the same fixed-price
control. Do not route by family or supply family to the solver. Predict
a positive gain. This tests transfer of the fitted weights. Neither the
library nor this research program is blind to those sources.
Also compare the main two-pass policy to the same untrained algorithm on
the 258 members of world-v3 dev with no adaptation. Score that comparison
even if traced dev does not improve.

## Reranking result and clean replication

At b15eaf2, eight-fit mining gives 676 mixed tasks and 6,682 pairwise
comparisons. The ranker scores **211 vs 213** on tune, +1/−3 on the
same pool. Both spend 9.57M attempts, 10.78 and 12.37 s. Drop it.
The extra work and the 90 mining tasks with a later correct candidate
did not translate to better selection. Files `fit8-{mine,first,picked}.json`
and `rank.npz`.

At 57ba14f, the fresh two passes give the same 1,193 and 1,409 successes
in 21.53 and 32.43 s, 1,412 different tasks together. All training programs
and grades match. Some work counts and one program cost change with the
direction fix. Fits take 3.76 and 2.78 s. The refit scores **213/291** on
tune with every non-time field identical to `scratch-lift50`. Use
`clean-p2.npz` (SHA-256 d61a6c0b) and `clean-kod.npz` (919 labels,
8bf991a7) for the registered comparisons. Evidence `clean-{mine1,mine2,tune50}.json`,
`clean-p1.npz` and the respective `.time` files.

## Can the learner also guide intermediate results?

A bag of words cannot tell which of many cheap fragments to use again.
Before opening dev, try ranking the values those fragments compute on the
shown examples. From the 2,053 mining tasks, run the two-pass policy with
joins and the extended library at 50k. When a winner passes the independent
grader, compare its proper computed fragments to alternatives of the same
type near them in search order. Fit a regularized pairwise linear model on
relations between these effects and the goal. At solve time delay the next
use of unlikely effects by 0 to 12 cost units. No penalty for input copies,
literal words or final fits. Try 2× and 4× the shortfall from the median
positive score. Predict at least four extra solves on tune, mostly on long
tasks. Require at least three net solves over the conditional policy at
50k and a gain over the same policy with enough search to cover its CPU
time. Otherwise drop it. Also measure the original policies at 10k and 25k
to see how much learning substitutes for search when time is tight.

## Cheap search, partial values and a check on candidate selection

At 10k the fixed and learned solvers score 176 and 197 on tune, in 3.21
and 3.47 s. At 25k they score 189 and 205 in 4.29 and 7.79 s.
Files `{fixed,learn}{10,25}lift.json`.

At a194a54, the conditional policy with joins plus quotations solves
1,543/2,053 mining tasks at 50k. Among 1,077 tasks with computed
subfragments and comparable alternatives there are 16,924 comparisons.
Delaying unlikely intermediate results by 2× and 4× scores **212 and
205** against 213 on tune (+1/−2 and +1/−9). Drop both.
Evidence `effect-mine.json`, `effect.npz`, `effect{2,4}.json`.

**Review correction.** Multi-fit search initially treated a shown match as
terminal even while collecting further candidates. In particular an input
that matched the shown outputs could never be used again. If x ≤ y on
all shown inputs, this blocks finding min(x, y) after x. Retain one
representative of the matching column while collecting alternatives,
add a regression test and repeat the eight-fit comparison using the clean
weights. Same decision rule as above. This cannot affect single-fit
search. The review also pointed out that on inputs with no arguments
or several answers the policy could fail before search returned
unsupported. Fall back to fixed costs for those shapes in a194a54. The
traced task specification requires a single answer.

## Reranking recheck and timing calibration

At 4821e63 the corrected eight-fit miner produces 6,769 comparisons on
676 mixed tasks. The selector now gains one and loses none on tune,
214 vs 213 on 8.22M attempts. That is below the three required, at over
twice the search work of first-fit. Drop it. Evidence
`fits-recheck-{mine,first,picked}.json` and `rank-recheck.npz`.

The learned solver spends 20.99 aggregate seconds inside solve calls at
50k on the 291 tasks, similar to 21.02 for fixed costs, but elapsed time
varies across processes. For a separate strict per-task comparison, give
each solver 20 ms **and** 50k attempts, including feature extraction and
program expansion. In the earlier tune cells 153 learned successes
finished inside that time vs 119 fixed. Check the explicit wall limit
on tune twice before dev. A solver that returns too late has made no
prediction within the allowance. Still record elapsed time including
overshoot. Compilation, loading and external grading are timed for the
whole cell separately. A safety or grading timeout remains ungraded.

Also add a fresh Python replay audit. Use the 1,224 unique full programs
from both clean mining passes, including unused alternatives from the
second pass. Check whether **any** solves each evaluated task, trying
all programs when none do. This gives even a retrieval system with
perfect selection access to the correct answer. Use the result only to
stratify the already frozen paired reads. Never send it back to search.

The explicit 20 ms limit on tune at d928beb yields 115 and 115 fixed,
153 and 154 learned, with 3.77 and 3.76 vs 3.00 and 3.04 aggregate
solve-call seconds. Files `wall-{fix,fit}-{a,b}.json`.

## Frozen evaluation, 2026-12-20

No traced dev runs in this experiment before this entry. Use the clean,
second-round prices (`clean-p2.npz`) against the original fixed prices.
Both get **the same 204 words, 10% reserved for final joins, first fit,
50,000 attempts per task**. No extra delay, length adjustment, hindsight,
failure correction, ranker or family information. There is no access to
a library of full training programs at inference. Both see only the same
shown I/O and return base mark-28 tokens. Compile the engine for each cell.
Use eight CPU workers on this host, capped as registered.

1. The primary endpoint remains paired solves out of 600 on traced dev
   at 50k. Use the original +24 and two-sided p < .05 criterion. Report
   20,000 paired bootstrap resamples of normalized question IDs, keeping
   all their tasks together and weighting by task. Parent IDs merge the
   KodCode question variants. This is sensitivity to task sampling,
   separate from the timing repeats. Also report gains at 4 or more steps
   in the Python reference and on tasks no harvested program can solve.
2. Measure 50k under both policies and 100k fixed three times each,
   alternating order. Record median wall time including startup and
   grading, aggregate time inside solve calls and total user + system
   CPU seconds. Pair the first runs and check same-budget repeats agree.
   Require a gain also over a fixed control whose measured times all
   cover learned 50k. Use the first covering cap in 50k, 100k, 250k,
   500k, 1M. Treat any gain at the same attempt cap alone as a work
   comparison. Count VM executions separately.
3. At **20 ms per solve call** plus the 50k ceiling, run three separate
   pairs in alternating order. Report the range and the first pair's
   breakdown. Demand a gain in each pair, larger than the variation
   across repeats. This is a separate timing check. Never combine
   programs across runs.
4. At 50k compare marginal only (condition zero), first-round policy
   and the KodCode-only fit. Report the latter's transfer on CodeI/O and
   hand-written tasks together. Apply the primary pair to world-v3 dev
   unchanged. Also run the primary pair without joins or lifts, using
   the original 156 words. These are secondary comparisons.
5. For scale run the main pair at 10k, 250k and 1M, plus fixed prices at
   500k. Use **1M** as the prespecified high-budget point. No selection by
   observed dev scores. Report bounded VM capacity stops explicitly.
   Replay all returned programs in separate Python processes. Leave the
   locked test split and the 44 world eval tasks alone.

## Frozen dev reads, 939ee98

The first pair is **+19/600, 35 gains and 16 losses**. The exact
two-sided sign p is .011, the parent-swap p .014 and the 95% bootstrap
interval +0.8 to +5.6 points. It **misses the registered +24**. The
same 600 rows, including every program and work count, repeat three
times at 50k and in the 100k fixed control. Median elapsed time is 11.50 s
fixed, 14.71 s learned and 20.15 s at 100k fixed. Median aggregate
solve-call time is 72.45, 84.87 and 137.01 s. CPU time is 76.44, 90.54
and 138.05 s. Learning beats the first covering control by just 5
(+26/−21, p = .56). At 4+ reference steps it gains 14 and loses 10 vs
50k, gains 11 and loses 13 vs 100k.

At the separate **20 ms per task** ceiling, fixed costs score
211 / 209 / 215 and learned costs 289 / 289 / 290. The first pair
gains 79 and loses one, +13.0 points (95% interval +10.1 to +16.0).
At 4+ steps it gains 25 and loses none. Calls total 8.05 vs 6.77 s.
The entire cell, including grading more returned programs, takes 4.05 vs
4.25 s (12.13 vs 12.87 CPU seconds). No joins in any of the six cells.

At 50k, marginal frequencies solve 362, the first policy 369 and the
KodCode-only policy 371. The latter scores 234 vs 227 on the other two
sources (+16/−9, p = .23). On world-v3 dev the full policy scores
68 vs 71 (+4/−7, p = .55). Both fail one unsupported input with a
431-bit integer. Neither transfer check establishes a benefit at this cap.
Removing joins and the extra 48 quotations in both arms gives 335 vs
295 (+50/−10), 12.40 vs 12.23 s, including 76 vs 52 at 4+ steps.

| Attempts per task | Fixed / 600 | Learned / 600 | Elapsed seconds, fixed / learned |
|---|---:|---:|---:|
| 10k | 311 | 359 | 5.14 / 4.60 |
| 50k | 357 | 376 | 11.50 / 14.71 |
| 100k | 371 | — | 20.15 / — |
| 250k | 379 | 389 | 39.36 / 45.90 |
| 500k | 380 | — | 66.43 / — |
| 1M | 383 | **394** | 120.17 / 158.57 |

At 1M the 26 gains and 15 losses are inconclusive (p = .12). Both
surpass the older portfolio's 354 in 778 s, a contextual comparison
only. Even at 50k the new fixed-cost solver alone reaches 357. Crediting
the entire improvement over the earlier beam to learning would be wrong.
Evidence `dev-{fixed,learn}*.json`, `dev-clock-*.json`,
`dev-{marginal,kod,first}50.json`, `dev-direct-*.json`,
`world-{fixed,learn}50.json` with adjacent raw rows and GNU time logs.
Post-run replay and selection diagnostics follow below.

## Does learning still help when both solvers reserve time for joins?

**Follow-up after the first dev read.** The 20 ms cap can expire long
before 45k forward attempts. Neither solver used a single join in its
first two timed **tune** runs. Among the 10k tuning solves, 47 of 176
fixed and 17 of 197 learned came from joining two partial results.
This makes the short-clock control weaker than it could be. No price,
weight, feature or library changes.

Give both solvers the same fraction of remaining search time for final
joins as of work (10%). Stop forward expansion at the earlier limit.
Keep the 20 ms call budget and 50k work cap. Check timing twice on
tune, then evaluate three pairs on traced dev in alternating order
regardless of the result. Predict a smaller positive gain exceeding
the repeat variation, with at least ten more solves over fixed prices
in each pair. Compare to marginal frequencies alone and to learning
from KodCode alone. On world-v3 dev repeat the fixed vs learned pair.
Report the first pair and ranges, exactly as for the original clock.
Include all completed programs in a separate regrade. This follow-up
measures a new schedule, not an independent dataset.

The 1M learned policy took more time than 1M fixed. Add a 1.5M fixed
control to bracket it in real compute. Use 2M fixed if needed to cover
all three time measures. Do not select on solve count.

## Reusing the search policy inside inferred list computations

**Train-only follow-up.** [Direct map proposals](root-map-search.md)
rarely applied on v4. [Oracle bodies](oracle-waypoints.md) helped on
traced tasks but were given by the reference. Try inferring body examples
without a witness. Among the 78 misses on the 291 tuning tasks, 31 have
list outputs and 16 of those have no fit. Just 8 of the 31 preserve the
length of an input list across all shown examples.

On list-output problems, spend the first 50k attempts as before. On
a miss, spend up to 50k more to infer a length and solve for each item
as a function of the index and original arguments. If a target is a
subsequence, try a predicate on input elements. Call the same search and
pricing policy on the derived examples and compose the resulting
mark-28 code with captured inputs. Grade the complete program.
Compare against 100k of direct search and the original 50k results.
Give scalar tasks 100k direct attempts in both arms.

Test both fixed and learned costs on tune. My prediction is at least
three net solves above the 100k conditional solver in aggregate and at
least one at four or more reference steps. Keep only if those bars
hold and at most one original 50k list success is lost. Count all subcalls
and include composition in the timed solve. If the thresholds are met,
compare on dev with and without learned prices in the extended solver and report whether it helps beyond the original policy. No
further training or reference information.

## Generalization and the stronger deadline comparison

**The 20 ms estimates below are superseded by the [timing correction](#correction-to-the-20-ms-comparison-and-repeat-plan).**

Independent stock Python replay of the first 27 traced dev cells matches
the shown and solved flags on **11,755 returned programs** (including
repeats). Checks of 3,136 programs in the two mining runs and 334 on
world dev also match. No incomplete checks. The 1,224 different mining
programs solve 139/600 dev tasks with perfect selection. The other 461
cannot be solved by replaying any of them. At 20 ms the first pair on
those 461 is 111 → 162, +52/−1. At 50k it is 231 → 244, +27/−14
(p = .060). Across all 600, 23 of the 35 gained at 50k use a new
fragment tree even after commuting symmetric operands. Unseen syntax
is a weaker test than ruling out every complete mined program on a
particular task. Neither rules out reusing parts of programs.

**Reserving time works.** The new stopping rule switches from forward
search to joining known partial results when 90% of the search clock
or 45k forward attempts run out, whichever comes first. The outer timer
also charges features, predicted costs and program expansion. It
rejects answers returned after 20 ms. The native deadline is polled
and a worker can spend a little longer returning a miss.

| 20 ms per task with time reserved | First | Second | Third |
|---|---:|---:|---:|
| Fixed costs | 293 | 285 | 288 |
| Learned word frequencies | 292 | 294 | 294 |
| Prices learned from KodCode only | 322 | 318 | 320 |
| **Learned from both search rounds** | **331** | **327** | **331** |
| Of those, 4+ reference steps (fixed → learned) | 67 → 84 | 65 → 80 | 60 → 83 |
| No mining program solves the task (fixed → learned) | 175 → 201 | 171 → 197 | 171 → 200 |
| CodeI/O and hand-written, fixed → KodCode only | 181 → 196 | 178 → 194 | 180 → 196 |
| World-v3 dev, fixed → learned | 50 → 48 | 51 → 48 | 53 → 51 |

The follow-up passes the registered bar, including the slowest repeat.
First pair **+53/−15, +6.3 points** (95% paired interval +3.7 to +9.2,
sign p = 4.1e−6, question-level swap p = 5.0e−6). Learning increased
solves at 4+ reference steps (+24/−7, p = .0033) and outside complete
program reuse (+40/−14, p = .00054). Even the fit on 919 KodCode-only
searches helps other sources (+21/−6 of 369, p = .0059). The source
check transfers the **weights**, not the hand-built vocabulary or the
research design. It does not extend to world-v3. The subgroup tests
are descriptive and unadjusted.

First pair aggregate solve calls take 7.76 s fixed vs 6.41 s learned,
including prediction. The fixed solver needs 2.28M attempts and 3.50M
VM executions against 1.54M and 2.24M learned. Full elapsed time including
startup and grading is 4.24 vs 4.27 s, 13.57 vs 14.38 CPU seconds.
Grading 408 returned programs vs 367 costs extra. This is a gain at
fixed **per-task inference** time. The 13-point figure without a join
reserve overstates the difference against the stronger solver.

At fa51247 the timing check on tune was 153/161 vs 173/176 of 291.
The subsequent dev and world comparisons regrade 4,579 and 549 programs
without a mismatch. Raw `reserve-{fix,fit}-{a,b}.json` on tune,
`{dev,world}-reserve-*.json`, `audit-*.json` and `pair-*.json`.
The [comparison code](../experiments/traced_fragments/compare.py) uses
only recorded results. [Replay](../experiments/traced_fragments/audit.py)
has access to the answers only for the post-run diagnostic.

## Indexed list subproblems on train and evaluation plan

The [indexed solver](../experiments/traced_fragments/indexed.py) first
tries a predicate when the target is a subsequence that selects all
instances of each retained value. Otherwise it derives the length and
computes items as a function of the index and captured arguments. It
uses at most 16 examples per subproblem and verifies the composed mark-28
quotation on all shown inputs. At fa51247 this scores **216 vs 213**
at 100k on tune with the policy, +3/−0 including two gains at 4+ steps.
All three used indexed maps. With fixed prices it scores 209 vs 201,
+9/−1. Total call time falls from 37.55 to 31.51 s learned and from
37.23 to 33.33 s fixed. Files `index-{fixed,learn,base,standard}.json`.
This meets the gate, including retaining the 50k list successes.

Freeze 100k for the matched comparison with the solver above. Compare
fixed and learned and the extra effect over both respective original
100k runs. Also check the same 50/50 split of attempts for list outputs
at the already designated 1M scale, both price settings. Keep the learned
policy unchanged, no dev-based parameter changes. Predict a gain for both
policies. If the fixed-cost solver alone improves, credit decomposition
and say so. Regrade all returned programs.

## Learning from disagreements between searches

The extra fixed control at 1.5M spends 190.17 s elapsed, 1,507.76 s
in solve calls and 1,459.50 s CPU. It solves 385 vs 394 for 1M learned
(+24/−15, p = .20). All 534 programs regrade. Evidence
`dev-fixed1500.json`, `audit-1500.json` and `pair-time-high.json`.

**A different choice problem on train.** Earlier we ranked successive
programs from one chart. With 100k indexed search on tune there are
81 tasks where the fixed and learned first fits differ. Of these, 13
have only the fixed answer right and 16 only the learned one. The
other side adds one further solve where learned search ran out of
work. A perfect chooser could reach 230 vs 216. This is an upper bound,
never a solver result.

Run the fixed and conditional searches at half the attempts each. Prefer
the only candidate on a single hit. Learn to select between two different
shown fits from their outcomes on mine only. Generate training proposals
out of fold. Group the 2,053 mining tasks by normalized question ID
into four folds and use prices fitted to the other folds' first-pass
successes. Use the original clean two-pass policy for tune and dev.
Neither proposal can use a grade to decide whether to try the other.

Test a regularized linear preference from program and search statistics
and one adding agreement with basic output properties under unlabeled
input perturbations. Try these two variants on tune only at 200k total
attempts (100k each, indexed). Compare to always choosing the conditional
answer when both fit and to single-policy indexed 200k. Predict a small
gain. Require at least three net solves over both controls, one net gain
at 4+ reference steps, and a gain over a single search at equal or
higher solve-call time. Prefer the simple model if it passes within one
solve of the other. Test on dev only if the rule passes. Check the
winner's inference time including both candidate searches, selection
and any probe work.

## Indexed results and training-only selector readout

All 2,607 returned programs in the five new dev cells at 7dccd7e agree
with independent replay (`audit-index.json`). Indexing and filter
inference help both policies. Every extra solve at 1M lies outside
the reach of all 1,224 complete training programs, including four
of the five learned gains on tasks with four or more reference steps.

| Dev search | Fixed → learned / 600 | Gained / lost | 4+ steps / 300 | Wall s | CPU s | Solve-call s |
|---|---:|---:|---:|---:|---:|---:|
| Direct, 100k | 371 → 384 | | 110 → 114 | 20.15 → 21.33 | 139 → 151 | 139 → 146 |
| Indexed, 100k | 382 → 391 | 28 / 19 | 117 → 119 | 17.85 → 21.10 | 126 → 141 | 120 → 134 |
| Direct, 1M | 383 → 394 | | 119 → 121 | 120.17 → 158.57 | 924 → 1,196 | 950 → 1,232 |
| Indexed, 1M | 392 → **399** | 22 / 15 | 125 → 125 | 115.79 → 138.35 | 892 → 1,050 | 915 → 1,079 |

Indexing changes 100k fixed by +14/−3 and learned by +8/−1.
At 1M the effects are +9/−0 and +5/−0. With indexing the learning
effects are inconclusive at both budgets (paired p = .24 and .32).
At 1M the learned search attempts fewer words (145M vs 177M) and runs
the VM fewer times (252M vs 325M) but takes longer. It fits 544 shown
tasks, of which 145 fail grading. Only 56 have no fit. Evidence
`dev-learn100.json`, `dev-idx-{fixed,learn}{100,1M}.json`,
`pair-idx*.json`. A separate audit finds zero overlap between each of
mine, tune and dev in source IDs, normalized question IDs, carve groups
or identical sets of shown examples (`launch/overlap.py`, `overlap.json`).

**Selectors at f5d25cc.** Training produced 110 pairs with exactly
one candidate right. The two linear preferences each score 221/291
on tune, +10/−6 vs 200k single and +9/−5 vs always preferring
conditional search. Their 74 long solves tie the latter and trail
the former's 75. Summed calls take 64.84 s plus 0.007 s for the
simple features or 1.05 s with probes. Single-policy 400k gets 219
in 97.31 s. Neither passes the longer-task requirement. No dev runs.
See `launch/{folds,selection}.py`, `oof-*.json`, `choices.{json,npz}`,
`index-{learn200,fixed200,learn400}.json`.

**Covering indexed inference time.** Check the two indexed learned
cells against the same fixed-cost method at 150k and 1.5M attempts
respectively. Expect these controls to cost more in elapsed, aggregate
call and CPU seconds, and any remaining differences to be inconclusive.
Do not tune the policy or the list budget on these reads.

## Correction to the 20 ms comparison and repeat plan

**Larger indexed controls at 3d1528b.** The 150k fixed control gets
387 in 23.80 s (174.88 s CPU, 170.66 s in solve calls) vs 391 at
100k learned, +25/−21. The 1.5M fixed control gets 393 in 182.37 s
(1,391.89 CPU, 1,444.14 in calls) vs 399 at 1M learned, +21/−15.
Both cover all three time measures. Neither difference establishes
a learning benefit at high budgets. All 1,054 programs regrade.
See `dev-idx-fixed{150,1500}.json`, `audit-idxcover.json` and
`pair-idxcover*.json`.

**Superseded timing.** Review found that I rounded the native deadline
down to milliseconds while keeping the forward cutoff in microseconds.
For example, 19.95 ms and 19.35 ms both round to 19 ms, leaving
about 1.05 and 1.59 ms for joins. Both policies had to return within
20 ms throughout, but the time splits were unequal. Retire the
38–43 headline and the original clock comparison pending fresh runs.
Use nanoseconds for both cutoffs on the same clock after subtracting
input encoding. Keep the outer deadline, which includes inference,
encoding, native search, expansion and return. Also log solver CPU
time and clear the grading cache after grading so no subsequent indexed
solve is charged for clearing it.

Repeat the same two timing comparisons with the frozen model, explicit
work cap, source checks, three paired trials, decision rule and separate
regrade. Use the first pair for the breakdown. Check reserved time twice
on tune first. I still predict at least 10 extra tasks in each reserved
pair. No selection between the two schedules. The reservation in **both**
controls remains the stronger comparison.

The registered 10k point (311 vs 359) used more aggregate solve time and
CPU under learning. Repeat both 10k policies with CPU accounting and
add fixed controls at 15k and 20k. Compare to the first fixed control
that covers learned 10k in elapsed time, CPU, summed solve time and
summed solve CPU, increasing to 30k and 50k if necessary. Predict
at least 20 extra solves over the first covering control.

## Corrected time comparison at b6b97b4

**Learning buys 35, 37 and 40 solves at 20 ms per task.** Keeping
the same clock split for both policies reduces the advantage compared
with the old estimate. The 50k work ceiling, 204 words, fitted weights,
task splits and first-fit rule are unchanged. The two checks on tune
score 166 → 176 and 162 → 182. On dev the first pair gives 48 gains
and 13 losses, **+5.83 percentage points** (95% interval +3.29 to
+8.52 resampling whole questions, paired sign p = 7.7e−6, parent
swap p = 9.3e−6).

| With 10% of remaining search time and work reserved for joins | First | Second | Third |
|---|---:|---:|---:|
| Fixed / 600 | 296 | 290 | 293 |
| Learned frequencies alone | 299 | 297 | 297 |
| Policy trained on KodCode only | 326 | 326 | 324 |
| **Two-pass policy** | **331** | **327** | **333** |
| 4+ reference steps / 300, fixed → learned | 68 → 83 | 65 → 79 | 65 → 82 |
| No full mining program solves the task / 461 | 179 → 201 | 174 → 197 | 177 → 202 |
| CodeI/O and handwritten / 369, fixed → KodCode only | 185 → 198 | 184 → 199 | 183 → 196 |
| World-v3 dev / 258 | 52 → 50 | 50 → 50 | 53 → 49 |

This is evidence for generalization across tasks and sources within
traced. On the 461 tasks, 35 gains and 13 losses in the first pair
give +4.77 points (+1.93 to +7.80). Across sources the first gain
is 13 (+24/−11, p = .041). These subgroup intervals and p-values
are descriptive, without a correction for multiple comparisons.
The external world-v3 check gives no evidence for a gain.

All answers returned within 20 ms. A miss could finish late, up to
22.24 ms in the six main cells. The first pair spent 7.66 vs 6.32 s
in solve calls, 7.35 vs 6.07 s of solver CPU. Median full elapsed time
over three trials is 4.05 vs 2.98 s, median full CPU 13.21 vs 14.33 s.
These include compilation and grading, which has more returned programs
under learning. In the first pair 79 fixed and 41 learned solves came
from a join. Without a time reserve, none used joins in the first pair
and solves were 216 → 292, 219 → 291 and 218 → 295. Use the **smaller**
gain with time reserved as the comparison.

**Computing the same answers without a clock.** At 10k attempts the
two policies reproduce the earlier counts. The first fixed-cost cell
covering all four time measures is **15k**. Learning at 10k beats it
by **35** (+46/−11, interval +3.40 to +8.41 points, p = 3.3e−6),
including +17 on long tasks and +25 beyond full-program replay. Even
doubling the control budget leaves a gap of 29 (+43/−14).

| Costs and attempt cap | Solved / 600 | Elapsed s | CPU s | In solve calls, wall / CPU s |
|---|---:|---:|---:|---:|
| Fixed 10k | 311 | 5.06 | 21.05 | 14.88 / 14.19 |
| **Learned 10k** | **359** | 4.57 | 26.91 | 19.01 / 18.21 |
| Fixed 15k | 324 | 6.06 | 28.57 | 21.93 / 20.99 |
| Fixed 20k | 330 | 7.03 | 35.85 | 29.06 / 27.87 |

Independent regrading agrees on all 8,120 traced and 575 world returns.
See `ns-tune-*.json`, `dev-{ns,nsplain,cpu}-*.json`, `world-nsworld-*.json`,
`pair-{ns,cpu}*.json`, `audit-ns-{dev,world}.json`, `launch/figure-ns.py`
and adjacent time files. All dev reads here reuse the same 600 tasks.

## Checking list composition after review

A quotation should not index an argument its body never reads. For
example, doubling each index may happen to have an unrelated list
of the right length in all shown examples. Fetching its items can
fail when that list is shorter. Preserve the stack positions of
unused aligned arguments with a literal. Check every shown output
before reserving half the attempts for lists. Neither change touches
the direct solver or its learned policy. The code also benefits from
the grading-cache isolation above.

Rerun the indexed 100k tune pair, both dev pairs and the two covering
controls. Report any changed grades or programs and prefer the corrected
measurements. Predict no regression, with differences confined to list
tasks. Keep the 50/50 work division. No new dev choices.

## Can the policy also learn how much each word costs to run?

**Train-only experiment.** The short-time policy tries fewer words,
yet at 10k attempts still needs more CPU than the same-cap control.
Long expanded words were a poor proxy for work. A short filter can
execute its predicate many times. Learn the work penalty from the
solver's actual attempts, including failures. Instrument the bounded
VM on the same 2,053 mining tasks with the full policy, lifts and
joins at 10k attempts, counting fuel used on cache misses. Factor out
the roughly fixed cost of each attempted word with an allowance of
16 VM steps. Add either one or two times
`log(1 + fuel / (16 * attempts))` to each price before rounding.
Keep the original likelihood model and no change to the attempt cap.

Test both on tune against the unchanged model, three 20 ms pairs
with time reserved, plus the deterministic 10k and 50k points.
Predict faster search and at least five more solves in the median
20 ms comparison. Require at least five net in that median, gains
in every repeat, a median gain at 4+ steps and at most two lost in
aggregate at either work cap. Favor the smaller adjustment within
two timed solves. Drop without dev if neither passes. If it passes,
test the adjustment with the conditional policy and on its own vs
both original policies, under a fresh registered comparison. Keep
the VM used for inference identical.

## Can wrong fits improve the search policy itself?

**Separate training-only check.** The earlier failure penalty was
one scalar per word regardless of the goal. The selectors ran only
after a search and could not recover candidates that never made the
chart. Try using the same competing programs to *update the log-linear
policy* before search. The output is the existing matrix and prior,
so inference and the search algorithm stay identical.

Collect pairs in which two programs fit the same shown examples but
only one passes grading on mine, using `fits-recheck-mine`, the fixed
and out-of-fold indexed runs, and the two clean passes. Use only the
156 words with learned costs. Require a priced word on each side.
Fit a linear correction to log probabilities on the same 199 features
and a bias. Prefer the passing program's mean word score to its rival's
with a logistic loss, one unit of total weight per task. Normalize by
program length so the preference cannot be won by uniformly depressing
or lifting logits. Add the fitted correction to the clean policy.
Compare L2 penalties of 16 and 64 on tune, first at 10k and 50k, no
indexing, unchanged lifts and joins. Keep the work penalty experiment
separate.

Predict +4 on tune at 10k. Require at least four net solves over the
clean policy at one of the two attempt caps, at least one net at 4+
steps at that cap and no overall regression at the other. Prefer the
larger penalty if within one solve summed over both caps. Require a
gain also over a policy with a higher aggregate solve CPU and elapsed
time, using 1.5× then 2× the attempt cap if needed. Otherwise stop on
tune. A positive result needs a fresh registration before dev.

## Do pairs of operations transfer as reusable words?

The word policy treats a program as a bag of operations. Among the
1,412 verified mining programs, 1,081 contain adjacent parent and
child operations that can be compiled as a one- or two-argument word.
Test learning the common pairs. For each child position, count the
number of different tasks showing that pair in a verified tree.
Take pairs supported by at least four tasks and with positive log
association, dropping exact duplicate bodies. Expand them to mark-28.
The parent of a new word can itself be used on any computed arguments.
No whole program or I/O lookup.

Compare the policy to the same policy plus these words priced at the
sum of their constituents minus one or two times
`log(tasks * pair_support / (parent_support * child_support))`,
rounded with floor three. Use 10k and 50k on tune. Predict more long
solves. Require at least four net, two on 4+ steps, at one cap and
at most two net lost at the other. Prefer the lower multiplier within
one summed solve. Check any winner with further original-policy work
covering solver CPU and elapsed time at the winning cap. No dev check
without the gate and a separate registration. This check uses only
the original clean policy.

## Results of the list checks and the three training pilots

At 70d5b51 and its documentation-only successors 3e83242 and deb127a,
the indexed changes preserve every grade and work count on both
splits. Three fixed and two learned quotations change on tune. On
dev one fixed quotation changes at each of 100k, 1M and 1.5M.
All learned programs match. Replaying all 3,154 returns gives no
disagreements. See `iv-{fixed,learn}.json`, `dev-iv-*.json`,
`audit-iv.json` and `pair-iv*.json`.

| Indexed on dev | Solved / 600 | Elapsed s | CPU s | In solve calls, wall / CPU s |
|---|---:|---:|---:|---:|
| Fixed 100k | 382 | 17.28 | 123.08 | 117.85 / 113.13 |
| Learned 100k | 391 | 19.21 | 136.90 | 130.82 / 125.68 |
| Fixed 150k | 387 | 25.43 | 173.60 | 170.12 / 163.29 |
| Fixed 1M | 392 | 115.23 | 887.77 | 911.62 / 875.71 |
| Learned 1M | **399** | 138.09 | 1,048.87 | 1,078.01 / 1,035.35 |
| Fixed 1.5M | 393 | 180.15 | 1,374.09 | 1,418.02 / 1,361.94 |

**Keep the original conditional policy.** No further dev runs for
any of the three pilots at 5d0daa4. All numbers below are tune.

| Update to the learned prices | At 10k / 291 | At 50k / 291 |
|---|---:|---:|
| None | 197 | 213 |
| Execution penalty ×1, ×2 | 192, 192 | 202, 202 |
| Conditional preferences, penalty 16, 64 | 190, 196 | 203, 210 |
| Reusable pairs, association ×1, ×2 | 198, 198 | 213, 211 |

- The profiling pass measured 4.51M word trials and 1.45B fuel on
  10.00M VM runs in 7.00 s. At 20 ms the unadjusted policy solves
  181/183/182. The penalties give 181/180/181 and 185/180/184.
  The stronger penalty doubles median work from 0.61M to 1.22M
  attempts but reduces median long solves from 52 to 49. It is
  cheaper and solves fewer long tasks. Evidence `launch/fuel.{py,sh}`, `fuel-*.json`.
- 632 mining tasks supply 5,418 preference pairs. The summed training
  loss improves from 435 to 272 or 349, without generalization.
  Evidence `launch/prefer.{py,sh}`, `pref*.npz` and `pref*.json`.
- The two-word pass finds 93 reusable entries. One extra solve at
  10k falls below the gate. See `launch/adjacent.{py,sh}`,
  `adjacent.json` and `adjacent{1,2}-*.json`.

## How does the gain depend on the time available?

**Frozen deadline curve.** Users can set a time limit more easily
than they can price an attempt. Measure fixed and learned on the
original 204-word search, first fit, 10% reserved for joins in both
work and actual time, without list decomposition. Keep a common
1M attempt ceiling for the entire curve. Test 5, 20, 100, 500 and
1,500 ms per task. Use the same clean weights throughout. Alternate
order within three paired repeats per point, report every point and
regrade all returns. Report first pairs for paired uncertainty and
all repeats for variation. The 20 ms point here has a higher work
ceiling than the earlier 50k comparison. Expect a consistent gain
at 20 ms and 100 ms, less than ten solves in the median at 1,500 ms
and possible losses to feature overhead at 5 ms. This measures a
frozen solver. Do not choose settings from the curve.

## Can the search make more varied training goals from its solutions?

The earlier hindsight trial reused intermediate results on their
original inputs. Try two ways of generating **new** I/O goals using
only the original two passes and the mining split. Keep at most
one of each per verified solution. Start with seed zero.

- Apply a verified solution to the shown stacks of a different mining
  question with the same argument types. Retain the task's word counts.
- Follow a verified solution by a different mining question's verified
  unary program of the right input type. Count the inner words once per
  use of the outer program's argument, as in a tree. Execute the
  combined program to get labels. Require that the composition changes
  the shown answer.

Try up to eight compatible questions per task. Keep well-formed,
varying outputs bounded for replay. Generated labels mean that the
program executes on these examples, with no claim about the original
problem on counterfactual inputs. Fit the original log-linear policy
on real labels plus each source alone or both, scaling the L2 weight
proportionally to the number of supervised word occurrences.

Predict that compositions help longer tasks at small budgets. On tune
at 10k and 50k require at least four extra solves at one cap, two of
them net at 4+ reference steps, and no regression at the other cap.
Prefer a single augmentation if within one solve summed across the
caps. Require the gain also to beat an original-policy control covering
call time and solver CPU (1.5× and then 2× attempts if needed).
Stop on tune unless these criteria pass. No new inference features.

## Five matched deadlines and the cost of returning the answer

These timings precede compact tables. The original plot is saved as
`deadlines.png` in the run directory. See the [current curve](#what-learning-buys-at-each-deadline).

The learned search gains **55 or 56 at 5 ms**, 35–41 at 20 ms, 15–19
at 100 ms, 10–12 at 500 ms and 4–6 at 1.5 s. Each row uses the same
frozen search and the same one-million-attempt ceiling. Wall and CPU
sum over solve calls, including failures and model inference. The
intervals in the figure are for sampling source questions in the first
pair. They exclude zero at the three shorter deadlines before adjusting
for multiple comparisons. The other two are inconclusive.

| Deadline | First, fixed → learned / 600 | Second | Third | First at 4+ steps / 300 | First beyond full replay / 461 |
|---|---:|---:|---:|---:|---:|
| 5 ms | 212 → 267 | 212 → 268 | 208 → 263 | 37 → 47 | 113 → 148 |
| 20 ms | 288 → 329 | 292 → 327 | 290 → 327 | 64 → 79 | 173 → 198 |
| 100 ms | 334 → 353 | 336 → 351 | 335 → 352 | 87 → 92 | 210 → 221 |
| 500 ms | 356 → 366 | 354 → 366 | 355 → 367 | 95 → 100 | 226 → 234 |
| 1,500 ms | 369 → 375 | 369 → 375 | 371 → 375 | 107 → 108 | 238 → 242 |

| First pair | Wall s | CPU s | Million word executions | Late joins |
|---|---:|---:|---:|---:|
| 5 ms | 2.41 → 2.19 | 2.24 → 2.08 | 1.14 → 0.65 | 40 → 36 |
| 20 ms | 7.69 → 6.33 | 7.26 → 6.03 | 3.66 → 2.25 | 10 → 10 |
| 100 ms | 30.07 → 24.51 | 28.84 → 23.48 | 13.29 → 8.17 | 13 → 6 |
| 500 ms | 123.16 → 101.76 | 118.18 → 97.70 | 44.98 → 27.03 | 45 → 36 |
| 1,500 ms | 314.04 → 271.66 | 301.61 → 260.53 | 97.97 → 63.85 | 32 → 50 |

The independent grader agreed on all 12,364 programs across 30 cells
at 3572ceb and its documentation-only successor 4841fb5. Evidence
`dev-bound*.json`, `pair-bound*.json`, `audit-bound*.json` and
`launch/deadlines.py`. Each deadline changes the point at which the
solver switches to joins, so these are fresh calls. They are not a
single anytime trajectory. Late joins fitted the shown examples in
the native solver and missed the Python return deadline. None were
graded or credited.

**New training examples at 4841fb5.** Applying programs to new inputs
adds 1,387 goals. Composing them gives 1,400. New inputs alone give
202/291 on tune at 10k vs 197, but only one more long solve and 212
at 50k vs 213. Composition scores 194/208 at 10k/50k and combining
the sources scores 198/209. No variant passes. Evidence
`launch/augment.{py,sh}`, `augment.rows.jsonl`, `augment-*.npz`
and `aug-*.json`. Keep the original training recipe.

**Next check on train only.** Profile time spent releasing the native
search state as part of the call at 20 ms, 1.5 s and without a deadline
at 50k. Check whether any late returns occur on tune as well. If
releasing search state costs at least 5% of aggregate search time at
either of the larger budgets, try contiguous storage for per-call
tables. Keep identical algorithms, caps and charges for both policies.
Require every non-time field to match at 10k and 50k on tune, and
at least 10% less summed CPU at 50k or at least three more 1.5 s
solves on tune before adoption. Check memory use and retain full
cleanup inside the deadline. Register the comparison before any
updated dev runs.

## Compact search tables on tune

At 9bbb5db releasing native state takes 7.31% fixed and 9.01%
learned of solve-call time at 1.5 s. Of the late answers, the median
time just to release the state is 123 ms and 164 ms respectively.
At 50k the fractions are 4.30% and 5.54%. Replace per-node hash
allocations with [contiguous tables](../experiments/traced_fragments/table.hpp)
for the per-call chart, VM values and cached transitions. Collision
resolution compares the entire column. Keep the original beam's maps,
the per-operation semantics and all costs unchanged.

The prototype at 9bbb5db reproduces **every program and work count**
under both policies at 10k and 50k on tune. At 50k the fixed solver
takes 15.94 instead of 21.33 CPU seconds in calls. The learned
solver takes 14.56 instead of 21.16. At 1.5 s late joins fall from
7 and 10 to zero in both arms. Teardown is now 0.42% and 0.49%.
Peak process RSS from GNU time, which includes compilation, is
219,244 vs 231,552 KiB for the learned 1.5 s run. The 12 GiB group
limit holds. All allocations are still released on the clock.

| Tune, one pair each | Before / 291 | After / 291 |
|---|---:|---:|
| 20 ms, fixed → learned | 162 → 180 | 168 → 186 |
| 1.5 s, fixed → learned | 206 → 212 | 213 → 217 |

This passes the CPU and solve gates. Adopt for both policies.
Files `launch/cleanup{,-fast}.py`, `cleanup-*.json` and `flat-*.json`.
The development comparison needs to be repeated with faster storage.
Measure the new code on training data first, including a clean
reproduction of mining and both fits. Predict identical graded
programs, work and fitted numeric arrays. Report discrepancies.

## Replication and evaluation with compact tables

The two mining searches at d795f6d produce identical programs, grades
and work counts to the clean passes. The policy arrays for both fits
and the KodCode-only model match byte for byte. Independent grading
agrees on all 3,136 returns. Mining takes 16.47 and 22.64 seconds.
The two fits take 3.64 and 3.87, bringing the **offline total to
46.62 s elapsed, 278.77 s CPU**. Rebuilding from scratch therefore
costs less than the original 60.50 s. Files `fast-mine{1,2}.json`,
`fast-{p1,p2,kod}.npz` and `audit-fast-train.json`.

**Repeat the comparisons on the shipping code.** Freeze d795f6d, the
existing clean weights, search settings, comparisons and splits. Both
sides use the compact tables. Run the three reserved 20 ms pairs at
a 50k ceiling including the marginal, cross-source and world checks.
Repeat the five-deadline curve with the 1M ceiling, the deterministic
10k, 50k and 100k pairs with 15k and 20k fixed controls, and the
indexed 100k and 1M pairs plus their 1.5× controls. If a control falls
short of covering the measured time, move up the same ladder of fixed
work, based only on timings. Check all ordered program and work records
against the earlier untimed cells and independently regrade every
returned program. No selection across repeats. Keep earlier results
as evidence for the corresponding revision only.

Predict unchanged solves at fixed work and fewer late answers at
fixed time. I still expect a consistent gain from learning at 5 and
20 ms and an inconclusive one at 1.5 s. The storage change itself
is an engineering improvement common to both sides.

## Can the list solver also improve coverage at equal wall time?

The list fallback has so far had only a work cap. To compare it at
fixed solve time, keep the 50/50 split on tasks with list answers,
in both remaining time and attempts. Give the filter or length
subproblem its current share of the remaining work and time. Give
unused time to the remaining subproblem. Use the same per-call deadline
including pricing, input encoding, assembling the final quotation,
replaying all shown examples and returning. Timeouts of the separate
safety guard remain ungraded. Keep the direct search for all other
tasks.

Compare the direct and indexed modes at 1,500 ms and 100 ms, with
1M maximum attempts and 10% reserved for joins. Run three paired
comparisons at each on tune. Require a median gain of at least two
solves at 1,500 ms with learned costs, at least one net at 4+ steps
there and no regression in the median at 100 ms. Compare both price
settings. Predict a small gain for the longer deadline. Do not use
the locked test split. Freeze a dev comparison only on passing.

## Matched inference with the faster solver

**At 20 ms on traced dev, 302 → 345 of 600.** The first pair gains
53 tasks and loses 10 (+7.17 percentage points, 95% interval +4.60
to +9.90 resampling whole questions, paired sign p = 3.4e−8 and
parent-swap p = 5.9e−8). The next pairs gain 45 and 43 net. All use
the same 204 words, first fit, 50k attempt ceiling, 10% reserved for
joins in both time and work, and the same native engine at 4cf091d.
Only the estimated cost of each word varies. The answer must return
within 20 ms, including model inference.

| 20 ms comparison | First | Second | Third |
|---|---:|---:|---:|
| Fixed → two-pass / 600 | 302 → 345 | 300 → 345 | 301 → 344 |
| 4+ reference steps / 300 | 71 → 90 | 70 → 91 | 69 → 89 |
| No complete training program can solve it / 461 | 185 → 214 | 184 → 214 | 185 → 213 |
| Fixed → word frequencies alone / 600 | 302 → 305 | 300 → 304 | 301 → 302 |
| CodeI/O and handwritten, fixed → KodCode-only policy / 369 | 190 → 211 | 190 → 211 | 190 → 209 |
| World-v3 dev, fixed → two-pass / 258 | 50 → 53 | 54 → 52 | 54 → 52 |

The first gain on the 461 tasks is +39/−10 (+6.29 points, interval
+3.38 to +9.46). For the policy trained on 919 KodCode solutions, the
first gain on other sources is +26/−5 (+5.69 points, +2.82 to +8.99).
These are two forms of generalization within the traced distribution.
The second test checks the learned weights. The vocabulary and research
design have seen these sources. There is no consistent benefit on
world-v3 dev. The most difficult reference band is weakly represented
on tune. All subgroup intervals are descriptive.

The first pair spends 7.28 vs 5.93 s inside solve calls (6.95 vs
5.66 s of solver CPU), with 4.09M vs 2.60M VM word executions.
The entire cells, including compilation, startup and grading, take
4.07 vs 4.17 s (13.18 vs 13.96 CPU). There were more programs to
grade, 431 instead of 383. Policy training is a separate 46.62 s.
For new tasks the policy needs a single small matrix product and
no program bank or training examples.

**Independent of the clock.** Every non-time field matches the earlier
eight direct work cells, including program, termination and VM counts.
15k fixed still covers 10k learned on all four measures. Even at 20k
fixed the learned solver gets 29 more at 10k. At the original 50k
endpoint the net 19 still misses the prediction of 24, and beats the
100k control by just five.

| Direct search | Solved / 600 | Wall s | CPU s | Calls wall / CPU s | Million VM executions |
|---|---:|---:|---:|---:|---:|
| Fixed 10k | 311 | 4.76 | 18.77 | 12.32 / 11.78 | 7.17 |
| **Learned 10k** | **359** | 5.40 | 23.50 | 15.24 / 14.58 | 6.22 |
| Fixed 15k | 324 | 5.53 | 24.71 | 17.93 / 17.15 | 10.11 |
| Fixed 20k | 330 | 6.28 | 29.98 | 23.21 / 22.13 | 12.54 |
| Fixed 50k | 357 | 8.31 | 55.43 | 48.95 / 46.97 | 26.91 |
| Learned 50k | 376 | 10.38 | 61.04 | 53.07 / 50.91 | 21.59 |
| Fixed 100k | 371 | 13.31 | 93.55 | 88.05 / 84.49 | 46.93 |
| Learned 100k | 384 | 15.57 | 99.64 | 92.80 / 89.09 | 36.87 |

The independent audit agrees on all 8,470 returned programs in these
20 traced cells and 620 in the six world cells. See `launch/frozen.sh`,
`launch/gains.py`, `dev-{speed,work}-*.json`, `world-speed-*.json`,
`pair-{speed,work}*.json` and `audit-speed{,world}.json` with adjacent
time logs and raw rows.

## Learning which arguments to read

In the first two mining passes 913 verified solutions take two or
three arguments. Of those, 608 ignore at least one. The word model
averages over arguments and always charges three for a copy. Test
a model of the missing decision using the same 1,412 solutions.
No position, name or source features.

Predict whether each input occurs at all from the shown properties
of that argument and the goal. Use a logistic model with L2 penalty
16 on multi-argument tasks. Preserve the most probable input's price.
For each other input add one or two times the log ratio of the highest
probability to its own probability, rounded and capped at six extra
units. Use the cheaper representative if input columns match. Single
inputs stay unchanged. Test the sum of both policies' prediction
and search times.

On tune predict that discounting relevant inputs increases coverage
at 10k. Require at least four net gains at 10k or 50k, two net at
4+ reference steps, no regression at the other cap, and a gain over
the same solver with sufficient work to cover both aggregate call
time and solver CPU. Use 1.5× or 2× attempts for that control if
needed. Prefer the gentler choice if within one summed solve. Check
a winner under the 20 ms schedule on tune before considering a dev
registration. No dev read if neither passes.

## What learning buys at each deadline

![Solve rates by deadline and gains from learning](../reports/traced-fragment-search-20261220/deadlines.png)

**Learning helps most when inference is cheap.** At 5 ms it adds 53–60
solves, including 21–22 at 4+ reference steps. At 1.5 s, it adds 12 in
all three repeats, but these are the same tasks. The first-pair interval
includes zero. The 20 ms point on this curve imposes a **1M** attempt
ceiling like the other four points. The [50k comparison](#matched-inference-with-the-faster-solver)
has a different stopping rule. With a smaller work budget, a search
can move to the final joins sooner.

| Deadline | First, fixed → learned / 600 | Second | Third | First 95% interval, points | First at 4+ steps / 300 | First beyond full replay / 461 |
|---|---:|---:|---:|---:|---:|---:|
| 5 ms | 234 → 294 | 232 → 289 | 239 → 292 | +6.71 to +13.45 | 41 → 63 | 133 → 167 |
| 20 ms | 299 → 337 | 300 → 336 | 298 → 339 | +3.57 to +9.23 | 68 → 85 | 183 → 206 |
| 100 ms | 347 → 363 | 346 → 362 | 347 → 365 | 0.00 to +5.33 | 97 → 100 | 223 → 231 |
| 500 ms | 377 → 386 | 377 → 386 | 376 → 387 | −0.82 to +3.86 | 113 → 116 | 246 → 253 |
| 1,500 ms | 380 → 392 | 380 → 392 | 380 → 392 | −0.17 to +4.29 | 117 → 120 | 249 → 259 |

| First pair | Summed call wall s | Summed call CPU s | Million VM executions | Late joins |
|---|---:|---:|---:|---:|
| 5 ms | 2.27 → 2.07 | 2.12 → 1.94 | 1.31 → 0.71 | 7 → 13 |
| 20 ms | 7.37 → 6.06 | 7.03 → 5.77 | 3.95 → 2.52 | 0 → 4 |
| 100 ms | 28.47 → 22.90 | 27.27 → 21.94 | 14.69 → 9.68 | 0 → 2 |
| 500 ms | 110.69 → 90.51 | 106.27 → 86.88 | 54.93 → 36.16 | 0 → 0 |
| 1,500 ms | 269.57 → 227.68 | 258.73 → 218.69 | 128.45 → 89.67 | 0 → 0 |

The limits apply to returning the answer. Of 18,000 calls, 591 returned
control after the deadline, 58 by more than one millisecond. Those
calls earned no credit. They are included in the timing, as are all
failed searches. All 13,347 returned programs pass the independent
check of both the shown and held-out grading decisions, including the
incorrect answers. No missing rows or grades, no late answers accepted
and no attempt overages. Intervals resample source questions with no
correction for multiple comparisons.

Evidence at 4caf043, 1db7512 and 7d634a8 (identical solver code at
d795f6d), `launch/{frozen.sh,rapid.py}`, `rapid.png`, `dev-rapid*.json`,
`pair-rapid*.json`, `audit-rapid*.json`, raw rows and time logs.

## Can changes across examples reveal the operations?

The current features summarize each shown pair in isolation, then
take means and standard deviations. They do not directly measure
how changes in an argument track changes in the output. A function
that adds three to its input preserves pairwise differences, even
if its inputs are nowhere near three.

Use the same 1,412 verified programs and regularization. For each
argument compare the length, sum, minimum, maximum, first and last
value with the length and sum of the result across pairs of examples.
Measure changes in order, absolute size and ties, equality or reversal
of differences, and proportionality. Pool over arguments without
identifiers or positions. For integers use the singleton sequence.
Add this block at full or half weight after standardization. Predict
a benefit on unseen arithmetic tasks and a small time overhead.

On tune, compare against ordinary conditional pricing at 10k and
50k attempts, using the same 204 words and 10% joins. Require at least
four net gains at one cap with two net at 4+ steps, no regression at
the other and a gain over enough extra attempts to cover aggregate
solve time and CPU. Use 1.5× then 2× if needed. Prefer the smaller
weight within one combined solve. Verify a winner under three paired
20 ms repeats on tune before any dev registration. No dev read for
a failed pilot.

## List decomposition with compact tables

**399/600, with a small and uncertain contribution from learning at
this budget.** At 1M attempts, learning gains 22 and loses 15 vs
fixed prices (+1.17 points, interval −0.93 to +3.32). Against the
larger fixed control it gains 21 and loses 15 (−1.07 to +3.10).
Decomposition itself helps at 100k, adding 11 with fixed prices and
7 with learned prices compared with the corresponding direct search.
It changes the algorithm in both arms.

| Attempts, indexed | Solved / 600 | Elapsed s | CPU s | In solve calls, wall / CPU s |
|---|---:|---:|---:|---:|
| Fixed 100k | 382 | 13.40 | 92.77 | 85.75 / 82.27 |
| Learned 100k | 391 | 15.05 | 95.59 | 87.55 / 84.05 |
| Fixed 150k | 387 | 17.96 | 126.32 | 120.49 / 115.62 |
| Fixed 1M | 392 | 74.90 | 576.34 | 586.97 / 563.71 |
| Learned 1M | 399 | 84.92 | 627.33 | 640.12 / 614.47 |
| Fixed 1.5M | 393 | 115.73 | 876.28 | 899.52 / 863.79 |

All six cells match the preceding indexed study on every non-time
field, including the 3,154 programs. All regraded without discrepancy.
Both 1.5× controls cover every timing measure. See
`dev-fastidx-*.json`, `audit-fastidx.json` and `pair-fastidx*.json`,
with the raw outputs and time logs (7d634a8 and b3bc6e6).

For **direct search** at 100k learned, the next covering fixed
control at 150k solves 374 vs 384 (+29/−19, interval −0.67 to +4.06).
Fixed takes 18.61 s, 132.29 CPU, 127.51 / 122.45 s summed calls.
All 496 returns regrade. Evidence at 0ae6dd3 in `launch/workarg.sh`,
`dev-work-fixed150.json`, `audit-work150.json` and `pair-work150.json`.

## Input choice and changes across examples on tune

Keep the simpler policy. Neither pilot gains four solves overall or
two at 4+ steps on tune. No dev comparison for either one. The two
weightings for changes add 216 features to the 199 in the original
model. The input predictor sees 2,201 arguments on 913 solved tasks,
of which the programs use 1,443. Its 74% training accuracy does not
translate into more than one extra solve.

| Change to the two-pass policy | 10k / 291 | 4+ steps | 50k / 291 | 4+ steps |
|---|---:|---:|---:|---:|
| None | 197 | 61 | 213 | 72 |
| Input price multiplier 1 | 197 | 61 | 213 | 72 |
| Input price multiplier 2 | 198 | 61 | 214 | 72 |
| Changes, half weight | 200 | 62 | 214 | 73 |
| Changes, full weight | 199 | 60 | 212 | 71 |

Files at 0ae6dd3 in `launch/arguments.{py,cpp,sh}`, `arguments.npz`,
`arg{0,1,2}-*.json`, `launch/cross.{py,sh}`, `cross{0.5,1}.npz` and
`cross{0.5,1}-*.json`. All 2,910 calls scored within their work caps.

## Charging the search that trained the policy

**Can the gain survive paying for learning once?** All the main
comparisons above fix the compute to solve each new task. A user
starting without weights and solving a single small batch would
also pay to mine the programs and fit the policy. Count that cost.

Use a single fixed-price harvest on the 2,053 mining tasks, the original
156 words with 10% of the work reserved for joins and no lifting. Cap
at 1,024 or 4,096 attempts per task. Fit the unchanged conditional
model once on all verified returns from that pass. Use separate fresh
processes for mining, fitting and solving, including compilation and
grading. Compare on tune at **10k** and **50k** attempts with the
standard 204 words and 10% joins. Check the same caps on a fixed
control, the usual full policy and the one-pass, 50k-cost training
harvest already available. Expect the cheaper harvest to keep much of
the gain, with most of its losses on longer tasks.

Select the smaller harvest if within two tuning solves of the larger
one at 10k. For dev require a gain on tune of at least 10 over fixed
10k and at least 3 among tasks with 4+ steps. Otherwise report the
pilot and stop this comparison. At no point pool the two harvests.

Before dev freeze the weights and a comparison at 10k. Compare to
fixed costs on the same **total CPU** budget for one batch of 600 and,
separately, on a budget covering both CPU and elapsed time. To give
the fixed policy the advantage, use the first **larger** measured
control on the 10k, 15k, 20k, 25k, 30k, 40k, 50k, 75k, 100k, 150k
ladder. Use times alone to move up. Include all grading and startup
in both budgets, and repeat the selected comparison three times for
time variation. Count mining and fitting once per batch. Also estimate
how many independent batches of this size would amortize training
against the first covering control for inference alone. Do not use
repeated scores as independent tasks. No claim of a single-batch
win if a cheaper or covering fixed control reaches the learned score.

## Review of the shared list deadline

At 100 ms on tune, direct → indexed gave 192 → 194, 191 → 194,
190 → 193 with fixed prices, and 206 → 206, 206 → 208, 208 → 208
with learned prices. At 1,500 ms the fixed gains were four in
each pair and learned gains two, one of those at 4+ steps.

**Before dev, correct and repeat.** Review caught an accounting
problem. The Python replay of a list program checked the clock between
shown inputs. A slow single input could overshoot before rejection.
On the shorter deadline the largest overrun was 9.81 ms. One late
failure reported exhaustion instead of a clock miss. Also, the next
call could pay for discarding a failed fallback’s interpreter cache.
No late answer counted. No safety alarm fired. Evidence `ic*.json`
with the working diff saved in `launch/indexed-pilot.patch` and
`launch/ictune.sh`.

Shorten the worker alarm during replay when the solve deadline
comes first, distinguish a budget miss from the safety guard,
and charge cleanup to the same call. Repeat all 24 tune cells with
the same requirements before considering a new dev comparison.
Predict no change to the outcome at 1,500 ms. As with the direct
search, the cutoff determines which returned solutions are eligible.
Report actual times including any overrun.

## Does 15k fixed really cover 10k learned?

The [direct work comparison](#matched-inference-with-the-faster-solver)
gives a 35-task gain over fixed 15k, but just 0.13 s separates
whole-process elapsed times in one run. Check the bracket, including
the more conservative 20k control. Freeze the same weights, 204 words
and 10% joins without a deadline. Run two more complete sets of the
fixed 10k, 15k and 20k and learned 10k cells in fresh processes, with
order reversed in the second set. Require exactly the same programs
and work. Compare medians of process and solve-call wall and CPU times.
Report all controls, per-band results and the first fixed control
covering learned on all four medians. Expect 15k to cover the sum of
solve calls, and 20k to cover the entire process. The [one-harvest
comparison](#charging-the-search-that-trained-the-policy) may reuse the
same controls. No further choice of the search policy from dev.

## Shared list deadline on tune and dev plan

The corrected tune comparison passes the earlier rule. At 100 ms,
fixed prices give 190 → 193, 191 → 193 and 191 → 192. Learned
prices give 207 → 209, 206 → 207 and 207 → 211. At 1,500 ms,
all three repeats give 213 → 217 fixed and 217 → 219 learned.
The longer bands give 68 → 71 and 76 → 77. No per-task work limit
was exceeded or late answer accepted. The largest overrun on a call
that used the fallback fell from 9.81 ms to 0.35 ms. On the full set
of 6,984 calls, 66 finished late, all misses. The largest overshoot
was 3.62 ms and no safety alarm fired. Evidence `retryic*.json`,
`launch/retryic.sh` and `launch/indexed-corrected.patch`.

**Freeze the dev check.** Repeat the same comparison on 600 dev
tasks. Four settings per deadline (direct and indexed, each with
fixed or learned prices), three runs each, 100 and 1,500 ms, at
most 1M attempts per task, 10% joins in work and clock, extended
vocabulary, unchanged `clean-p2.npz`. Same checks for overrun,
work and grading as the main curve. Keep the first pairs for
uncertainty and show all repeat counts. Predict at least five extra
solves from list decomposition at the longer deadline with both
policies. Distinguish this from changing the policy with the solver
fixed, where I expect fewer than 15 net gains at 1,500 ms. Report
the effect even if these predictions fail.

## One short training pass on tune and the frozen cost comparison

The 1,024-attempt harvest passes the tune requirement at 10k, +11
with nine more long tasks, and is within one solve of the longer
harvest. At 50k this policy ties fixed. Both cheap training sets
have far fewer long solves than the full training set.

| Policy | Training tasks solved | Offline wall / CPU s | 10k / 291 | 4+ steps | 50k / 291 | 4+ steps |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | — | — | 176 | 44 | 194 | 56 |
| 1,024 attempts with joins | 859 | 7.65 / 17.26 | 187 | 53 | 194 | 55 |
| 4,096 attempts with joins | 1,085 | 8.69 / 33.41 | 188 | 54 | 200 | 61 |
| Original first pass | 1,193 | 20.11 / 120.66 | 198 | 62 | 212 | 71 |
| Full two passes | 1,412 | 46.62 / 278.77 | 197 | 61 | 213 | 72 |

All 4,865 returned programs in the 12 new cells regrade at 5c6e04e.
Evidence `launch/cheaptune.sh`, `cheap-*.{json,npz}` and
`audit-cheap-{mine,tune}.json`.

**Dev registration.** Use `cheap-p1024.npz` (SHA-256 84bfb51e)
at 10k, no clock or indexing, extended words and 10% joins. Predict
at least ten more solves than fixed 10k but no gain after charging
training for one batch. Use the [cost ladder](#charging-the-search-that-trained-the-policy)
with three timed runs per point, comparing the median of the sum
of mining, fitting and solving for each replicate. Rebuild twice to
check numeric reproducibility. Use the already registered direct
runs for fixed 10k through 20k and any identical control already
measured as the first repeat. Run through 100k or continue to 150k
if needed to cover wall and CPU. Report the first covering budget
by median cost even if its solve count is worse than a cheaper one.
Use the first pair for paired differences. Other repetitions check
run time and determinism only. This extra accounting includes policy
training, which the project's [solve-time metric](../docs/metrics.md#cost-to-clear)
normally excludes.

## Repeating the 10k policy against larger fixed controls

**The 15k fixed control covers all four median time measures.** It
solves 324 vs **359** learned at 10k, +46/−11 (+5.83 points, 95%
parent interval +3.40 to +8.41). The gain is 17 at 4+ steps and
25 beyond whole-program replay. Even 20k fixed trails by 29 (+43/−14,
+4.83 points, +2.36 to +7.47). It uses more solve time in every band.
No single policy clears the set. As elsewhere, the training cost is
separate here.

| Policy | Solved / 600 | Elapsed s, all three | Median CPU s | Median call wall / CPU s | Million VM executions |
|---|---:|---:|---:|---:|---:|
| Fixed 10k | 311 | 4.76, 4.77, 4.80 | 18.92 | 12.44 / 11.97 | 7.17 |
| Learned 10k | 359 | 5.40, 4.10, 5.46 | 23.48 | 15.23 / 14.45 | 6.22 |
| Fixed 15k | 324 | 5.53, 5.54, 5.62 | 24.71 | 17.93 / 17.15 | 10.11 |
| Fixed 20k | 330 | 6.28, 6.27, 6.26 | 30.01 | 23.21 / 22.13 | 12.54 |

| Reference steps | Solved / 100 at fixed 15k, fixed 20k, learned 10k | Median call seconds in the same order |
|---|---:|---:|
| 0–1 | 91, 91, 93 | 0.72, 0.93, 0.55 |
| 2 | 81, 81, 90 | 1.33, 1.47, 0.64 |
| 3 | 71, 73, 78 | 2.65, 2.96, 1.55 |
| 4–5 | 34, 35, 43 | 3.63, 4.54, 2.98 |
| 6–8 | 31, 33, 34 | 4.33, 5.74, 4.22 |
| 9+ | 16, 17, 21 | 5.27, 7.50, 5.29 |

The time advantage over 15k is aggregate. At 9+ steps the medians
are within 0.02 seconds and slightly favor fixed. VM executions
count uncached word applications on individual examples. A word may
expand into several basis operations. The execution counts are
comparable within this solver only.

All non-time fields match across all three copies of each cell. The
independent audit of repeats two and three agrees on all 3,370
programs. See `launch/{bracket.sh,rep.py}`, `dev-rep{2,3}-*.json`,
`audit-directrep.json` (5c6e04e and 4db276a) and `pair-work{10,15,20}.json`.

## Can agreement across different searches resolve false fits?

The earlier two-search selector helped overall on tune but gained no
long solves. The eight-fit selector saw nearby programs from a single
ordering, many nearly identical. In the 400k indexed tune cell, 57 of
72 misses are programs fitting all six shown examples and failing
held-out. This motivates one more test of *diverse* fits.

Spend 50k attempts each on four deterministic indexed searches with
10% joins and lifted words. Use full learned costs, fixed costs,
learned word frequencies, and 1.6 times the conditional correction,
in that order. Take one fit each. Contrast with a single full-policy
search at 200k and 400k, using fresh cells on tune. First look only
at headroom. If an oracle choosing among those four fits cannot
gain at least eight solves over the better single search and four
at 4+ steps, stop. Grading the alternatives is only for measuring
this ceiling. These grades never enter the selector.

If there is room, generate the same four candidates per mining task
with the existing four-way, parent-held-out first-pass policies.
Train a small pairwise logistic selector on tasks with at least one
correct and one incorrect fit. Fit on the mining groups alone. Use
program simplicity, search effort, approach identity and agreement
between candidates. Measure semantic agreement also on unlabeled
inputs made by swapping a shown argument or perturbing integers
and lists. Use regularization 5 and equal weight per task. Compare
the selector with and without these probes to always taking the
first available candidate. Grade only the final choice for the
actual score.

Predict that semantic agreement helps over taking the first fit.
Require a gain on tune of at least five over the 200k single, at
least two at 4+ steps, three overall over taking the first, and a
gain over enough single-policy work to cover summed search and
selection wall and CPU. Use 400k then 800k if necessary. Prefer the
simpler selector if within one solve. Use no dev data for selection
and no dev run without a new registration.

## Recheck the documented commands after adding a shared clock

The list checks changed when the runner clears replay state and
introduced a clock path even when indexing is disabled. Verify that
the documented commands still reproduce the results. With current
code, repeat the saved-policy and fixed pair three times at 20 ms,
50k attempts, 10% timed joins, lifted words and no indexing. Report
all six counts alongside the original pairs. Repeat the untimed 1M
indexed pair once. Expect the direct deadline gain to stay positive
and every non-time field of the indexed pair to match. Do not change
settings based on the recheck. Audit all eight cells.

## List decomposition at matched deadlines on dev

**397/600 at 1.5 s** in each of three runs, using the learned prices
and list solver. With prices fixed, enabling list decomposition gives
+12/−0, including eight more at 4+ steps. With learned prices it
gives +5/−0 (sign p = .063, four more at 4+). The gain is small,
and the large-budget learning effect remains inconclusive.

| Deadline | Search | Fixed / 600 | Learned / 600 | First net gain from learning, 95% interval in points | First 4+ steps / 300 |
|---|---|---:|---:|---:|---:|
| 100 ms | Direct | 347, 350, 347 | 364, 361, 359 | +17, +0.34 to +5.40 | 97 → 100 |
| 100 ms | With lists | 360, 360, 359 | 370, 371, 367 | +10, −0.82 to +4.22 | 104 → 104 |
| 1.5 s | Direct | 380, 380, 380 | 392, 392, 392 | +12, −0.17 to +4.29 | 117 → 120 |
| 1.5 s | With lists | 392, 392, 392 | 397, 397, 397 | +5, −1.28 to +2.99 | 125 → 124 |

Different comparisons can give the same totals. At 1.5 s, turning on
learning in the list solver gains 21 tasks and loses 16 (p = .51),
including eight gains and nine losses in the longer bands. Repeating
on the same 600 tasks does not narrow the sampling uncertainty. The
100 ms direct results in this table are fresh repeats for the paired
check of the list solver. The [original deadline curve](#what-learning-buys-at-each-deadline)
reports its own runs.

| First pair | Call wall s | Call CPU s | Million VM executions |
|---|---:|---:|---:|
| 100 ms direct | 28.46 → 22.88 | 27.25 → 21.92 | 14.97 → 9.86 |
| 100 ms with lists | 26.73 → 21.65 | 25.62 → 20.74 | 14.25 → 9.58 |
| 1.5 s direct | 268.61 → 227.30 | 257.96 → 218.22 | 129.99 → 90.17 |
| 1.5 s with lists | 252.46 → 215.45 | 242.43 → 206.79 | 123.57 → 87.90 |

Over 14,400 calls, 127 misses finished after their deadline, 60
by more than a millisecond. The longest overrun was 3.98 ms.
No late answer counted, no missing grades and no work overages.
All 12,077 returned programs regrade. See `launch/devic.sh`,
`dev-ic*.json`, `pair-ic*.json` and `audit-ic*.json` at 4db276a,
9315ea8 and b5f2888, with solver code at 5c6e04e.

## When training counts against the budget

![Traced dev coverage by CPU cost, with and without training](../reports/traced-fragment-search-20261220/costs.png)

**Use the fitted policy if available. There is no single-batch
advantage from training it from scratch.** At 10k attempts the short
pass gives 342/600, +43/−12 over fixed 10k. The fixed control covering
its inference time and CPU at 15k gets 324, +36/−18 for learning.
Including training changes the comparison.

- The short pass plus solving costs 38.70 CPU seconds. At 30k, the
  first fixed control covering this, both solve **342** and both
  get **93 at 4+ steps**. They exchange 27 tasks each way (95%
  interval −2.51 to +2.48 points). Fixed costs take 40.28 CPU seconds
  but 7.65 s elapsed vs 11.64.
- Requiring both elapsed and CPU coverage takes the control to 75k.
  It gets 370 vs 342 (+15/−43 for learning, −7.47 to −2.09 points).
  The fixed 40k and 50k runs already get more in less elapsed time.
- The full two-pass policy solves **359**, taking 5.40 s elapsed and
  23.48 CPU with weights ready. Including training makes that 52.02 s
  and 302.25 CPU. Fixed 100k gets 371 in 13.46 s and 93.55 CPU. The
  large timing difference includes the cost of running the compiler,
  grader and optimizer in separate processes. It does not include
  unrelated pilot runs.

| Attempts at fixed prices | Solved / 600 | 4+ / 300 | Elapsed s | CPU s | Sum of solve calls, wall / CPU s |
|---|---:|---:|---:|---:|---:|
| 10k | 311 | 75 | 4.77 | 18.92 | 12.44 / 11.97 |
| 15k | 324 | 81 | 5.54 | 24.71 | 17.93 / 17.15 |
| 20k | 330 | 85 | 6.27 | 30.01 | 23.21 / 22.13 |
| 25k | 334 | 86 | 5.70 | 35.27 | 28.45 / 27.24 |
| 30k | 342 | 93 | 7.65 | 40.28 | 33.33 / 31.93 |
| 40k | 350 | 99 | 8.63 | 48.25 | 41.24 / 39.54 |
| 50k | 357 | 104 | 9.50 | 55.43 | 48.89 / 46.87 |
| 75k | 370 | 111 | 11.96 | 72.98 | 66.97 / 64.27 |
| 100k | 371 | 110 | 13.46 | 93.55 | 87.98 / 84.43 |

**Reuse estimate.** Divide the one-time training cost by the measured
saving per batch, round up and take the larger of the two requirements
for CPU and elapsed time. For the short policy vs fixed 15k that gives
17 batches. For the full policy vs fixed 15k the difference in elapsed
time is just 0.14 s and the estimate of 334 batches is unstable. Vs
fixed 20k (330 solved) it takes an estimated 54 batches, and vs 50k
(357 solved) about 12. These are projections for independent batches
of 600 with the same task mix, machine, setup and external grading.
No multi-batch measurement or solve-rate claim about future tasks.

All medians are over three fresh processes for each phase, taking
the sum per repeat before the median for combined costs. Full
training was measured once and charged identically in all three
projections. The three short harvests and fits match on all
non-time search fields and numeric arrays. Each dev point exactly
reproduces the programs, work and grades. The new cells regrade on
all 2,034 training and 8,622 dev returns. Evidence `launch/{cold.sh,tinycost.py,rep.py,costs.py,costfig.py}`,
`cheap-mine1024-r*.json`, `cheap-p1024-r*.npz`, `dev-cheap-learn*.json`,
`dev-rep*-fixed*.json`, `pair-cold*.json`, `audit-cheap*-reps.json`,
`costs.json` and `costs.png`. The new timed runs use b5f2888 and
c6f2034, solver code at 5c6e04e.

## The ceiling on selecting among four fits

**Stop at the tune ceiling.** A selector allowed to see the answers
could get 227/291, eight more than the 400k single search. At 4+
steps its ceiling is **76 vs 77**. It cannot meet the required
four-task headroom in the longer bands. Do not train a selector
or evaluate these choices on dev.

| Indexed searches on tune | Solved / 291 | 4+ steps | Sum of wall / CPU seconds |
|---|---:|---:|---:|
| Learned 50k | 216 | 73 | 14.00 / 13.34 |
| Fixed 50k | 204 | 59 | 15.85 / 15.16 |
| Frequencies 50k | 204 | 60 | 22.22 / 21.27 |
| Stronger conditioning 50k | 209 | 70 | 16.04 / 15.38 |
| Learned 200k | 217 | 75 | 35.23 / 33.82 |
| Learned 400k | 219 | 77 | 60.17 / 57.75 |

Trying all four spends 68.10 wall and 65.15 CPU before selection.
Of 109 tasks with different programs, 36 had both correct and
incorrect proposals. Taking the first available fit scores 216.
Independent grading agrees on all 1,613 programs. Evidence at
c6f2034 in `launch/panel.{sh,py}`, `panel-*.json` including
`panel-headroom.json` and `audit-panel.json`.

## Reproducing the documented budgets

The final solver at 5c6e04e gives the following fresh 20 ms results.
The deadline includes pricing, encoding, search and returning the
program. These are timing repeats on the same tasks, with the saved
two-pass weights, 50k attempts and 10% reserved for joins. The first
triplet in the [original comparison](#matched-inference-with-the-faster-solver)
remains the basis for the figure.

| Pair | Fixed → learned / 600 | Gained / lost | 4+ reference steps / 300 | Beyond whole-program replay / 461 | Summed call wall / CPU seconds, fixed → learned |
|---|---:|---:|---:|---:|---:|
| 1 | 301 → 343 | 53 / 11 | 71 → 89 | 185 → 212 | 7.31 / 6.98 → 5.94 / 5.67 |
| 2 | 298 → 350 | 59 / 7 | 68 → 94 | 181 → 219 | 7.28 / 6.94 → 5.94 / 5.68 |
| 3 | 297 → 344 | 58 / 11 | 65 → 92 | 182 → 213 | 7.29 / 6.94 → 5.94 / 5.66 |

The first difference is +7.00 points, 95% interval +4.31 to +9.84
by parent. Across all six pairs including the earlier set, the
net gain ranges from 42 to 52, with 18–27 extra long solves and
27–38 beyond complete program replay. In this recheck 28 of 3,600
calls finished late, one by over a millisecond, all misses.

At 1M attempts with list decomposition and no deadline, fixed vs
learned gives 392 vs 399 again. All 1,200 records match the preceding
pair except timing. Total elapsed times are 75.05 vs 82.54 s and CPU
times 566.86 vs 618.42 s. The indexed runs take 577.85 vs 630.64 s
inside solve calls and use 324.81M vs 252.09M VM executions.
This is an equal-work result. The 1.5M fixed control with more time
still leaves an inconclusive six-task gap.

All 3,511 returned programs from these eight cells regraded independently
with no disagreements, missing rows or unknowns. The weights from the
fresh training rebuild match every numeric array in the saved policy.
See `launch/finalcheck.sh`, `dev-check20-*.json`, `dev-checkidx-*.json`,
`pair-check20-*.json` and `audit-docs.json` at c6f2034 and a5ad959.
No test task has been opened.
