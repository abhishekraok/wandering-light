# Can action prices learn from the work they cause?

## Before matching action frequencies, 2026-12-26 Pacific

A solver can learn that a step is common in successful
paths and still spend too much time trying it. An action
combining two earlier values can have many more possible
calls than one consuming a single input. Conversely,
some highly useful actions rarely get a turn. Count
what the policy actually tries and feed back that
discrepancy at its next update.

This takes the idea of comparing feature counts from
[maximum entropy inverse reinforcement learning](https://cdn.aaai.org/AAAI/2008/AAAI08-227.pdf).
Here there is no expert, trajectory distribution or
likelihood gradient. Use the search's own submissions.
[Operation credit](traced-operator-credit.md) limited the
fuel of a call in the same search. [Failure prices](traced-fragment-search.md#training-on-the-remaining-tasks-and-using-failed-fits)
used external grades. This rule observes only attempts
and actions in a submitted path.

* For each request with a submitted program count the
  primitive actions in its chosen path and in all attempted
  applications, successful or otherwise. Exclude reads
  and newly invented calls from **both**. Keep the
  existing learner unchanged, including its ordinary
  expansion of learned calls. Normalize the attempt
  histogram to the length of that primitive path. Sum
  the two histograms over earlier batches, obtaining
  use U and effort E in common units. Leave the original
  conditional logits and new functions alone. Add
  `0.5 log((U+8)/(E+8))` to the primitive logits.
  The smoothed ratio is one when they match. The
  additional state is two numbers per primitive.
* Run the [forward stream](traced-learning-without-requests.md#order-zero-first-submissions-and-frozen-transfer)
  at 50k with equal starting prices and the standard
  growing ridge learner. First answers only, no grade
  in training. Try the reverse sign, full and quarter
  strength, shuffling the correction inside argument
  signatures, pooling by signature and using the
  conditional model's frequency prior again as a
  sharpening control. Compare to the uninstrumented
  learner and the new recorder with correction off.
  Check original answers and work, independently
  regrade, and replay the statistics. Report how
  different the actions used are from those tried.
* Expect half strength to help more than sharpening,
  especially on long questions. Screen on order zero.
  Repeat the primary and any strength adding 0.5 points
  overall with higher 4+ or saving 10% on both clocks
  for at most 0.5 points lost. Include controls at
  50k, 62.5k, 75k, 100k then double for coverage.
  Keep orders together in source-paired 95% intervals.
  Count the whole stream including learning, prediction,
  instrumentation and grading.
* Also test the same statistic on both [typed list
  streams](search-learning-across-machines.md) with
  the type heuristic, 1024 calls, order zero, no
  backward steps or added functions. Group by input
  and output type for the controls. Keep the same
  screen. Here one result has many alternative paths
  but there is no Cartesian product of argument
  choices. A reversal would narrow the explanation.
  Require positive lower bounds over ordinary learning
  at covered cost and a gain on 4+ for any claim of a
  solve advantage. No dev. Do not use the locked test.

Evidence under `checkpoints/learning-value-20261221/`
in the main checkout. Prefixes `xp` and `xt`.

## Sharpening is competitive in the first order

**Full correction qualifies on the stack.** The
registered half strength does less. Giving the
ordinary log frequency prior more weight almost matches
the full rule. That control uses the same norm for the
added vector as the half rule, without using which
specific actions are overexposed as the direction.

| Feedback | Stack | Stack 4+ | Typed stream A | Typed stream B |
|---|---:|---:|---:|---:|
| Ordinary or recording alone | 64.49% | 44.52% | 45.05% | 44.04% |
| Half | 64.83% | 45.22% | 45.05% | 44.20% |
| Full | 65.22% | 45.93% | 45.21% | 44.15% |
| Quarter | 64.88% | 45.08% | 45.27% | 43.78% |
| Reversed | 64.44% | 45.37% | 45.27% | 43.94% |
| Shuffled | 64.88% | 44.80% | 45.53% | 44.10% |
| Grouped | 64.64% | 44.52% | 45.32% | 44.15% |
| Sharpen prior | 65.12% | 45.93% | 45.11% | 43.94% |

The share of primitive probability mass that would
need to move to match use with attempts falls from
57.45% on the first stack batch to 25.06% over the
whole stream with recording alone. It ends at 20.66%
under the full correction. The gain in first answers
for full correction is +0.73 points [−0.05, 1.49]
against ordinary learning with 2.61% less CPU and
3.08% less elapsed time. Sharpening gives +0.63
[0.10, 1.23] and saves 4.66% CPU and 4.55% elapsed.
These are single timings.

On typed lists the recorder sees 22.33% and 21.83%
discrepancy at the last refresh. No rule meets the
screen. The full correction increases cost on both
clocks by over 5% on both streams. Recording without
correction matches ordinary search. Reconstructed the
logged effort, training updates and results. Evidence
in `launch/{xpcommon.py,traffic.py,traffic-src/,xpadapter.py,xpschedule.py,xpverify.py,attempt-feedback-xp.sh}`,
`xp0b50000-checked.json`, `audit-xp0b50000.json`,
`launch/{xtnative.py,xtlive.py,xtcheck.py,typed-feedback-xt.sh}`
and `xt{1,2}r0b1024-checked.json`. 2026-12-26 Pacific.

### Check ordering and transfer

Repeat half, full and sharpening on all orders and
both machines. Keep ordinary and recorder-only controls,
and the grouped and shuffled controls on the stack.
Include the screen order and report variability. Use
median full costs across orders with the original grid,
also on typed lists in proportion to their budget.
Compare sharpening directly before crediting the
per-action signal. Expect a smaller stack effect
and little gain on typed lists. Evidence prefixes
`xp-pooled` and `xt-pooled`.

## Accounting for attempts helps a little on the stack

**The primary half strength loses at covered cost.**
Increasing the correction to full strength beats the
original priority rule on the median billing rule by
+0.50 points [0.13, 0.88], but the elapsed cost margin
is only 0.16%. Neither strength has yet shown that
which actions were tried matters beyond simple changes
to their frequencies. First answers, 50k attempts,
learning forward without grades. CPU and elapsed
compare the complete stream with the original.

| Change to primitive prices | Solve | 4+ | CPU | Elapsed |
|---|---:|---:|---:|---:|
| Original | 64.49% | 44.43% | — | — |
| Half correction | 64.91% | 45.32% | −2.81% | +0.40% |
| Full correction | 64.99% | 45.41% | −1.05% | −0.16% |
| Sharpen prior | 64.78% | 45.08% | −3.13% | −0.59% |
| Group by argument types | 64.82% | 44.71% | −1.14% | −0.25% |
| Shuffle within types | 64.70% | 44.71% | −0.68% | −0.47% |

* At half strength the first covering control gets
  62.5k and reaches 65.40%, giving a change of −0.49
  points [−0.83, −0.15]. At equal attempts the change
  is +0.42 [0.10, 0.76].
* At full strength, gains by order are +0.73, −0.29,
  +1.07 and by stream half +0.49 and +0.52. Compared
  with sharpening the prior the gain is +0.21
  [−0.13, 0.56]. Against grouping it is +0.18
  [−0.18, 0.54], and against shuffling +0.29
  [−0.05, 0.63]. Both controls and sharpening use
  half strength. Intervals are paired by source
  across orders including the screening order.

Verified first submissions and final estimates from
the saved usage and attempt counters. See
`launch/{xprepeat.py,xpschedule.py,xpverify.py,match-exposure-xpr.sh}`,
`xp*b*-checked.json`, `audit-xp*b*.json` and
`xp-pooled.json`. 2026-12-26 Pacific.

### Before resolving the small timing margin

Use the same orders. Repeat full strength and the ordinary
learner twice, verifying trajectories and arrays. Compare
with sharpening in the direction of the prior using the
norm of the **full** correction. Use the corresponding
counters in that learner, which will collect its own
experience. Use fresh timings for this control too.

* Compare the medians of repeated whole bills within each
  order and then across orders. Measure each control also
  at 52.5k and if needed 55k, 62.5k, 75k then double for
  coverage. Rotate timing order. Report whether both clocks
  fit in every order and provide the first covering result
  for each. Report the same-cap control too.
* Predict that full correction loses its clear gain over
  ordinary search at the first larger covering budget and
  does not beat equal-size sharpening. Require a positive
  lower bound by source and a positive 4+ change at
  covered cost against both before crediting the individual
  adjustments. These are repeated timings and an additional
  attribution check on the original streams. No new split
  and no dev. Evidence prefix `xrc`.

## The effort correction does not transfer to typed lists

![Counting attempts and counting successful uses on both machines](../reports/learning-value-20261221/attempts-and-usage.png)

Keep ordinary learning on typed lists. With the
original goals and the same call allowance, full
correction changes the solve rate by −0.09 points
[−0.41, 0.23]. With changed goals it adds 0.18
[−0.14, 0.51]. It also needs 4.43% more CPU and
3.51% more elapsed on the original goals, 6.27% and
6.20% more on the changed goals.

| Typed stream | Ordinary | Half | Full | Sharpen | Ordinary with 25% more calls | Full vs longer in points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Original | 44.95% | 44.84% | 44.86% | 44.57% | 46.40% | −1.54 [−1.99, −1.12] |
| Changed | 44.13% | 44.22% | 44.31% | 44.02% | 46.15% | −1.84 [−2.30, −1.40] |

The extra calls cover both median costs on each
stream. At 4+ full correction reaches 14.19% and
14.29%, against 16.26% and 16.67% with extra calls.
Half strength also loses at covered cost. Recording
alone reproduces the original scores, spending 2.12%
and 6.46% more elapsed. Paired intervals keep the
orders together for each request. Replayed updates
and solutions independently. See
`launch/{xtr.py,xtcheck.py,recheck-typed-xtr.sh,plot-attempts-and-usage.py}`,
`xt{1,2}-recheck.json` and `xt-pooled.json`.
2026-12-26 Pacific.
