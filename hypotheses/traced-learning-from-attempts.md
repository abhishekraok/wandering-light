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

## The direction of the correction adds no clear value

**Keep the attempt counter out of the learner.** When
the control sharpens the frequency prior by an adjustment
of the same magnitude as the effort correction, it
matches the score. That control still runs the counter
to determine the magnitude. Positive time changes below
mean the effort correction costs more than the control.

| Forward stream | Solve | 4+ | Effort gain in points [95%] | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Effort, 50k | 64.99% | 45.41% | — | — | — |
| Ordinary, 50k | 64.49% | 44.43% | +0.50 [0.13, 0.88] | −0.20% | +0.14% |
| Ordinary, 52.5k | 64.70% | 44.76% | +0.29 [−0.08, 0.67] | +0.32% | −0.38% |
| Ordinary, 55k | 64.88% | 45.13% | +0.11 [−0.25, 0.48] | −4.08% | −3.89% |
| Sharpen, 50k | 65.04% | 45.41% | −0.05 [−0.44, 0.34] | −0.97% | −0.43% |
| Sharpen, 55k | 65.43% | 45.79% | −0.44 [−0.83, −0.05] | −3.25% | −3.52% |

The first median coverage is 55k for ordinary and
50k for sharpening. The first covering **every** order
is 55k for both. At 52.5k sharpening used less of
both resources than the effort rule at 50k, despite
the cost ordering at equal limits. Such small timing
margins are unstable. Repeated trajectories, grades,
work and fitted arrays matched. Source-paired intervals
combine the presentation orders. The first timing of
ordinary and effort reuses the earlier launches.

Replaying the expanded paths, equal-size sharpening
increased the spread of the log frequencies by
19.29% to 22.92% across live updates, median 22.01%.
See `launch/{xradapter.py,xrcommon.py,xrverify.py,xrschedule.py,xrcost.py,sharpalpha.py}`,
`xrc-results.json`, `xrc-ratios.json` and
`audit-xrc*.json`. 2026-12-26 Pacific.

### Can a fixed frequency adjustment dispense with recording attempts?

Registered 2026-12-26 Pacific. Add 20% of the centered
log-frequency prior to the primitive logits. Apply this
rule to the smoothed counts across primitives at each
fit. Leave conditional and learned-function terms
unchanged. This is an approximation chosen from the
above stack streams, so a win there is exploratory.
Use a 20% reduction as a direction control. Neither
needs new statistics or an altered search engine.

* Compare to the ordinary learner at 50k online and
  after paying for any extra time. Use the same stack
  orders and price the whole process, rotating methods.
  Test 52.5k as a sensitivity check, then 55k, 62.5k,
  75k and doubling if required. Compare with both the
  first median coverage and covering every order.
  Verify nominal stock parity, training order, fits
  and regrading. Expect a half-point gain at equal
  attempts and little difference after extra search.
* Transfer unchanged to both typed streams at 1024
  calls. Try 5%, 10%, 25%, 50% and then doubling
  extra calls as needed for coverage, rounded up to
  a whole call. Expect the positive direction to
  help less here. Replicate a solve benefit only
  with a positive lower 95% bound at covered cost
  against ordinary search and an improvement on 4+.
  Use paired requests across orders as before.
* Test **frozen** transfer even if the online
  comparison is negative. Apply the same change at
  deployment to the existing [ungraded learner](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  Use its usual 100k deployment on excluded training
  sources. Include preparation, fitting, discovery,
  applying the adjustment and grading. Check the
  ordinary deployments against the saved runs.
  Use the stack cost rule, with extra limits scaled
  to this deployment. Use paired generating sources,
  orders together. The hypothesis is that a stronger
  frequency preference works best early in learning,
  so expect a smaller benefit on frozen models. No
  retuning, dev or locked test. Evidence prefixes
  `pw`, `pwt`, `pws`.

### The frequency adjustment depends on the stream

**Keep the ordinary learner.** Increasing the weight on
frequent primitives helps on the stack orders that
suggested it. Both typed streams show a loss even at
equal attempts. On new stack sources after practice
the same adjustment has essentially no effect.

![Effect of extra frequency weight across streams](../reports/learning-value-20261221/frequency-transfer.png)

| Setting and ordinary cap | Ordinary | Boosted | Change, points with paired 95% interval | 4+ ordinary → boosted |
|---|---:|---:|---:|---:|
| Stack online, 50k | 64.49% | 64.91% | +0.42 [+0.05, +0.80] | 44.43% → 45.08% |
| Stack online, 55k | 64.88% | 64.91% | +0.03 [−0.34, +0.41] | 45.13% → 45.08% |
| Typed stream A, 1076 calls | 45.35% | 44.40% | −0.96 [−1.33, −0.59] | 14.89% → 14.02% |
| Typed stream B, 1076 calls | 44.66% | 43.74% | −0.92 [−1.29, −0.59] | 14.65% → 13.79% |
| Stack frozen, 100k | 75.13% | 75.11% | −0.02 [−0.34, +0.31] | 60.11% → 60.16% |

The boosted learner always has the original attempt
limit (50k, 1024 or 100k). Ordinary stack search at
50k covers median cost, saving the boosted learner
1.53% CPU and 2.01% elapsed. At 52.5k ordinary solves
64.70%. Covering every order takes 55k. On typed lists
ordinary at 1024 solves 44.95% and 44.13%. Reducing
the frequency weight instead gives 45.02% and 44.43%,
against 64.20% online and 74.88% frozen on the stack.
All comparisons use training data. No dev or test.

Checked the nominal deployments, changes to the
smoothed prior, order and separate grading. The first
stack analysis read a missing budget key after timing
and auditing. Reused those measurements with the
budget recorded. Under `checkpoints/learning-value-20261221/`
see `launch/pwmodel.py`, `launch/pwtest-initial.py`,
`launch/pwtest.py`, `launch/{pwtr,pwtlive,pwtcheck}.py`,
`frequency-pw.log`, `frequency-pw-again.log`, `pw-results.json`,
`pwt-pooled.json`, `pwt1-recheck.json`, `pwt2-recheck.json`
and `pws-results.json`. 2026-12-26 Pacific.
