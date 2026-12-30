# How should an action model price the inputs of a computation?

## Before separating operation likelihood from paying for reads

The [competitor correction](traced-learning-from-search-boundaries.md)
compares a predicted distribution over actions with
the distribution of calls actually tried. Actions at
the same price may face very different competition
depending on how many arguments they take. There is
a simpler reason to care about that difference.

The [training counts](../experiments/traced_fragments/library.py)
omit input reads. The [search](../experiments/traced_fragments/search.cpp)
charges 3 per read. Write R for their count in a
tree, and k(w) for the number of arguments of each
non-read operation w, including 0 for a constant.
Counting edges gives

    R = 1 + sum over operation occurrences of (k(w) − 1).

Thus the fixed read charge adds 3 per binary action
and effectively discounts a constant by 3 relative
to a unary action. This is true in the compressed
vocabulary as well. To change the read charge from
3 to r, add (r − 3)(k(w) − 1) to each operation
price. This leaves a constant 3 − r per completed
tree before rounding and clipping. It only models
the *order of complete forward trees*. It need
not reproduce the execution of a different
enumerator with other tie breaks, retained states
or a backward search.

* Verify both identities on compressed practice
  paths. Fit an offset and a slope on k − 1 to
  the continuous price changes learned from
  [64 attempts on each earlier problem](traced-learning-from-search-boundaries.md#brief-searches-on-every-problem-keep-most-of-the-improvement).
  Use verified practice requests and weight
  operations by the original action probabilities.
  Report the slope and variance explained. This
  describes the earlier update, with no fitted
  slope used in the new model.
* Reuse 20k practice and the same fitted models,
  features, functions and stopping rules. Before
  clipping and rounding try r equal to 0, 1.5,
  4.5 or 6 alongside the original 3. My prediction
  is that paying less per read improves 4+,
  especially at 10k. Also try r = 2 log m, the
  cost of choosing uniformly among the m input
  positions. This keeps a charge when there really
  are more choices. Use the first shown input.
* Separately learn a single parameter q, the
  fraction of all nodes that are reads in compressed
  verified programs. A grammar that first draws
  whether to use an input would give every action
  a surcharge u = −2 log(1 − q), and price each
  read at −2 log q with another 2 log m for its
  position. Compare this model with the surcharge
  alone and with omitting the position price. This
  ignores type compatibility and correlations
  between reads. No new executions or grades to fit.
* Freeze the combined solver at 10k and 50k on
  excluded training sources before regrading.
  Reproduce ordinary answers and charges. Report
  solve, 4+, wrong, attempts and paired differences
  by generating program. Require at least +0.50
  points at either limit with positive lower bound,
  positive 4+ change there and no loss over 0.25
  points at the other. Prefer constant prices in
  order of increasing distance from 3, cheaper read
  first in ties, then surcharge alone, uniform
  positions, grammar without and with positions.
  Require a fresh whole-job cost comparison and
  confirmation on training tune before dev. No
  dev or locked test here. Prefix `d28ra` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## A smaller input charge helps at the shorter limit

![Reading inputs and pricing actions](../reports/learning-value-20261221/pricing-the-inputs-of-a-tree.png)

**Time the half charge and the learned action
surcharge.** Both cleared the 10k screen. Halving
gained 0.73 points [0.15, 1.32] overall and
1.69 [0.56, 2.89] at 4+. The action surcharge
alone gained 0.63 [0.10, 1.19] and 0.98 [0.00,
2.10]. At 50k neither had a clear advantage,
+0.10 [−0.44, +0.63] and +0.34 [−0.15, +0.84]
respectively. Doubling the charge hurt at both
limits. Removing it entirely missed the screen.

| Price rule | 10k | 4+ | Wrong | 50k | 4+ | Wrong | Work at 10k | Work at 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original reads | 72.04% | 53.51% | 16.07% | 75.11% | 59.41% | 17.78% | 100.00% | 100.00% |
| Remove read charge | 72.28% | 54.49% | 15.88% | 74.62% | 59.27% | 18.31% | 99.49% | 98.86% |
| Halve read charge | 72.77% | 55.20% | 16.07% | 75.21% | 60.25% | 17.78% | 97.68% | 97.19% |
| Raise read charge 50% | 71.85% | 52.95% | 15.68% | 74.82% | 58.29% | 17.97% | 104.50% | 102.78% |
| Double read charge | 70.63% | 51.26% | 16.03% | 74.28% | 57.72% | 18.41% | 110.78% | 110.15% |
| Input positions | 72.48% | 54.63% | 15.98% | 75.16% | 59.83% | 17.78% | 98.61% | 98.14% |
| Action surcharge only | 72.67% | 54.49% | 15.88% | 75.45% | 59.97% | 17.83% | 99.01% | 98.95% |
| Grammar | 72.63% | 54.78% | 16.42% | 75.11% | 60.53% | 18.12% | 97.33% | 96.65% |
| Grammar and positions | 72.28% | 53.93% | 16.03% | 75.21% | 59.69% | 18.02% | 99.55% | 100.08% |
| Observed competition | 72.97% | 55.62% | 16.07% | 75.35% | 60.81% | 17.88% | 97.32% | 95.53% |

* Work is the share of deployment attempts relative
  to ordinary search. At 10k the half charge used
  99.12% of the VM calls and the surcharge 98.00%.
  The last row uses extra practice observations.
  No other update needed more execution to fit.
  These are still comparisons at equal attempt
  limits.
* Both identities held on every compressed lesson.
  The fraction of reads averaged 45.98% across
  folds. That implies an action surcharge of
  1.23 and a read cost of 1.55 before charging
  for positions. Applying just the surcharge
  helped more at 50k than adding both terms.
  The difference is descriptive.
* On the earlier problems, weighted by predicted
  probabilities, observed competition changed
  prices by an estimated 0.52 for unary operations
  plus a slope of −0.90 per additional argument.
  The regression explained 25.88% of the variance
  on average. On excluded problems the half charge
  produced rounded changes with **−1.34%** cosine
  similarity to those learned changes. The surcharge
  reached 41.66%. The half charge can help for a
  different reason than the observed update.
* Matched reference decisions and charges, froze
  all submissions and regraded. Registered in
  `f634d0b1`. See `d28ra-frozen.json`,
  `d28ra-results.json`, `launch/d28racore.py`,
  `launch/d28ragrid.py`, `launch/d28rascore.py`
  and `launch/plot-pricing-the-inputs-of-a-tree.py`.
  2026-12-30 Pacific.

## Before timing the price rules

* Repeat on the same excluded training groups with
  fresh 20k practice and the combined solver. Compare
  the half charge and the surcharge alone at 10k
  with ordinary pricing. Share the same practice
  in each rotation. Half uses the ordinary fit.
  Fit the surcharge separately, computing reads
  from the verified action counts. Check the
  implied rates, prices, programs and work against
  the screen. Regrade independently.
* Include all costs from practice through grading.
  Rotate separate processes, warm builds throughout,
  and compare median total CPU and elapsed as in
  the [observation comparison](traced-learning-from-search-boundaries.md#brief-observations-still-cost-too-much).
  Expect small differences at equal attempts.
  Start ordinary search at 10k, extend to 10.5k,
  11k, 12.5k, 15k, 20k, 25k, 30k, 40k and 50k
  then double as needed. Also decrease from 10k
  to 9.5k and 9k, by 1k to 5k then halve if needed.
  Freeze using both costs before comparing grades.
  Report the largest tested affordable limit and
  the smallest covering one. Include spread across
  rotations where the crossing is close.
* Require a gain of at least 0.50 points with a
  positive paired lower bound and better 4+ at
  the covering limit to advance to training tune.
  Prefer the half charge if both pass. No dev
  or test. Prefix `d28rb`. 2026-12-30 Pacific.

## Both price rules fit on median time

![Comparing input prices at measured cost](../reports/learning-value-20261221/charging-for-input-pricing.png)

**Advance the half charge first.** On excluded
training sources at 10k it gained 0.73 points
[0.15, 1.32] overall and 1.69 [0.56, 2.89] at
4+. It used less CPU and elapsed in every order.
The learned surcharge met the advance criterion
on medians with +0.63 points [0.10, 1.19] and
+0.98 [0.00, 2.10] respectively. These repeat
the earlier decisions on the same problems.

| Price | Limit | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 8k | 71.75% | 53.23% | 15.73% | 97.23% | 98.30% |
| Ordinary | 9k | 71.94% | 53.37% | 15.83% | 99.28% | 99.77% |
| Ordinary | 9.5k | 71.99% | 53.51% | 15.93% | 99.01% | 99.34% |
| Ordinary | 10k | 72.04% | 53.51% | 16.07% | 100.00% | 100.00% |
| Half charge | 10k | 72.77% | 55.20% | 16.07% | 99.15% | 99.09% |
| Learned surcharge | 10k | 72.67% | 54.49% | 15.88% | 99.83% | 99.86% |

* Whole jobs relative to ordinary 10k including
  practice, fitting, deployment and verification.
  The shared ordinary fit was used directly for
  the half charge. The surcharge got a separate
  fit measuring input reads from the node counts.
  Across rotations, half charge CPU savings ranged
  from 0.10% to 1.47%, elapsed from 0.30% to
  0.97%. The surcharge ranged from 0.17% CPU
  saved to 0.27% extra and 0.45% elapsed saved
  to 0.06% extra. Avoid claims of a speedup.
* Ordinary 9k cost more than 9.5k. Using the
  registered clock rule the half charge gained
  0.83 points [0.25, 1.41] over the first covering
  limit of 9k and 1.02 [0.40, 1.66] over the
  affordable 8k. The surcharge gained 0.68 [0.15,
  1.25] over the affordable 9.5k. Ordinary
  10k is the strongest covering control for both.
* Checked training, read frequency, prices,
  stopping decisions, charges and independent
  grades. Registered in `a0b2d5ce`. See
  `d28rb-training.json`, `d28rb-frozen.json`,
  `d28rb-results.json`, `launch/d28rbfit.py`,
  `launch/d28rbentry.py`, `launch/d28rbcell.sh`,
  `launch/d28rbgrid.py`, `launch/d28rbscore.py`
  and `launch/plot-charging-for-input-pricing.py`.
  2026-12-30 Pacific.

## Before repeating on training tune

* Freeze the half charge as primary. Repeat with
  the learned surcharge as a separate comparison.
  Use the standard training tune, excluding its
  requests from practice and fitting. Confirm that
  parents are disjoint. Train on all remaining
  practice with the same 20k procedure. Check
  agreement with the earlier fit before comparing
  deployments at 10k and 50k. Also try full 100k
  practice at the current 175k short deployment
  limit to see whether the effect persists at
  greater depth. Keep the combined solver fixed.
* Expect more solves at 10k, especially on 4+.
  The differences at longer limits may vanish.
  Rotate fresh processes for estimates of median
  CPU and elapsed, pairing practice within each
  comparison. Check repeat agreement, actual read
  frequency, stopping decisions and grades. Give
  paired intervals by parent. Report same-cap
  costs here. Use a new comparison by both clocks
  on dev if warranted.
* For either the short practice at 10k or the full
  practice at 175k, proceed to a frozen comparison
  on reused dev for a positive solve change and
  no 4+ loss at that setting. Prefer the half charge
  if both rules pass a given test. Do not select
  on the intermediate 50k check. Dev comparisons
  must give the cheaper method extra search where
  possible and pay for all learning and grading.
  No dev or test here. Prefix `d28rc`.
  2026-12-30 Pacific.

## Only the learned surcharge qualifies on training tune

![Two practice limits on training tune](../reports/learning-value-20261221/input-prices-on-training-tune.png)

**Check the surcharge with full practice on
reused dev.** At 175k it gained 0.69 points
[−0.67, +2.08] on tune. At 4+ the change
was +0.88 [0.00, 2.88]. The result is uncertain.
The median whole job cost 1.24% more CPU
and 0.79% more elapsed. The half charge lost
1.03 points [−2.39, 0.00] with unchanged 4+.

| Practice / search | Price | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| 20k / 10k | Ordinary | 71.13% | 55.75% | 17.18% | 100.00% | 100.00% |
| 20k / 10k | Half | 70.45% | 55.75% | 18.90% | 100.92% | 100.59% |
| 20k / 10k | Surcharge | 70.79% | 54.87% | 18.90% | 101.15% | 100.79% |
| 20k / 50k | Ordinary | 74.91% | 63.72% | 18.90% | 100.00% | 100.00% |
| 20k / 50k | Half | 74.57% | 64.60% | 19.24% | 99.25% | 99.59% |
| 20k / 50k | Surcharge | 74.91% | 63.72% | 18.90% | 100.72% | 100.09% |
| 100k / 175k | Ordinary | 77.32% | 69.03% | 17.87% | 100.00% | 100.00% |
| 100k / 175k | Half | 76.29% | 69.03% | 18.90% | 100.61% | 100.50% |
| 100k / 175k | Surcharge | 78.01% | 69.91% | 17.53% | 101.24% | 100.79% |

* The 10k gains did not repeat. Half charge changed
  overall solves by −0.69 [−2.45, +0.97]
  and the surcharge by −0.34 [−1.58, +0.72].
  At 50k the estimates were −0.34 [−1.60, +0.71]
  and 0.00 [−1.03, +1.02]. At 50k the surcharge
  saved 5.15% of deployment attempts, without
  buying a lower whole-job cost.
* Reproduced the earlier practice and model fits
  at both depths. Checked exclusion by parent,
  rate of input reads, price changes, stopping
  decisions, repeats, charges and independent
  grades. Times include verification and are
  relative to ordinary prices in each block.
  Registered in `52260fff`. See
  `d28rc-training.json`, `d28rc-frozen.json`,
  `d28rc-results.json`, `launch/d28rcgrid.py`,
  `launch/d28rcscore.py` and
  `launch/plot-input-prices-on-training-tune.py`.
  2026-12-30 Pacific.

## Before the frozen dev comparison of input charges

* On reused traced dev compare the learned
  action surcharge alone with the original prices
  at 100k practice and 175k deployment attempts.
  Keep the standard combined solver, ordinary
  selective verification on practice, and the same
  vocabulary, optimizer and decision features.
  Exclude dev from practice and fitting. Repeat
  fresh practice for each rotation. Charge the
  surcharge model for the separate fit that
  measures the frequency of reads.
* Use the ordinary run at the named limit as
  budget. Compare at the same attempt limit
  and the largest tested candidate limit that
  fits both whole-job CPU and elapsed medians.
  Also report what fits every rotation. Include
  practice, fit, deployment and grading. Rotate
  fresh processes with cached builds. Increase
  an affordable candidate in steps of 12.5k,
  doubling after twice the initial allowance,
  until it no longer fits the medians. If needed
  decrease by the same step and then halve below
  or at two steps until both checks pass or the minimum
  is reached. Use timings alone to freeze choices.
* Expect the training gain to shrink. Require
  a positive overall change with nonnegative
  4+ at affordable cost to recommend a choice
  for this budget. Include same-cap results,
  incorrect submissions, paired intervals by
  generating program, repetition checks, source
  separation and independent replay. No locked
  test, no further selection from dev outcomes.
  Prefix `d28rd`. 2026-12-30 Pacific.

## The surcharge ties the original learner on reused dev

![The measured deployment on traced dev](../reports/learning-value-20261221/paying-for-reads-on-traced-dev.png)

**Keep the original procedure.** With full practice
and the learned action surcharge, 150k attempts
fit every rotation of the original 175k budget.
Both solved **67.83%**. The change was 0.00
points [−0.84, +0.83]. At 4+ the change was
+0.33 [−0.72, +1.55]. Wrong answers fell
0.33 points [−1.35, +0.70]. This fails the
positive overall improvement criterion.

| Rule | Limit | Solve | 4+ | Wrong | Work | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 175k | 67.83% | 43.67% | 20.67% | 100.00% | 100.00% | 100.00% |
| Surcharge | 175k | 67.83% | 44.00% | 20.50% | 98.82% | 100.52% | 100.97% |
| Surcharge | 162.5k | 67.83% | 44.00% | 20.33% | 92.83% | 99.91% | 100.03% |
| Surcharge | 150k | 67.83% | 44.00% | 20.33% | 86.23% | 97.25% | 98.03% |

* Work compares total deployment attempts. CPU
  and elapsed compare medians of whole jobs with
  practice, fitting and verification charged.
  Reducing the allowance saved 2.75% CPU and
  1.97% elapsed at 150k relative to ordinary 175k.
  The 162.5k point missed the elapsed limit by
  0.03%. The tie is insensitive to that crossing.
  At the same 175k allowance the surcharge cost
  more on both clocks. The timing difference at
  150k therefore cannot be credited to learning
  the surcharge alone.
* Chose by cost before reading scores. Matched
  the original 175k decisions, checked source
  exclusion, practice, fitted prices, stopping,
  repeat agreement and independent grades. The
  locked test stayed closed. Registered in
  `88451146`. See `d28rd-training.json`,
  `d28rd-frozen.json`, `d28rd-results.json`,
  `launch/d28rdgrid.py`, `launch/d28rdscore.py`,
  `launch/d28rcgrid.py`, `launch/d28rcscore.py`,
  `launch/d28rbfit.py`, `launch/d28rbentry.py`
  and `launch/plot-paying-for-reads-on-traced-dev.py`.
  2026-12-30 Pacific.
