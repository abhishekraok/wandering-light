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
