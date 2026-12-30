# Can a learner restrict a prediction without ruling out a past use?

## Before adding a condition to each action

A search solution can justify a call **somewhere
in a program** for the observed request. A
learner might put substantial probability on the
same call in a context where it has never been
useful. Teach a cheap condition for this mistake.
Previous work [grew features from the predictor](traced-learning-from-activations.md)
and [looked for failures of execution](traced-learning-domains.md).
Here the condition is about when to suggest
a computation. It makes no claim about validity.

[Rule ensembles](https://arxiv.org/abs/0811.1679)
combine simple conditions with a linear model.
Borrow the idea of adding a condition for an
unexplained part of the data, and keeping its
inputs fixed, from [cascade correlation](https://proceedings.neurips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html).
Try the following constraint on the update.

* Start from the 100k verified searches, retained
  library and PCG logits of the [earlier comparison](traced-learning-from-plausibility.md).
  For each action find the smallest and largest
  values of every request feature on all its uses.
  A feature strictly outside this range defines a
  possible exclusion, one per side. The learner
  may apply just one exclusion per action. Leave
  actions with no evidence unchanged.
* With m actions in a solution and predicted
  probability p, sum m p over the examples covered
  by the exclusion. Choose the largest sum for
  each action. On a match, halve its unnormalized
  probability. Renormalize the whole distribution.
  Check that no occurrence observed during fitting
  takes this penalty. A condition can still exclude
  future uses, especially for rare actions.
* Compare quartering, multiplying by 1/√2,
  choosing by the number of covered requests
  and choosing a random exclusion with positive
  expected mass. Also give each action the same
  average multiplicative discount across requests,
  weighted by its predicted mass in training.
  As a stricter test halve only where the
  covered mass exceeds log twice the feature
  width. Interpret this threshold as a heuristic
  since the probabilities and selection use the
  same observations.
* Score fresh source groups in the training
  exclusions using the fixed search solutions
  rewritten in each training vocabulary. Compare
  predicted mass at the excluded calls to observed
  use, by training frequency as well. Measure
  change in action log loss and rounded price,
  with paired intervals resampling generating
  sources. Predict at least 0.50% lower loss and
  at least twice as much forecast as observed
  mass under the primary rule. Take a rule to
  live search on tune if it reduces loss by 0.50%
  overall and on 4+, beats the random and
  unconditional discounts and does not raise
  average price. Prefer halving, then the stricter
  rule, then the smaller penalty. Require live
  improvement with all costs before dev.
  No dev or locked test. Seed 894203,
  prefix `d28jg`. 2026-12-29 Pacific.

## A perfect record on past uses is weak evidence

![Protecting every training use](../reports/learning-value-20261221/protecting-past-uses.png)

**The primary penalty makes prediction worse.**
It raised held-out action loss by 0.26% [−0.06%,
0.58%] and the rounded price by 0.53% [0.19%,
0.89%]. The strictly protected contexts in
practice still left 24.53% of new uses exposed
to the penalty against 29.32% of predicted
mass. No variant qualifies for search.

| Penalty | Change in loss | At 4+ | Change in price |
|---|---:|---:|---:|
| Halve | +0.26% | +0.47% | +0.53% |
| Quarter | +2.36% | +2.71% | +2.82% |
| Half the log penalty | −0.15% | −0.03% | −0.01% |
| Require stronger evidence | −0.03% | −0.04% | −0.04% |
| Cover most requests | +0.20% | +0.79% | +0.28% |
| Random eligible | +0.30% | +0.51% | +0.38% |
| Unconditional | −0.06% | +0.08% | +0.01% |

* For rare actions (positive frequency below 5)
  the chosen exclusion covered 70.76% of
  predicted mass and 65.82% of actual uses
  within that band. For the intermediate band
  these were 35.74% and 29.69%, and at 20
  or more, 9.08% and 7.65%. Stronger evidence
  distinguished 0.46% of predicted mass from
  0.17% of observed use overall. Very little
  mass qualified.
* Reproduced base prices, checked that all
  the trained exclusions protected every
  positive use, and verified the constant
  control's discounted mass. Paired 95%
  intervals by generating source. Registration
  `f1ca68f2`. See `d28jg-results.json`,
  `d28jg-fit.json`, `launch/d28jgfit.py`
  and `d28jg.log` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Before averaging the possible conditions

A feature can look decisive by chance when
many competing restrictions all fit a small
history. Keep the uncertainty about which
condition to impose. The [size principle](https://tallinzen.net/media/readings/tenenbaum_griffiths_2001.pdf)
rewards a more restrictive explanation when
it remains consistent with more observations.
Use it relative to an existing predictor.

For each action a, approximate the distribution
of requests given a by weighting each request by
its solution length times the probability
of a, normalized across requests. A hypothesis
multiplies that density inside a region by r
and then renormalizes it. If the region has
mass q, write Z = 1 − (1 − r) q. With k of n
occurrences in that region, the likelihood
ratio for the hypothesis is rᵏ / Zⁿ. With
r = 0 only regions with zero uses survive.
Average the density ratios over hypotheses
weighted by their posterior probability. Then
adjust each action's predicted probability by
its own ratio and normalize across actions.
This approximates independent observations
and reuses the fitted training probabilities.
It is a scoring rule, with no calibrated
posterior claim.

* Use the same data, reconstructions and
  outcomes. Split each standardized feature
  at empirical deciles, below and above
  each observed cut (strict). Use distinct
  nonempty proper binary masks, with identical
  training masks represented by their first
  condition. Give no adjustment half the
  prior mass. Spread the rest evenly. Leave
  unseen actions alone.
* Primary r = 0. Compare r = 1/4, averaging
  both, equal weight on all consistent rules
  without the size reward, and only the most
  probable hypothesis. Also try training
  occurrence weights divided by their count
  within each request (one vote per use of
  the action per solution), and a background
  distribution using length alone. Check the
  mean density ratios, training coverage and
  against direct summation on selected cells.
* Expect 0.50% lower loss and an advantage
  over [one hard choice](#a-perfect-record-on-past-uses-is-weak-evidence).
  Take the primary, else the soft or mixed
  penalty in that order, to tune if at least
  0.50% better on action loss overall, better
  at 4+, no increase in rounded price and
  lower loss than the equal-weight control.
  Pooled estimates on training exclusions
  with 95% intervals by generating source.
  No dev or locked test. Prefix `d28jh`.
  2026-12-29 Pacific.

## Averaging the rules recovers a small improvement

![Averaging rules](../reports/learning-value-20261221/averaging-conditions.png)

**The size evidence matters.** The main estimate
reduced action loss by 0.20% [0.15%, 0.25%]
against 0.03% with equal weight for all consistent
conditions. Rounded prices fell by 0.24%
[0.13%, 0.35%]. This misses the 0.50% loss target.
The estimate left 78.80% of the posterior mass
on making no adjustment, weighted by training
occurrences and then averaged across folds.

| Condition model | Loss change | At 4+ | Price change |
|---|---:|---:|---:|
| Consistent | −0.20% | −0.17% | −0.24% |
| Allow some uses | −0.07% | −0.05% | −0.14% |
| Mix both | −0.15% | −0.12% | −0.23% |
| One vote per solution | −0.20% | −0.16% | −0.26% |
| Ignore the size reward | −0.03% | −0.03% | −0.07% |
| Most probable | ∞ | −0.07% | +0.07% |
| Use length alone for background | +7.22% | +9.27% | +6.07% |

* Taking only the highest posterior placed
  zero probability on 0.07% of actual held-out
  uses. Its log loss is infinite. In the
  intermediate event file numerical logits
  use a positive floor of 10⁻³⁰⁰ to compute
  capped prices. Ignore the resulting finite
  loss for that rule. The initial summary
  carried the infinity into 4+ as well.
  Rescored the saved events and verified
  directly by fitting again. The zeroes occur
  only on shorter programs. Use the corrected
  `d28jh-split.json` for the table.
* Checked the density normalization, agreement
  with direct summation on selected cases and
  exact reproduction of the previous reference
  rows. The main rules changed 10.62% of
  rounded entries, averaging across folds.
  No live search. Registration `da5bb62c`.
  See `d28jh-fit.json`, `d28jh-results.json`,
  `launch/d28jhfit.py`, `d28jh.log`,
  `launch/d28jhscore.py`, `launch/d28jhproof.py`
  and `d28jh-check.json`.
  2026-12-29 Pacific.

## Before teaching several conditions in succession

If an action is used only for some problems,
then **after** explaining one restriction, a
different one may matter. An apparent second
restriction might also repeat the first.
Update the distribution of requests given
the action as each rule is learned.

* Use the same data and the average over
  consistent conditions. After multiplying
  the predicted request density by that
  correction, recompute the mass inside
  every suggested exclusion. Use this
  distribution for the next correction.
  Accumulate the log adjustments. Normalize
  across actions for prediction only.
  These iterations reuse the same evidence,
  so regard this as fitting in stages.
* Primary depth four. Also check two,
  eight and sixteen steps. Distinguish
  amplification from new learning by
  repeating the first update unchanged,
  both directly and with a scale fit on
  training rows to match the size of each
  cumulative correction. Match squared
  log changes under the original predicted
  mass. Also compare ignoring the size
  evidence after the first step.
* Check that each density stays normalized,
  the probability density at every observed
  occurrence never drops, and the initial
  step matches the earlier experiment.
  Compare the same action losses, rounded
  prices and paired intervals. Expect a
  0.50% reduction overall, a reduction at
  4+ and no price increase. Advance to tune
  for this result, preferring four then two
  then eight. Require a lower loss than
  both fixed repetitions to credit updating
  the distribution. A simple repetition
  passing the same thresholds gets priority
  if it ties or beats updating.
  No dev or locked test. Prefix `d28ji`.
  2026-12-29 Pacific.

## Four steps help a little and too many hurt

![Successive conditions](../reports/learning-value-20261221/successive-conditions.png)

**Keep the original fit.** Updating the request
density reduced action loss after four steps by
0.37% [0.24%, 0.50%] overall and 0.26% [0.04%,
0.50%] at 4+. The price fell 0.26%. Simply
rescaling the first condition recovered most
of the gain. No live trial.

| Change in action loss | Two steps | Four | Eight | Sixteen |
|---|---:|---:|---:|---:|
| Update after each step | −0.28% | −0.37% | −0.33% | +0.21% |
| Repeat unchanged | −0.30% | −0.31% | +0.29% | +4.80% |
| Match the size of the change | −0.25% | −0.32% | −0.31% | +0.13% |
| Ignore size evidence after first step | −0.22% | −0.25% | −0.26% | −0.04% |

* Even as the density for every observed
  occurrence stayed at or above the previous
  value, new requests could get worse.
  Changing prices more often also held no
  guarantee. The updated rule changed 35.95%
  of entries at four steps and 63.03% after
  sixteen.
* Verified density normalization, size
  matching and reproduction of the first
  step. Registration `3bfbc0b2`. See
  `d28ji-fit.json`, `d28ji-results.json`,
  `launch/d28jifit.py` and `d28ji.log`.
  2026-12-29 Pacific.
