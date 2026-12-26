# When should the learner distrust its own prediction?

## Before testing unfamiliar questions, 2026-12-25 Pacific

The [prediction diagnostic](traced-learning-without-requests.md#does-backward-search-teach-a-better-forward-policy)
found that training with backward steps raised geometric likelihood
of actions in a common held-out solution set by 6.02% relative
to forward training. The source-paired interval spans −3.31% to
+19.30%, even though top-8 recall differs by just −0.34 points.
Check whether rare extreme predictions dominate likelihood, and
whether spending less attention on a learned score when it is
least reliable can improve search.

[Online nonlinear ridge regression](https://proceedings.mlr.press/v98/gaillard19a.html)
includes the current input in the normal matrix before predicting.
Try this in the [streaming estimator](traced-stream-statistics.md).
With standardized question features x, regularized covariance A
and total action mass N, the ordinary conditional logit shift is
xW. Adding the contribution of one unlabeled action at x to A
would change it to xW / (1 + h), where h = x A⁻¹ xᵀ / N.
Hold centering, scale, priors, action frequencies and effective
sample size fixed. Apply the adjustment separately to each request.
No updates between evaluation requests. This adapts a prediction
rule, with no assumption that a regret bound transfers to search.

* Begin with the ungraded order-0 model with self-generated
  backward steps. Recover A from its own submitted paths. Check
  whether the highest-leverage decile has higher loss and more
  concentrated predictions than the rest on the same independent
  teacher paths as the previous diagnostic. Evaluate a unit
  update and weights 4 and 16. Compare to globally scaling by
  the average shrinkage on the training features, to replacing
  A by a diagonal matrix, and to a direct limit on the largest
  increase in log odds, using factors of 16 or 64. Keep prices
  normalized, the model's own vocabulary, and ordinary rounding.
  Use shown pairs only for features. No fitting to tune.
* First use action prediction, then run on tune at 10k and 50k.
  Use lazy evaluation, caching, lifted vocabulary and 10% learned
  joins. Expect the largest change on difficult questions and
  at short budgets. If the loss changes only on outliers and
  action rankings rarely change, do not infer better search from
  a smaller loss. Require a point gain with positive 4+ at one
  budget and no more than half a point lost at the other, or 10%
  less solver CPU at equal or higher accuracy. Require a gain
  over a global adjustment to credit the adaptation.
* For a promising variant confirm on other orders and held-out
  training groups before consideration for dev. Use source-paired
  intervals, independent grading and rotate close timings. Charge
  construction, storage, inference and search. Increase a cheaper
  cap by 25%, 50%, 100% then double to cover total CPU and monotonic
  elapsed. Compare the first covered budget. Leave test closed.

Evidence under `checkpoints/learning-value-20261221/` in the main
checkout.

## Confidence and coverage on common solutions

**Order 0, before running the solver.** The replay matched
training paths and reconstructed the original center, scale
and base weight columns. Among the prior teacher's verified
tune solutions, the highest 10% by leverage had *higher*
top-8 recall, 76.19% vs 68.10%. The mean probability of
the top predicted action was 69.97% there, vs 34.40%
elsewhere. This group contributed only 6.35% of total
negative log likelihood, and had 5.22% geometric probability
per action vs 3.79% elsewhere. The prediction that the most
unfamiliar questions would be the main source of loss was
wrong on these paths.

| Adjustment | Change in geometric likelihood | Top-8 recall |
|---|---:|---:|
| Original | reference | 68.67% |
| One unlabeled observation | +1.65% | 68.50% |
| Weight 4 | +5.33% | 68.00% |
| Weight 16 | +7.75% | 67.33% |
| Same average shrinkage as weight 16 | +6.04% | 66.67% |
| Diagonal estimate at weight 4 | +7.15% | 68.17% |
| Limit the largest multiplier to 64 | +14.95% | 67.17% |

All likelihoods use the same normalization over base actions.
The multiplier limit scales the entire logit shift until its
largest increase is at most log(64), before normalization.
The solver uses its usual complete vocabulary. See
`launch/levfit.py`, `lv.npz`, `lv-fit.log` and `lv.json`.
The covariance file is written before the evaluation paths
are opened.

## More likely actions do not reliably solve more tasks

**Stop before a larger comparison.** At 10k the weakest
adjustment gains 0.69 points. Its global counterpart has
the same accuracy. At 50k all adjustments either tie or
lose. The multiplier limit that increased geometric action
likelihood by 14.95% costs 0.69 points overall and 2.65
points at 4+ at the longer budget.

| Adjustment | Tune 10k | 4+ | Tune 50k | 4+ |
|---|---:|---:|---:|---:|
| Original | 68.38% | 53.98% | 72.51% | 64.60% |
| One observation | 69.07% | 55.75% | 72.51% | 64.60% |
| Matched global reduction | 69.07% | 55.75% | 72.51% | 64.60% |
| Weight 4 | 68.38% | 54.87% | 71.82% | 62.83% |
| Diagonal, weight 4 | 68.73% | 55.75% | 72.16% | 62.83% |
| Weight 16 | 67.35% | 53.10% | 71.82% | 62.83% |
| Limit of 64 | 68.73% | 53.98% | 71.82% | 61.95% |

No adjustment meets the CPU or accuracy threshold.
Disabling the change reproduces all programs and attempts.
All independent grades agree. See
`launch/{levrun.py,uncertainty-lvt.sh}`,
`lvt{10,50}-proof.json` and `audit-lvt{10,50}.json`.
