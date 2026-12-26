# Can a learner practise what people ask for even when it cannot solve those questions?

## Before matching the distribution of requests, 2026-12-25 Pacific

**We know something about the problems we never solved.**
We can describe their inputs and goals. Those features are
missing from the labels earned by solving easy problems.
The many [accidental problems solved in search](traced-learning-from-discarded-work.md)
have a different bias. Can a learner recover more useful
training data from these two sources by remembering which
questions it was asked?

Adapt [entropy balancing](https://www.mit.edu/~jhainm/Paper/eb.pdf)
to an approximate match of features. As in [importance
resampling](https://arxiv.org/abs/2302.03169), we can
measure the target distribution without knowing the right
answers. These examples come only from the mining stream.
The method has access to **no** tune, dev or test features
during fitting. No assumption that conditioning on these
features actually removes selection bias.

1. Use the same corrected student, question summaries and
   [discarded work archive](traced-learning-from-discarded-work.md#linear-diagnostics).
   Let X contain the standardized features of candidate
   questions with at least one priced action. The initial
   distribution p gives each action occurrence the same
   weight, as for the existing learner. Let m be the mean
   of all supported mining requests, one vote per request.
   Find the vector t minimizing

   ```
   log sum_i p_i exp(X_i t) − m t + λ ||t||² / 2
   ```

   The new probability of each action occurrence for
   question i is proportional to exp(X_i t). This gives
   the least change in distribution for a penalty on
   residual mean mismatch. Try λ = 1 (primary) and 0.05.
   As a stress test set m using requests whose 10k
   search submitted nothing. Measure mismatch and effective
   sample size as fractions of the original. Check the
   gradient on synthetic data and the identity case.
2. First adjust only the verified labels. Also try adding
   weighted discarded goals at one quarter of verified
   action mass, holding real weights fixed. Use both the
   full reservoir and a cheaper prefix of four candidates
   per request. Always renormalize total mass and keep the
   original prior and feature scaling. Compare uniform,
   permuting weights, and (for discarded goals) permuting
   the weighted labels among questions. Predict a better
   match helps more with discarded goals. Try the same
   update schedule on the existing small neural learner
   only for promising variants.
3. Use the same linear solver and diagnostic of word loss
   on previously verified tune solutions. Keep it separate
   from solve rates. If any rule cuts mean discrepancy by
   25% with at least 20% effective action mass and a decrease
   on either loss (overall or 4+) relative to its own
   uniform source, run those rules at 10k and 50k on tune
   with their controls. Also try the primary all-request
   setting on each source if it clears the mismatch and
   effective mass checks, given the [limitations of word
   prediction](traced-choosing-questions.md#better-prediction-fails-to-explain-the-solve-rates).
   Keep lifts, caching, delayed execution and 10% ordinary
   joins. Count all collection, fitting, grading, CPU and
   elapsed costs, including a separate mining pass for
   discarded work. Compare cost at first use and with reuse.
4. To advance require a point at a cap with positive 4+
   and no more than half a point lost at the other, or
   10% less solver CPU with no loss. Require a gain over
   the simpler uniform and scrambled alternatives. Give
   the cheaper comparator 25%, 50%, 100% more attempts,
   then double until CPU and elapsed time are both covered.
   No dev proposal without independent refits on excluded
   source groups with a positive paired 95% lower bound
   and better 4+ at covered cost. Keep the locked test closed.

Evidence under `checkpoints/learning-value-20261221/` in
the main checkout.

## Matching the requests is easy, 2026-12-25 Pacific

**Only the large store of discarded work shows a consistent
diagnostic gain from matching all requests.** Its mean mismatch
falls by 82.48% while preserving 81.31% effective action mass.
With the weaker regularizer the discrepancy falls 96.38% at
61.34% effective mass. The change in prediction loss is small
either way. Correcting the distribution of the verified
examples alone reduces the mismatch by 81.08% but makes mean
word loss 0.18% higher.

| Source | Mean to match | Penalty | Reduction in discrepancy | Effective mass | Word loss | 4+ word loss |
|---|---|---:|---:|---:|---:|---:|
| Verified | All | 1 | 81.08% | 97.76% | +0.18% | +0.11% |
| Verified | All | 0.05 | 95.76% | 95.03% | +0.08% | −0.35% |
| Verified | No submission | 1 | 73.78% | 56.13% | +2.67% | +2.62% |
| Small store | All | 1 | 78.67% | 90.38% | +0.12% | +0.57% |
| Small store | All | 0.05 | 95.20% | 73.65% | +0.08% | +0.31% |
| Small store | No submission | 1 | 69.81% | 59.19% | +0.12% | +0.03% |
| Full store | All | 1 | 82.48% | 81.31% | −0.25% | −0.32% |
| Full store | All | 0.05 | 96.38% | 61.34% | −0.09% | −0.32% |
| Full store | No submission | 1 | 72.44% | 59.36% | +0.12% | −0.13% |

Loss changes compare to uniform weights **within** each
source using the rounded prices. The target for measuring
loss is the corrected student's own correct tune programs.
The original uniform fits reproduce to numerical tolerance.
We checked the gradient, the no-shift case and the response
to a known shift on synthetic examples. The largest absolute
gradient at a learned optimum is below 0.000001. Effective
mass is the inverse mean squared importance ratio over
action occurrences. Discrepancy measures Euclidean distance
between standardized feature means.

Test all full-store rules in search. For the small store use
the primary setting only. For verified labels keep both
all-request fits. Include uniform, scrambled weight, and
permuted synthetic label controls. See
`launch/{dbdata.py,dbfit.py,db-linear.sh,hvdiag.py}`,
`db-weights.npz`, `db-lin-fit.json`, `db-compare.log` and
`db-proxy.json`. These diagnostics used separate cores
alongside other work and do not establish the price of
training.

## Weighting the discarded examples fails the control

**Stop the distribution matching experiment.** Uniform
discarded examples and randomly assigned weights each do
as well as or better than matching request statistics.
At 50k some models spend less execution work, including
those trained with shuffled labels. The earlier
[excluded-source result](traced-learning-from-discarded-work.md#rebuilding-on-excluded-sources)
already tested the case for ordinary augmentation.
There is no reason here to add a matching step to that
learner or to a neural one.

| Supervision | Weighting | 10k | 50k | Executions at 50k | Solver CPU at 50k |
|---|---|---:|---:|---:|---:|
| Original | Uniform | 71.48% | 73.88% | base | base |
| Original | Light | 70.79% | 73.20% | −0.6% | −4.3% |
| Small store | Uniform | 71.13% | 74.57% | −6.4% | −9.5% |
| Small store | Light | 70.79% | 73.88% | −6.3% | −12.7% |
| Full store | Uniform | 71.82% | 74.57% | −9.6% | −14.7% |
| Full store | Light | 71.13% | 74.57% | −8.8% | −9.0% |
| Full store | Light, shuffled | 71.82% | 74.91% | −10.6% | −13.6% |
| Full store | Strong | 71.48% | 74.57% | −8.2% | −12.8% |
| Full store | Strong, shuffled | 72.16% | 74.91% | −10.7% | −12.2% |
| Full store | Uniform, permuted labels | 70.79% | 74.23% | −9.6% | −9.7% |

Light and strong use penalties 1 and 0.05. Targeting
requests with no submission reaches 71.82% and 74.23%
on the full store, versus 71.82% and 74.91% with those
weights shuffled. These are single deployment clocks
before charging the extra data and training. Even replay
of the unchanged fit with identical programs, grades,
executions and attempts measured 5.1% less solver CPU
at 50k. Independent grading agrees throughout. See
`launch/matching-dbt.sh`, `dbt{10,50}-proof.json` and
`audit-dbt{10,50}.json`.
