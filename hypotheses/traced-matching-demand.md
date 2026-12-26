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
