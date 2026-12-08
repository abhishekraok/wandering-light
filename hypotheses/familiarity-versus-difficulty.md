# Can a solver distinguish unfamiliar tasks from familiar hard ones?

**Conclusion.** An exact solved-program cache predicts reuse on familiar behaviours. Its misses leave inability and unfamiliarity unresolved. The original distance head learned distance and did not measure epistemic confidence.

On the 300-task v4 cohort, a task counted as familiar if a previously found program fit its shown examples. Familiar tasks passed held-out on 105/109 (96.3%) and unfamiliar ones on 12/191 (6.3%), against 39.0% overall, for 94.7% classification accuracy. A different task order gave 96.3%, 6.2% and 94.7%. The different-behaviour-only control added zero solves. Later witness-rank analysis used authored lengths and action-score deficits, so it served as a diagnostic. Later learned ridge probes predicted their value head's misses in synthetic rollouts, but the value head's own confidence performed at least as well on those rows. Independent benefit from a learned familiarity head remains unestablished.

Sources [separate-familiarity-value-head (#46)](https://github.com/abhishekraok/wandering-light/issues/46) · [cache precision and mechanism](https://github.com/abhishekraok/wandering-light/issues/46#issuecomment-5748212452) · [cache evidence](../reports/solved-program-cache-20260919/) · [later coverage probes](../reports/novelty-reduction-20260924/).
