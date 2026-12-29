# Can a learner predict which of its representations to trust?

## Before choosing the policy that will search

The [compressed policy](traced-learning-a-basis.md#a-small-fitted-basis-nearly-ties-the-full-search-policy)
gave about the same solve rate as the full one
despite changing most prices. How much headroom
does this conceal? Choosing a policy before a
request enters search avoids a [restart](traced-another-policy.md)
and avoids [paying to compare two answers](traced-agreement-across-searches.md).
The chooser needs evidence that predicts **which**
search would work. Predicting that disagreement is
likely is easier.

* Use the already graded and audited 100k training
  exclusions from `d28bh`. Compare the full and
  per-request rank 32 fits on the same library.
  Nothing on tune, dev or test. Pair by source
  and check 4+ separately. Partition differences
  into abstentions, conflicting answers and
  changes in correctness. Report the oracle
  improvement over the stronger single fit and
  the fraction that requires replacing an
  apparent solution. Check if **input PCA**
  offers as much complementarity.
* First try to choose from the price vectors alone.
  Measure total variation between the policies, how
  well it predicts a change in correctness and
  how much of the oracle gain occurs above the
  median disagreement. Test a preference for
  lower entropy. Also test the opposite choice
  and a fixed preference for the small model on
  the highest quarter by total variation. Rank
  thresholds here use all **unlabelled** requests
  in the deployment, so this last rule is a
  batch diagnostic.
* A different way to estimate confidence uses the
  same request with less evidence. Recompute each
  policy after dropping each shown pair in turn.
  Prefer the policy whose action distribution
  changes less on average in total variation.
  Also try reversing this preference. Fall back
  to the dense policy on ties. No conditioning
  on actual search behaviour. Charge **neither**
  the second fit nor the chooser for this screen,
  which can only disqualify a method.
* Expect at least 1 point of headroom, and at
  least 60% AUC for disagreement predicting a
  change in correctness. Expect the stability
  rule to recover at least a quarter of the
  possible gain. Require a 0.50 point gain with
  a positive lower bound over the stronger policy
  and higher 4+ before charging it live. If
  headroom is under a point even with perfect
  routing, stop. Otherwise look for ways to learn
  about the differences without a second search.
  Prefix `d28bn` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
