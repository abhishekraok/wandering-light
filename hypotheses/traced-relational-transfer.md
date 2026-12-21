# Can the search policy learn from relations alone?

## Prediction, 2026-12-21 Pacific

**Predict the next operations from how symbols recur.** Ignore
the identities, numerical values and meanings of all the atoms.
A consistent bijection on atoms should leave the policy's
prediction unchanged. This tests the dependence of
[ungraded search](traced-stream-learning.md) on features tied to
a particular language. Keep the executor and the actual examples
unchanged. The executor still knows the language.

[The relational bottleneck](https://arxiv.org/abs/2309.06629)
motivates separating relationships from object attributes.
Here a small fixed set of statistics feeds the same trained
linear classifier. This is a cheaper alternative to
[executing learned questions](traced-learned-probes.md).

1. Treat an example as trees with opaque leaves. Try structure
   (arity, depth and size), equality (overlap and multiplicity),
   and relative position (alignment and shared local order).
   Start with sizes, distinctness and overlaps, then include
   end points, sequence adjacency and within-column variation
   over examples. Aggregate by mean, dispersion and extrema.
   Include a control with only shape and no leaf relations.
   Test invariance under atom renaming directly. No feature
   named for an operation or a special constant. For a separate
   check, allow comparisons in a total order or add a block of
   relational statistics to the existing features.
2. Fit on the same ungraded submissions and compare to the
   regular policy, global frequencies and fixed search. Keep
   the ungraded functions and regularization 16. Use the
   50k and 10k tune budgets first, then 20 ms including all
   feature and prediction cost. If the representation is much
   weaker try regularization 4 or 64 or halve the scale of
   an added block. If the effect is competitive check the
   pooled excluded groups, then training only on KodCode.
   Train the library and estimator anew in each fold.
3. Predict that dropping the semantics retains at least 70%
   of the improvement over fixed at 10k and 50k on tune,
   positive on 4+ steps, with no more than 10% additional
   cost over the ordinary learner. Require the same fraction
   on held-out groups and positive transfer to other sources.
   Count it as a replacement only if within one point on
   both budgets and 20 ms. Only a separate registration may
   test dev. If it survives, try the whole system with equal
   initial prices, the same stream updates and no labelled
   teacher. Replay answers independently. Evidence under
   `checkpoints/traced-open-20261220/` in the main checkout.
