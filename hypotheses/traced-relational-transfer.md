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

## What survives a renaming?

**Most of the improvement in solve rate survives. The first
anonymous representations cost more than predicted.**
Keep the same ungraded solutions and discovered functions
for the learned variants. Only change the final estimator.
The original stream that supplied these training paths still
used the standard features and the standard starting table.

| Encoder | 10k | 50k | 4+ at 50k | CPU s at 50k | 20 ms |
|---|---:|---:|---:|---:|---:|
| Fixed costs, original language | 60.48% | 66.67% | 49.56% | 9.83 | 60.48% |
| Global frequency | 65.98% | 69.42% | 55.75% | 9.07 | 64.26% |
| Standard features | 69.07% | 72.16% | 61.06% | 7.32 | 69.07% |
| Shape only | 69.07% | 70.79% | 57.52% | 8.69 | 67.35% |
| Sets | 69.42% | 71.82% | 59.29% | 8.46 | 67.70% |
| Sets and endpoints | 68.04% | 71.82% | 59.29% | 8.30 | 67.70% |
| Also adjacency and position | 68.38% | 72.16% | 60.18% | 8.17 | 67.35% |
| Also total order | 69.42% | 72.51% | 62.83% | 7.49 | 68.04% |
| Standard and anonymous | 69.76% | 72.51% | 61.95% | 7.08 | 69.42% |

Shape, sets and position passed a consistent renaming check
on 100% of training inputs outside tune. Position matches the
full solve improvement at 50k but costs about 12% more CPU.
Sets retain over 90% of the improvement at both caps.
Allowing only order beyond equality reduces the CPU gap to
about 2%, with the advantage on 20 ms still going to the
standard features. The combined representation costs the
time for both encoders. No clear gain. All grades agree.
See `launch/{name-free.sh,rel.py}`, `ra-*.json`,
`ra-consistency.log`, `ra-*.npz` and `audit-ra.json` in
the experiment directory.

### Simpler encoders and an independent check

First test penalties 4 and 64 as well as the default 16 on
the sets and position representations. Compare a minimal
total-order variant, adding only monotonicity, extremum
agreement and order to sets. A simpler encoder can also use
statistics of how the input and output alphabets repeat
*across* examples. Test shared and novel fractions and
invariance of the intersection, union and size. Check
the order encoders with strictly increasing changes of
coordinates. Repeat control timings. Keep a fully anonymous
variant for a comparison even if it only meets the accuracy
criterion. Prefer the cheapest one within a point of the
standard model at 50k and 10k. Try to replace the standard
representation with a simpler one if closer to the time
target. Confirm on the held-out groups and KodCode transfer,
retaining the original 70% of improvement and 10% cost
criterion. Use only shown inputs and outputs. No adjustment
on dev.
