# Does tracking the same input across examples help a solver learn?

## Before changing the order of aggregation

Suppose some argument equals the desired
output on every example. That argument could
be the same one throughout, or a different
one on every row. The [current policy](../experiments/traced_fragments/policy.py)
gives the same evidence for equality in
both cases. Does preserving these roles help
a learner choose an operation?

[Hartford et al.](https://proceedings.mlr.press/v80/hartford18a.html)
consider arrays whose rows and columns can
be permuted separately. Here a row is a shown
example, a column is an argument and a cell
describes an argument together with its target.
Pooling rows and columns in different orders
uses the same observations and the same
number of model weights. This differs from
[predicting which input to read](traced-learning-input-dependencies.md)
and [breaking the correspondence between
examples and outputs](traced-pairing-evidence.md).

* First compute the mean and standard deviation
  across examples for each argument. Summarize
  each by mean and maximum over arguments.
  Contrast with the original order, first
  summarizing arguments separately on each
  example. Retain the ordinary output features
  and use the original implementation for
  unary or irregular inputs. Compare a halfway
  average, changing just the means or just
  the spreads, and a control shuffling argument
  identities independently per row before
  pooling across rows. Check invariance to
  swapping whole columns and to swapping rows
  for the aligned methods. Check unary parity.
* Keep the ordinary 100k verified practice and
  assignments from [the pooled comparison](traced-first-prices.md#favoring-even-demand-across-searches-did-not-help).
  Train the same PCG model with penalty 16.
  Change only search prices. Keep the early
  exit predictor on the original features and
  hold learned functions fixed. Report held-out
  solves at 100k and 200k including indexed,
  affine and joins, averaged within requests,
  and separately for multiple inputs, unary
  requests and 4+. Check prices, original
  control, attempts, source membership, early
  decisions and grades separately.
* Expect column alignment to help multiple
  inputs. Require a gain of one point there
  and half a point overall with positive
  lower 95% paired bounds over both original
  and shuffled, higher 4+ solves, at most
  half a point more wrong and at most 5%
  more VM executions before paying for live
  deployment. Treat the partial changes as
  diagnostics. No dev or locked test.
  Prefix `d28oc`. 2026-12-30 Pacific.

## Preserving roles changes the single input solves

![How costs learned from one shape transfer to another](../reports/learning-value-20261221/tracking-the-same-argument.png)

**No improvement on the requests whose inputs
we tracked.** Multi-input solves stayed at
76.73%, a difference of 0.00 points [−0.74,
+0.73]. Overall solves fell 0.32 [−0.88,
+0.23] and 4+ fell 1.33 [−2.46, −0.28].
Keep the original pooling order.

| Aggregation | Solved | Multi-input | Single input | 4+ solved | Wrong |
|---|---:|---:|---:|---:|---:|
| Arguments first | 76.94% | 76.73% | 77.30% | 63.97% | 18.14% |
| Keep argument roles | 76.62% | 76.73% | 76.43% | 62.64% | 18.29% |
| Shuffle each row | 76.40% | 76.77% | 75.77% | 62.92% | 18.46% |
| Only change means | 76.62% | 76.61% | 76.63% | 63.13% | 18.41% |
| Only change spreads | 76.52% | 76.69% | 76.23% | 62.64% | 18.46% |
| Average both orders | 76.77% | 76.77% | 76.76% | 63.55% | 18.29% |

* Multi-input examples account for 63.42% of
  requests. Keeping their alignment led the
  shuffle by 0.22 points [−0.35, +0.79]
  overall and trailed it by 0.04 [−0.87,
  +0.81] on the intended subset. It cost
  1.59% more attempts and 0.64% fewer
  executions than the original.
* The change on single-input tasks was
  −0.87 points [−1.74, −0.07] despite
  identical features for the original
  question. Changing the multi-input
  representation can affect shared
  normalization and fitted weights.
  [Indexed subquestions](../experiments/traced_fragments/indexed.py)
  can also introduce extra arguments.
  Neither mechanism has been isolated yet.
* Reproduced the original fit and deployment.
  Verified the reduction, permutation
  invariants, prices, attempts, early decisions
  and grades. Paired 95% intervals over sources,
  averaging 100k and 200k. No timing or dev.
  Registration `26e7a50c`. In
  `checkpoints/learning-value-20261221/` see
  `d28oc-results.json`, `d28oc.log`,
  `d28oc-cells.log`, `launch/d28ocgrid.py`,
  `launch/d28ocentry.py`, `launch/d28occell.sh`.
  2026-12-30 Pacific.

## Before separating shared training from changes in subquestions

Why did a change in representing some
examples affect a different group of tasks?
Could we instead control how much the search
policy shares across groups?

* First use both preceding fits. On each
  call to the policy choose the original
  or alternative fit by the arity of that
  **call**, including subproblems. Swap just
  the single-input calls or just the others.
  Reproduce both original endpoints. Average
  the marginal contribution of changing each
  over both orders of replacement. Report it
  separately on single-input requests. Their
  own representation never changed, so a
  difference on their single-input calls
  implicates fitting including normalization.
* Now keep the original features, scale,
  centering, priors, actions and stopping
  rule. Let the policy share half or none
  of its similarity across requests of
  different arity groups. Use a positive
  sign for multiple inputs, negative for
  single. For sharing fraction r, concatenate
  the original standardized row times
  sqrt((1+r)/2) and the signed row times
  sqrt((1−r)/2). Inner products within
  group are unchanged. At zero use separate
  PCG fits with the same original scaling,
  prior and penalty. At deployment collapse
  to a coefficient matrix for each sign.
  This is a normalized version of
  [feature augmentation for domain adaptation](https://aclanthology.org/P07-1033/).
  Contrast each to a split by hashing shown
  examples with the same expected training
  proportions.
* Use the same sources, verified practice,
  100k and 200k deployments and checks. Pair
  effects within generating source across
  limits. Expect most of the single-input
  effect to come from changing its own policy
  via training, and expect partial sharing to
  outperform both extremes. Take it to timing
  if it gains half a point overall with
  positive lower 95% bounds versus full and
  random sharing, gains at 4+, costs at most
  half a point more wrong and at most 5%
  extra executions. Prefix `d28of`. No
  dev or locked test. 2026-12-30 Pacific.

## Changing shared training explains the single input loss

![Attribution by switching policies on selected calls](../reports/learning-value-20261221/separating-the-influence-of-training.png)

**Keep sharing across tasks.** On single-input
requests the full −0.87 percentage point change
[−1.74, −0.07] came from changing the policy
for single-input calls. Those calls have
identical features before normalization.
Changing the policy for all other calls
contributed 0.00 points [0.00, 0.00].
This identifies an effect through shared
training including normalization. It does
not distinguish normalization from weights.

| Policy | Solved | Multi-input | Single input | 4+ solved | Wrong |
|---|---:|---:|---:|---:|---:|
| Original | 76.94% | 76.73% | 77.30% | 63.97% | 18.14% |
| Keep argument roles | 76.62% | 76.73% | 76.43% | 62.64% | 18.29% |
| Switch only single-input calls | 76.62% | 76.73% | 76.43% | 63.20% | 18.31% |
| Switch only other calls | 76.94% | 76.73% | 77.30% | 63.41% | 18.12% |
| Half sharing | 76.91% | 77.00% | 76.76% | 63.55% | 18.17% |
| Separate fits | 76.69% | 76.92% | 76.30% | 62.85% | 18.27% |
| Half sharing by hash | 76.33% | 76.31% | 76.36% | 61.87% | 18.68% |
| Separate by hash | 76.25% | 76.34% | 76.10% | 62.08% | 18.58% |

* The loss at 4+ also involved the other
  calls. Switching those alone lost 0.56
  points [−1.48, +0.29]. Attribution above
  averages both orders of switching the fits.
* With the original features, partial sharing
  beat the same degree of random partitioning
  by 0.58 points [−0.12, +1.31] but trailed
  full sharing by 0.02 [−0.59, +0.53], with
  1.12% more executions. Differences computed
  before rounding. Neither variant earned
  a timing run.
* Paired 95% intervals over generating sources
  averaging 100k and 200k. Reproduced both
  prior policies, checked the partial model's
  algebra, prices and decisions, and replayed
  grades independently. No dev or locked test.
  Registration `3d0c793f`. In
  `checkpoints/learning-value-20261221/` see
  `d28of-results.json`, `d28of.log`,
  `d28of-cells.log`, `launch/d28ofgrid.py`,
  `launch/d28ofentry.py` and
  `launch/d28ofcell.sh`. 2026-12-30 Pacific.
