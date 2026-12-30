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
