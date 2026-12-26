# Can the learner predict what to do with a value?

## Before predicting the next operation, 2026-12-25 Pacific

A good intermediate result can be useless to almost every
operation. [Delaying use of a value](traced-learning-input-dependencies.md#comparing-cheap-prices-inside-search)
affected all its uses. A [grammar](traced-expression-grammar.md)
could see its producer but could not see the value itself.
Instead ask **which operation would consume this result,
given what we are trying to compute?** This is a local
policy inside search, learned from the same traces as the
original problem-level policy.

[BUSTLE](https://arxiv.org/abs/2007.14381) uses properties
of executed subprograms to guide bottom-up enumeration.
[CrossBeam](https://arxiv.org/abs/2203.10452) learns to
choose combinations from a growing set of values. Here
the computational constraint is to do no learned inference
per possible pair. Reuse a score per operation and operand,
or compile it into a table. There may be many more calls
than distinct values.

* Start from the verified search paths used by the corrected
  student. Replay them on the shown inputs only. For each
  parent with arguments, record an event per operand. Given
  the operand slot and the parent argument signature, predict
  the operation. Compare the original request features, the
  name of the producing operation, both together, and adding
  what the operand actually computed in relation to the final
  goal. Separate reads, constants, and computed operands.
  Distinguish parents that finish the program from earlier
  computations. Exclude failed replays and report coverage.
  Never use the answer's source program as an input.
* Use the previous cheap [value comparisons](traced-learning-input-dependencies.md#before-using-a-cheaper-value-estimate),
  first on the shortest example, then averaged over all
  shown pairs with the collision bit. Fit the existing ridge
  predictor with its ordinary shrinkage and global prior,
  scoring only operations compatible with the demonstrated
  slot. Use the same score with the local comparisons
  permuted within role and fold as a negative control.
  Also fit local comparisons alone. Hold out source groups
  in the mining split. The fixed learned vocabulary was
  selected on that entire split. Treat this forecast as
  a diagnostic within an existing library, and check base
  operations separately. Only a fresh search evaluation
  can establish transfer.
* Expect local information to cut log loss by at least 2%
  relative to request plus producer, with a positive paired
  95% lower bound over source groups. Check computed inputs
  to nonfinal operations too. The cost experiment needs
  a win overall or on computed operands with less than 1%
  regression overall, beating the shuffled control.
  If this works, compare a separable table to the global
  policy on 10k and 50k tune. Specify how it schedules
  work before running it. Require a point with higher 4+
  at one cap and at most half a point lost at the other,
  or 10% less solver CPU at equal or higher solve rate.
  Include training, execution and the cost of deciding what
  to run in any claim, and check against deeper search and
  on independently fitted folds. No training on tune or
  dev and no locked test.

Private artifacts under `checkpoints/learning-value-20261221/`.

## The signal is concentrated at the final operation

![Learning from intermediate values](../reports/learning-value-20261221/local-actions.png)

Replaying on shown inputs matched **100%** of the selected
verified paths. Adding local comparisons to the request and
producer features reduces next-operation log loss by 3.71%
[3.15%, 4.26%]. Among computed operands alone the reduction
is 7.42% [5.90%, 8.97%]. Yet when the parent **does not**
finish the solution, the change among those operands is
−0.24% [−2.27%, 1.56%]. The full comparison passes the
forecast screen. Take care with the stronger reference.
The producer indicator by itself hurts the request model.

| Event | First example | All shown pairs | All vs shuffled | All vs request alone |
|---|---:|---:|---:|---:|
| All | 1.29% | 3.71% | 4.13% | 1.80% |
| Computed operand | 3.19% | 7.42% | 7.78% | 0.45% |
| Read | 0.32% | 2.02% | 2.47% | 3.05% |
| Literal | 1.64% | 2.75% | 3.13% | −3.94% |
| Parent finishes solution | 2.88% | 7.43% | 7.84% | 4.68% |
| Earlier parent | −0.20% | 0.23% | 0.64% | −0.85% |
| Parent from initial vocabulary | 1.37% | 4.05% | 4.45% | 1.27% |

Entries are relative reductions, higher is better. The first
two columns use the request with producer as reference.
The last column removes the producer from the reference.
Intervals resample the generating source, with each occurrence
of an operand counted once. The same learned vocabulary is
shared within this diagnostic. See `launch/nextop.py` and
`nextop1.{json,npz}`.

### Before simplifying and compiling the prediction, 2026-12-26 Pacific

A plausible mechanism is that knowing the result of a
computation makes its **last** use easier to predict, but
the connection to a distant goal is weak. The earlier
[unary test](traced-learning-goal-tests.md) uses a fixed
menu of operations for a whole request. Before changing
the solver, measure what local information buys over the
request for such a menu.

* Drop producer identity from both predictors. Use the same
  folds, features and signature-conditioned ridge estimator
  with all edges, then separately with only parents that
  finish the problem. Compare the first-example and full
  versions and a within-role permutation. Report unary
  operations separately from binary. For unary, measure
  top-1, top-4 and top-16 recall. Report results for
  computed operands, since a read may already be cheap
  without special treatment.
* Decompose logits into a part computed once per request
  and an additive term for observed relations. Test an
  inexpensive approximation by quantizing these relations
  into 16, 64 or 256 clusters based on squared Euclidean
  distance to the training vectors. Try a fixed seed and
  one restart. Keep the linear coefficients unchanged.
  A first-example bit mask and a full linear term are
  alternatives. If a quantized version retains at least
  80% of the full reduction it could make table lookup
  cheaper. Prefer the smallest such version. Treat any
  quantization cost as part of deployment.
* For the live test favor a terminal menu if unary
  predictions gain two points in top-4 recall or cut
  log loss 2% vs request alone and shuffled among
  computed operands at the root. Otherwise prioritize
  a separable price in ordinary enumeration. Require a
  change beyond an equivalent intervention that sees the
  request alone. No trial on dev.

## Using a value without the name of its producer

**With no producer indicators, the forecast improves
more.** Adding comparisons to the final goal cuts log
loss by 4.50% overall, 0.70% on steps before the last
and 8.63% at the last operation. The reduction on the
last operation is 14.61% when unary and 4.55% when
binary. Looking only at computed operands consumed by
a final unary operation gives the following comparison.

| Training edges | Predictor | Top 1 | Top 4 | Top 16 | Loss reduction |
|---|---|---:|---:|---:|---:|
| All | Request only | 42.97% | 70.50% | 89.70% | base |
| All | Full column | 54.65% | 80.99% | 92.67% | 19.16% |
| All | 64 clusters | 52.67% | 77.23% | 91.68% | 18.32% |
| Final only | Request only | 41.98% | 71.88% | 89.11% | base |
| Final only | Full column | 57.43% | 79.01% | 90.89% | 20.74% |
| Final only | 64 clusters | 56.63% | 79.21% | 90.30% | 19.48% |

The shuffled comparison loses 0.37% and 0.12% against
request-only for these events. With the shortest example
alone the reductions are 9.59% and 10.91%. The smallest
clustering that passes on these events is 64. With
16 clusters the reductions are just 9.82% and 11.30%.
This measures recall on an operand that **is useful**
to some operation. In live search the learner might
have to sift through many useless operands first.
See `launch/nxcompact.py`, `nxcompact.{json,npz}`.

### Before using local predictions on a miss

Use the corrected student with 10% ordinary joins,
lifted calls, caching and lazy evaluation at 10k and
50k on tune. When the solver misses, order available
operands by price, then visit their most likely unary
operations in rank order. Use the learned vocabulary
too. Preserve pending calls and test the shortest
example before completing a postponed operand.
Verify the entire column before submitting. Charge
for every probe and possible match as in the earlier
[goal test](traced-learning-goal-tests.md), with
an extra allowance of 10%, also 25% for the primary
width of four. Include all menu preparation and
inference in the clocks.

* Use the all-edge fit with 64 clusters at width four
  as primary. For a delayed operand with only a single
  result, use that first-result estimate. Compare the
  same menu computed from the request alone, the
  unquantized linear term where materialized, the
  first result alone and shuffling the local contribution
  among eligible operations. Check widths one and 16
  at the smaller allowance and the final-only estimate
  at width four. Verify a disabled path and all original
  hits, including work. Use one fresh process per cell.
* Use the earlier solve and cost screen. Compare to
  giving the original solver the same extra attempts,
  and per-operand choice to fixed scanning. If a
  simpler menu ties, keep it. If the live rule fails,
  measure where it spends work before making further
  changes. The new labels for this forecast come from
  replaying verified paths. They are not free in a
  positive comparison. No labels from tune.

## Most predicted consumers see complete operands but solve little

**Predicting the next operation better did not turn
into better search.** Across all the per-operand
menus, choosing any new correct solution after seeing
the grades would gain 0.34 points at 10k and 0.34 at
50k. The same ceiling appeared with a [fixed menu](traced-learning-goal-tests.md#a-good-guess-at-the-last-step-rarely-rescues-a-miss).
With the registered four guesses and extra 10%,
the clustered estimate added no correct answer at
either budget. The extra CPU cost of solving was
5.2% and 10.1%, before accounting for training.

| Last step after a miss | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|
| Original | 71.48% | 59.29% | 73.88% | 64.60% |
| Four by request | 71.48% | 59.29% | 73.88% | 64.60% |
| Four by cluster | 71.48% | 59.29% | 73.88% | 64.60% |
| Four by full column | 71.82% | 60.18% | 73.88% | 64.60% |
| Four shuffled | 71.48% | 59.29% | 73.88% | 64.60% |
| One by cluster | 71.82% | 60.18% | 74.23% | 65.49% |
| Four by cluster, extra 25% | 71.48% | 59.29% | 74.23% | 65.49% |

The main forecast used full columns on 94.08% of rank
visits at 10k and 77.34% at 50k. So limited information
about delayed operands explains little of this result.
At those budgets respectively, 10.17% and 6.45% of
visits matched on the first example. The tests spent
100% and 98.25% of their extra attempts. Improving
recall given a useful operand leaves the problem of
choosing which operands to consider.

An initial disabled run rejected a zero percentage in
the command line before scoring. Passing `off` reproduced
the original search. Verified the original hits and
separate charges and regraded every outcome. See
`launch/{nextuse.py,resume-operand-nx.sh,goaldiag.py}`,
`nx10-off.log`, `nx{10,50}-proof.json`, `audit-nx*.json`
and `nx-flow.json`. 2026-12-26 Pacific.
