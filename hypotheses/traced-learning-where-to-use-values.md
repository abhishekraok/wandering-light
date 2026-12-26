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
