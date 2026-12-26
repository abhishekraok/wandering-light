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
