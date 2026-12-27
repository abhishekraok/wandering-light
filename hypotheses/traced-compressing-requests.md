# Can a compressor tell a search policy what to try?

## Before pricing operations from byte strings, 2026-12-26 Pacific

[Anonymous relations](traced-relational-transfer.md)
can teach a solver without identifying particular
values, but require a parser and many comparisons.
[Extra compressed length](traced-agreement-across-searches.md#a-visible-measure-of-ambiguity-improves-the-decision)
was informative about whether to trust an answer.
Try a general interface to tasks. Given aligned
pairs of byte strings, use the difference in size
when coding them together to predict which operations
could relate them. Compare [clustering by compression](https://arxiv.org/abs/cs/0312044)
and [classification using a compressor](https://aclanthology.org/2023.findings-acl.426/).
Here the search policy learns from its own solutions
and keeps no reference requests for comparison.

### Method

* Use the [ungraded 25k stream](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  on traced mine, with discovered inverses, equal
  starting prices, growing functions, doubling and
  only first submissions. Change the features used
  throughout learning and deployment. Retain the
  estimator and smoothing for every observation,
  including functions. No extra learning tasks.
* Use exact byte strings from the machine interface.
  Sort the examples by input, breaking ties by output.
  **Size** sees lengths and distinctness only.
  **Separate** adds compressed lengths of the
  input and output columns. **Joint** adds the
  compressed lengths of concatenated columns, their
  reversal, interleaved pairs and pairs after rotating
  outputs, all using a fixed fast DEFLATE coder.
  Compare their normalized differences. As a
  sensitivity, add per-example compression features.
  No stack parsing or special character classes.
  Check order invariance. Only this feature computation
  ignores the language. The solver and emitted code
  are unchanged.
* Compare to global counts, the ordinary features
  and the existing anonymous relations. Start with
  the original order at 10k and 50k on train tune.
  Check that ordinary practice reproduces exactly.
  Measure memory used by the fit, practice, CPU
  and elapsed including loading, solving and grading.
  Recheck grades independently. Also check transfer
  to the [typed discovery split](traced-learning-from-mistakes.md#before-carrying-the-failure-rule-to-typed-lists)
  at 1024 calls using the frozen-success training
  recipe with the same primitive learner. Serialize
  each element by its ordinary representation.
  Include the same type bits in every typed fit,
  with type alone as reference. Use the original
  three seeds. The estimator sees only the
  demonstrated functions and the displayed entries.

### Decision

Predict joint compression recovers at least half of
the solve advantage from ordinary features over
unconditional counts. Require a point over counts on
average on stack tune, 4+ ahead, a gain over size of
at least half a point and a positive gain over size
on typed lists for evidence of general compression
benefit. Compare also to encoding the columns
separately. Recheck with two further practice orders
on stack before confirming.

Independently, advance any smaller representation
that retains ordinary solve within half a point at
both caps, improves on counts, halves numerical state
and does not cost more in aggregate. Confirm on
excluded groups at the first budget covering both
CPU and elapsed, counting practice. Do not select on
dev or use the locked test. Evidence under
`checkpoints/learning-value-20261221/`, prefix
`zcx`.
