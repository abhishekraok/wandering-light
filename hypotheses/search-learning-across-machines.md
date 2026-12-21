# Does the same update help a different search engine?

## Before running, 2026-12-21 Pacific

The [traced learner](traced-stream-statistics.md) observes a
question and the actions in its first answer. It estimates
how frequently an action occurs, relative to its usual
frequency, on questions with similar features. The useful
part might be specific to the stack language, its initial
prices, the feature extractor or the machinery for composing
functions. Test the same learning rule on a different
machine where none of those is available.

**Prediction.** Given only input and output types, ridge will
improve first-encounter accuracy on typed lists by at least
two percentage points over uniform search at equal or lower
total cost. Compare to just learning action frequencies to
test whether the context matters. Also try
[anonymous relations](traced-relational-transfer.md) with
and without types. These additional views can help beyond
type only if they capture useful information within a type.
See [earlier work on this machine](typed-list-basis-usage.md)
and [the cost of changing its vocabulary](basis-growth-mdl.md).

* Use `wl-core-v1` and only the discovery split of
  `deep-corpus-v2`. Take the lexically smallest task digest
  per distinct root, in shuffled order. Strip witnesses,
  distances and metadata from solver input. Charge a
  fresh search on each request. No other request starts
  at the same root. Use the corpus for training in a stream
  only. This is separate from frozen model comparisons.
* Search a graph of typed values for a chain of functions,
  paying per type-compatible execution, including failures.
  Use the original executor, search equality to merge states
  and grading equality on the goal. Replay submitted paths
  independently. Uniform prices give ordinary breadth-first
  search. Check agreement against an independent queue.
  Also time the faster implementation as a control. No
  fitted model gets to see type-incompatible actions applied.
* Use the same [fixed-memory update](../experiments/traced_fragments/stream.py),
  prior smoothing, ridge, shrinkage and rounding as on traced.
  Prices start equal. Update on submitted paths at 12.5%,
  25% and 50%. The type features are one-hot encodings of the
  two item types. For the relation features, treat aligned
  items as examples and container contents as opaque leaves.
  Fit from scratch. No stack weights or demonstrations.
* Primary comparison at 256 attempts. Include 64 and 1024
  to assess sensitivity to difficulty. Compare total CPU and
  elapsed from a cold process including decoding the prepared
  requests, execution, fitting and grading. Also report time
  within the process. If either clock is higher give the
  cheaper control 25%, 50%, then 100% more attempts as
  necessary, continuing for larger gaps. Repeat orders with
  shuffle seeds 0, 1 and 2 and rotate timing order where
  it could change conclusions. Pair by root across orders.
  Require a positive 95% interval and positive change on
  distance four or more at covered cost to claim transfer.
  If there is no evidence for conditional learning, report
  whether just the prior helped.

No typed-list results tune the traced solver. The object of transfer is the learning rule. The model
starts empty. No validation or test tasks. Evidence under
`checkpoints/traced-open-20261220/` in the main checkout.
