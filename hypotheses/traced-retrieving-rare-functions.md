# Can one example teach a reusable function?

## Before extraction, 2026-12-21 Pacific

[Learning a library](traced-open-search.md) rewards
subtrees seen often enough to compress the training
solutions. A long program seen only once could still be
useful on the next task. [Retrieving neighbors to adjust
prices](traced-episodic-memory.md) didn't help reliably.
Here retrieve **executable functions** learned from a
neighbor. A function can run on an argument from a
different part of the new program. The goal is to reuse
computation on previously unseen requests.

* Start with the same [verified corrected
  student](traced-counterexample-teacher.md) and traces.
  Expand learned calls, then enumerate patterns with one
  or two typed holes that would shorten the call site.
  Include subtrees, repeated arguments and patterns that
  have a single training occurrence. Exclude existing
  functions. Compile each to ordinary stack code and keep
  an index of supporting experiences. No access to program
  witnesses or test-time grades. The compression criterion
  here follows [library induction](https://arxiv.org/abs/2211.16605)
  with a different decision on when to pay for a definition.
* Try three keys. Rank by the original model's mean
  predicted log probability of the constituent operations
  or the change from their marginal log probabilities.
  Alternatively retrieve by similarity of normalized
  task features, operation predictions or a linear ridge
  kernel on features. Give a pattern credit for the
  best matching training experience or the sum over its
  supporters. Try a small support bonus. Compare with
  global support, compression, randomly reassigned
  supporters, random rankings, the ordinary model
  without new functions and a disabled implementation.
  Keep original word prices, including the original
  library. No updates on the current problem.
* On tune use at most 8 or 32 extra actions per
  request, cost 9 or 14. Include a 4-action screen if
  the branching cost dominates. Test all eligible
  patterns and the restriction to single occurrences.
  Also test patterns from strict subtrees only, and
  estimate how much actually transfers beyond original
  inputs and retrieval of complete solutions. Reserve
  10% for ordinary joins, use delayed evaluation, lifts
  and cached calls everywhere. Charge indexing in
  training and per-request retrieval in solving.
* Predict that rare calls can help on long goals but may
  return spurious initial fits. On tune at 10k and 50k
  attempts advance for a point gained at one cap with
  positive change at 4+ and at most half a point lost at
  the other cap, or 15% savings on CPU and elapsed at no
  lower score. Cover higher job costs with 25%, 50% or
  100% more search and rerun close comparisons in rotated
  order. Prefer shorter menus for near ties. To credit
  retrieval, require a gain over static and permuted
  menus. Require a single-occurrence intervention to
  credit one-shot learning. Verify source-group transfer
  by rebuilding the entire index inside each fold.
  Require positive paired intervals before registering
  dev. Count the cost of learning separately and for
  a single batch. Keep tune, dev and locked test out of
  all fitting. No world evaluation data.

The pilot source and raw evidence stay under
`checkpoints/learning-value-20261221/` in the main checkout.
