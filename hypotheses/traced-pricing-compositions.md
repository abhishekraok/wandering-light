# Should training a function also train the operations in its definition?

## Before sharing parameters, 2026-12-26 Pacific

[Price inheritance](traced-first-prices.md#price-inheritance-passes-the-memory-screen-on-tune)
uses what the earlier operations have already learned.
Reverse the flow of information too. When a training solution
calls an invented function, can it teach the solver when to
use the individual parts, including in other functions?

Use the existing [conditional price fit](../experiments/traced_fragments/policy.py).
For each new function, add the average conditional weight
vector of the parts to its own trainable vector. Repetitions
count. Optimize through the sum. This is a simple
[label embedding](https://openaccess.thecvf.com/content_cvpr_2013/papers/Akata_Label-Embedding_for_Attribute-Based_2013_CVPR_paper.pdf)
using the learned definitions as attributes. Compile the
sum before deployment. The word frequencies, compressed
paths and search procedure stay unchanged.

* Hold the supervised data, optimizer, budget and
  regularization fixed. Fit independent weights, the
  combined weights, and the mean with no independent new
  parameters. Also try shuffling the mapping of primitive
  names to their weights within argument types and scaling
  independent function weights by the Euclidean norm of
  the corresponding combined label vector. The latter
  changes individual shrinkage by the same amount without
  inducing any correlations. Keep base scores unchanged
  in the embedding. Verify ordinary fits against stored
  ones. Check the gradients and the folded scores.
* Use the verified single 100k pass as primary. Repeat
  with the corrected learner, changing the final fit
  only. Estimate on the mining requests and screen on
  tune at 10k and 50k with the existing lifted
  vocabulary, 10% joins, delay and call cache. Expect
  a larger benefit with fewer solutions. Predict at
  least one point overall with higher 4+ at one cap,
  at most half a point lost at the other. Require
  both a gain over independent prices and higher scores
  than the two controls to credit sharing.
* Also retain complete tying for follow-up if it removes
  at least 25% of the free conditional parameters with
  losses of at most half a point overall and one point on
  4+ at both caps. A parameter reduction does not itself
  reduce deployment work. Report timing separately.
* For a qualifying effect, check on the same excluded
  source groups, rebuilding from that fold's training
  data only. Pay for the teacher, fitting, serving and
  grading. Give the cheaper learner 25%, 50% and 100%
  more attempts, doubling further until both clocks
  are covered. Require a positive source-paired lower
  95% bound and a gain on 4+ at covered cost to claim
  a solve gain. No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`,
prefix `jc`.

## Can a frozen policy use new functions without fitting any new weights?

Before the frozen comparison, 2026-12-26 Pacific.
[One-pass practice](traced-counterexample-teacher.md#one-pass-teaches-more-than-operation-prices)
changes both the vocabulary and the old operations'
prices. The [bounded learner](traced-first-prices.md#price-inheritance-passes-the-memory-screen-on-tune)
can estimate a price from the definition, with some
training state for each candidate. Can a compiler add
functions to an existing policy using **just the
definitions**? This could let a user change the
language without access to past requests or answers.

A call needs every part of its implementation. As a
simple guess for its price, take the **largest** price
of a part on this request. If any part looks implausible
the whole call inherits the penalty. This is motivated by
an upper bound on the probability of a conjunction,
although the policy estimates frequencies of tokens,
so the bound does not literally apply. Compare to a
constant and to giving the right prices to the wrong
implementations. Also ask how much is gained if the
compiler has a use count for each function.

* Train only on the verified single 100k harvest. Fit
  the price learner on the original paths. Separately
  collect the usual definitions by support. Keep the
  primitive prices identical on every request, including
  normalization. Charge both the fit and collection.
  Independently check every definition against the
  joint learner. This first experiment tests the need
  for refitting after choosing functions from the
  same data. It does not test transfer from a different
  corpus.
* Compare no new operations, adding the definitions at
  the default 13, maximum component price, and permuting
  the assignment of these maxima within argument types
  using seed zero. Also use just the smoothed support
  count as prior, then add the mean or sum of the
  conditional logit adjustments of the constituent
  operations. Use the original softmax normalizer for
  these too. Compare all to the library fit on recoded
  solutions. No changes to search, expansion or grading.
* Screen on tune at 50k and 10k, with lifted operations,
  10% joins, delay and caching. Predict the maximum
  recovers at least half the joint learner's advantage
  over prices at 50k. Require a gain of at least one point
  at one budget with no loss over half a point at the
  other and no loss at 4+ above one point. To credit
  conditional pricing require at least half a point
  over its constant and shuffled controls at one budget
  with no overall loss above half a point at the other.
  Retain the constant if sufficient. Use the same test
  against counts to credit an inherited adjustment.
* For survivors, check on excluded sources with the
  original fold-specific price fits. Give the cheaper
  controls 25%, 50%, 100% more deployment attempts
  and then double until both clocks are covered. Credit
  a win only with a positive lower paired 95% bound
  by source and a positive change on longer problems.
  To check dispensability of refitting, report if the
  interval rules out a loss over one point. No dev or
  locked test. Evidence prefix `snap` in the same directory.
