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
