# Should search learn different prices for finishing and continuing?

## Before using separate prices for the two roles

[Predicting program structure](learning-the-shape-of-a-solution.md#learning-to-generate-the-tree-helps-before-filling-the-holes)
worked better when the final operation had its
own model. Try that distinction during execution.
An operation like counting can be the answer
itself or supply a number needed later. Its
value in the two roles can be quite different.
[Filtering possible final calls](traced-open-search.md#can-the-search-defer-execution-without-losing-distinctions)
lost solutions. Here every move stays available.

### A single proposal with two prices

Let R be the price of testing an operation as
the answer, and W the price when a later call
will consume its result. If the children cost
C altogether as inputs, propose it at C + R.
When it succeeds, finish. Otherwise keep it at
C + W for future callers. With integer prices
at least 3, cap R at W + 2. This ensures that
the proposal arrives strictly before any legal
caller could use its result. Finish materializing
the result at the usual earliest possible use,
calculated with R for the consumer. A backward
query pays R for its last operation and W for
the operations creating its arguments.
No duplicate forward call is needed.

### Comparison

* Use the same excluded sources and ordinary
  verified practice at 20k for 10k and 50k,
  then 100k for 200k. Keep the same learned
  functions, stopping rule, early check,
  indexed and affine alternatives. Separate
  the final call from all earlier occurrences
  on each recoded path. Learn log probabilities
  using the existing features, standardization,
  add-one priors and optimizer with penalty 16.
  Keep reads at 3. Use the existing log scale
  and rounding. No answer or source metadata
  at decision time.
* Compare ordinary, half-strength and full
  separation. Half means averaging the log
  probabilities of each role with the pooled
  ones before rounding. Vary each role alone
  at half strength. Control for the extra fits
  by picking a random action occurrence as the
  final call on each path with seed 0. Compare
  using only a marginal log odds correction
  per word. Check the causal bound, path cost
  decomposition and ordinary decisions and
  charges. Freeze before grading. Measure
  attempts, executions, wrong submissions and
  solves overall and on 4+.
* Predict that separate prices matter most
  at short limits. Take a method to a whole-job
  comparison for at least 0.50 points with
  positive paired 95% lower bound by source
  and 4+ gain, allowing at most 0.25 points
  lost elsewhere. Also consider a 10% cut
  in executions with no solve loss at that
  budget. Require beating shuffled roles
  and marginal correction to credit learning
  the distinction per request. No tune, dev
  or test. Prefix `d28rw` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
