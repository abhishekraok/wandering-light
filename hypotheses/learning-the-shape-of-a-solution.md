# Does search teach which decisions to leave open?

## Before predicting complete sketches

Can a solver learn the shape of an entire
solution, then use a small search to fill in
the operations? [Nye and colleagues](https://proceedings.mlr.press/v97/nye19a.html)
learn to infer program sketches. Here the
training examples are answers our solver
already found. We have tried [local tree
preferences](traced-expression-grammar.md),
[replacing a subtree](traced-recombining-solutions.md),
and [learning choices with the surrounding code
supplied](traced-learning-coupled-choices.md).
Can we predict that surrounding code itself?

* Use ordinary verified practice at 20k and
  100k on the same excluded training sources.
  Reuse the corresponding library, task
  features and action learner. Record a typed
  expression from each recoded solution. Keep
  the ordered tree and the input reads, including
  index from the top. Replace **every** operation
  by a choice among calls taking those argument
  types, including constants. Its parent or
  the final goal says which result type is needed.
  For example, two successive integer operations
  on the top input can become any pair of calls
  with that interface.
* Predict a distribution over complete previously
  seen sketches. Use add-one smoothing, one vote
  per solution, the same logistic learner with
  penalty 16, and admit only compatible inputs
  and output. Compare the prior alone and a
  learner trained on shuffled assignments of
  sketches to requests with the same visible
  input and result types. Rank fillings by
  the conditional action probabilities inside
  the argument type, also weighting each by
  its observed chance of returning the needed
  type with one pseudocount per type. Include
  a control that uses marginal action rates
  with the learned sketches. Compare to the
  ordinary rounded prices, charging 3 per
  read, restricted to the very same sketches.
* Freeze predictors before examining the target
  paths. Measure how early each would reproduce
  the correct answer previously discovered at
  50k and 200k respectively. Count ordered
  programs including duplicates by meaning.
  Round each negative log factor to 1/32 nat.
  Use the end of each tie, also check its start.
  Check ranks against explicit enumeration.
  Unrecognized paths count as missed. This
  measures reproduction of the earlier tree.
  New answers and which answer would win are
  questions for a live search.
* Check 256 and 2048 complete proposals. Compare
  across all requests, at 4+, and among the later
  successes. For 50k take gains over 10k with the
  same practice. For 200k take successes after
  20k attempts. Report the absolute opportunity
  over all requests, too. These proposals may
  cost several calls each. No speed claim.
* Expect useful structure for common short
  answers but limited coverage of late ones.
  Take a method to live search if it reproduces
  late solutions worth at least 0.50 points
  overall by 256 proposals or 1.00 by 2048.
  Prefer simple ordering within 0.15 points
  of the best on late coverage over all requests.
  Credit learning shapes if it beats both
  shuffled and prior ordering with positive
  source-paired 95% lower bounds on all requests
  and gains on late ones. If repetition is
  too rare, test how much comes from keeping
  specific reads fixed. No tune, dev or locked
  test. Prefix `d28rs` in
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
