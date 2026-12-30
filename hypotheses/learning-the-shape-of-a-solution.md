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

## Repeated sketches recover familiar answers early

![Ranking complete programs within known shapes](../reports/learning-value-20261221/recovering-complete-sketches.png)

**Do not replace ordinary search with these
proposals.** At 20k practice the learned order
reproduced an archived correct answer for
40.09% of all requests within 256 proposals. At 100k it reached 41.70%.
Late answers recovered were worth just 0.05
points each over all requests. Even at 2048
the corresponding opportunities were 0.15
and 0.29 points. Every variant missed the
live search screen.

| What recurs or comes early | 20k practice | 100k practice |
|---|---:|---:|
| Same shape among solved | 73.67% | 76.18% |
| Same shape among late successes | 29.41% | 16.67% |
| Parsable among late successes | 91.18% | 91.43% |
| Top 256 learned among late successes | 1.47% | 0.48% |
| Top 2048 learned among late successes | 4.41% | 2.86% |
| Top 256 learned among all 4+ | 23.46% | 26.26% |

* Over all requests at 256, learning the
  shapes beat frequencies by 1.12 points
  [+0.19, +2.08] and 1.36 [+0.44, +2.31].
  Against shuffled assignments the gains were
  2.29 [+1.32, +3.28] and 2.87 [+1.83, +3.92].
  Paired 95% intervals by source. At the shorter
  practice it tied both on late answers. At
  longer practice the late gains were just
  0.05 points overall. The **action** predictor
  mattered more. Replacing it with marginal
  rates cost 8.96 and 9.84 points.
* Ordinary prices reproduced 35.80% and 36.78%
  by 256. Counting ties at the start improved
  them to 38.82% and 39.89%, compared with
  40.14% and 41.94% for the learned order.
  Same ordered choices, no pruning for
  duplicate outputs. This counts recovering
  the same expression with symmetric arguments
  put in canonical order. All recurring targets
  still passed grading after reordering. We
  did not run competing programs to decide
  which one the solver would have returned.
* Used a priority queue over fillings, increasing
  hole indices in a fixed order so every assignment
  appears once. Matched both tie bounds to explicit
  enumeration on small random cases. Checked
  the original prices and grades on held-out
  training sources. No tune, dev or test.
  Registered in `c367eb7a`. See
  `d28rs-frozen.json`, `d28rs-results.json`,
  `launch/d28rslib.py`, `launch/d28rsgrid.py`,
  `launch/d28rsscore.py` and
  `launch/plot-recovering-complete-sketches.py`.
  2026-12-30 Pacific.

## Before relaxing the input wiring

There are two possible limits. The solver may
need to invent a new structure, or it may
know the structure and lack good choices
of operations. Even a perfect structural
predictor would still need to fill its holes.
Use the same frozen practice and targets.

* Measure recurrence after hiding the input
  indices. First preserve which reads are tied,
  then let them vary freely by type. Also allow
  any leaf to be a read or a constant, forget
  types while retaining arities, and finally
  retain only the number of operations. These
  are diagnostics. No claim that ignoring
  types is a sensible search procedure.
* Supply the correct sketch with all reads
  in place even when unseen. Rank the original
  calls under the learned and marginal action
  models. For each step short of revealing the
  complete program, try supplying either the
  root operation or the deepest operation
  first. Resolve depth ties from left to right.
  Check the benefit of sharing one choice
  across repeated occurrences of the same
  operation, multiplying its site probabilities.
  Keep the same input and output types for
  tied sites. Count 256 and 2048 proposals,
  again using the end of ties.
* Report how much total work previous correct
  answers within the original proposal limits
  consumed, including their fraction of all
  attempts and executions. That is an optimistic
  screen for accelerating the easy part.
* Predict that unbinding reads will recover
  less than half the missing late structures.
  If it recovers half or more, try learning
  roles for reads. If supplying the entire
  structure still covers less than half the
  late targets at 2048, prioritize learning
  which operations interact. Otherwise target
  novel structures. Consider a fast path for
  early answers only if the original 256
  learned proposals cover at least 10% of
  executions. No new solves, tune, dev or
  locked test. Prefix `d28ru`.
  2026-12-30 Pacific.
