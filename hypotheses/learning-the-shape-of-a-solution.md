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

## The missing structures matter more than input names

![Diagnosing sketch recurrence and operation ranking](../reports/learning-value-20261221/missing-program-structures.png)

**Try generating new trees.** At 100k practice,
allowing free reassignment of compatible inputs
raised late coverage from 16.67% to 22.86%.
Even keeping only the ordered tree of argument
counts gave 56.67%. In contrast, supplying the
exact typed structure and read positions even
for novel trees put 61.43% of the late targets
within 2048 proposals. All are oracle checks.

| Among late successes | 20k practice | 100k practice |
|---|---:|---:|
| Same structure, tied reads can change names | 32.35% | 20.00% |
| Same structure, any compatible reads | 35.29% | 22.86% |
| Any read or constant at a leaf | 39.71% | 30.00% |
| Given exact tree, learned choices at 256 | 47.06% | 35.24% |
| Given exact tree, learned choices at 2048 | 72.06% | 61.43% |
| Given exact tree, marginal choices at 2048 | 63.24% | 40.48% |
| Also given repeated choice identities, learned at 2048 | 77.94% | 65.71% |

* Among parsable late targets with multiple
  operations after full practice, the learned
  ordering with the tree supplied reached
  38.54% by 256. Revealing the root gave
  57.81% and revealing a deepest operation
  gave 73.44%. To rank within 256, revealing
  calls deepest first required 23.58% of the
  operations on average, compared with 29.73%
  for shallowest first. The direction agreed
  with shorter practice.
* The original 256 learned proposals covered
  answers accounting for only 0.91% and 0.60%
  of all executions respectively. Even at 2048
  this rose to just 3.00% and 2.09%. Skip the
  fast path. Reused the frozen excluded-source
  ranks. Matched structure coverage, checked
  that revealing a call cannot worsen rank,
  and counted unsupported paths as misses.
  No new solves, tune, dev or test. Registered
  in `53140d57`. See `d28ru-results.json`,
  `launch/d28rugrid.py` and
  `launch/plot-missing-program-structures.py`.
  2026-12-30 Pacific.

## Before generating new structures

Use an ordinary probabilistic tree grammar to
generalize beyond the templates. [PHOG](https://proceedings.mlr.press/v48/bielik16.html)
motivates looking at where each call occurs.
The [earlier grammar](traced-expression-grammar.md)
changed word or parent-child costs during
bottom-up execution. Here predict the complete
tree from the goal. How much of a late answer
can a small search over structures recover?

* Keep the verified training paths, held-out
  requests, ordinary actions and target paths
  from the sketch experiment. For each required
  output type, choose a compatible read by index
  or expand an argument signature. Fit with
  one vote per occurrence, add-one priors and
  the same task features, optimizer and penalty.
  Separate the root from all child positions.
  Compare pooling the positions, using only
  frequencies and shuffling the training labels
  among requests with the same input and goal
  types. Use the earlier conditional operation
  model to fill a signature.
* Compare the raw grammar with separately
  predicting how many operations to use.
  For each size compute its total probability
  recursively. Divide it out and substitute
  the learned size distribution or the marginal
  distribution. Include the true size as an
  oracle. Use up to 16 operations, including
  constants, with input reads free of the size
  count. Include ordinary rounded action prices
  on this larger support. Allow calls of either
  return type, soft-weighted as before.
* Freeze predictors, then compute ranks of
  the previous answer's structure alone and of
  the complete ordered program. Use additive
  rounded costs with 32 ticks per nat. Count
  ties at both ends. Verify small cases by
  explicit enumeration. The [k-best parsing
  problem](https://aclanthology.org/W05-1506/)
  motivates retaining just the cheapest costs
  at each size and type. Continue to count
  unsupported targets as misses.
* Predict that separating the root and size
  will help late structures more than complete
  programs. Use the same 256 and 2048 proposal
  screens for a live solver. If those fail but
  64 shapes cover at least half the late
  successes, check whether executing partial
  programs can eliminate enough combinations.
  Credit task-specific shape prediction if
  it beats the prior and shuffled controls on
  late answers with positive source-paired 95%
  lower bounds. Compare structure rank at 8
  too. No new solve claim, tune, dev or test.
  Prefix `d28rv`. 2026-12-30 Pacific.

## Learning to generate the tree helps before filling the holes

![Generating trees from a goal](../reports/learning-value-20261221/generating-trees-from-the-goal.png)

**Keep the distinction between the final call
and its inputs. Stop short of a solver that
enumerates whole programs.** None of the
learned rules recovered half the late structures
by 64 guesses. At 100k practice, 26.67% of
the late targets had the right structure within
64, but just 0.95% had the right program within
2048. Those late programs would be worth
0.10 points over all requests, even with perfect
selection.

* With full practice, separating the final
  call raised late structure coverage by 5.24
  points [+0.50, +9.95] over sharing a model
  with the inner calls. It beat frequencies by
  12.38 [+7.41, +17.62] and shuffling by 7.62
  [+2.82, +12.62]. Even for late structures
  absent in practice, 17.71% were in the first
  64, against 7.43% and 10.86%. At 20k practice
  the respective overall late advantages were
  5.88, 4.41 and 5.88 points. All three paired
  95% intervals by source included zero there.
* At 8 guesses, the learned rule put 8.82% and
  2.86% of late trees within reach. Predicting
  the size separately changed coverage at
  64 by +2.94 and −1.43 points. Knowing the
  true size helped, but complete programs at
  2048 still only covered 13.24% and 1.90% of
  late successes. Early targets were easier.
  At 100k, the learned rule with a separate
  final choice reproduced the earlier solution for
  56.16% of all requests within 2048 guesses,
  versus 50.56% for ordinary prices.
* Computed the cheapest derivations by size
  and return type, retaining multiplicities.
  Compared to exhaustive enumeration on small
  grammars. The size cap excluded no parsed
  targets. Counting ties at the start left
  the 100k learned rule's late rates unchanged
  at 64 and 2048. No new solves, tune, dev or
  test. The native cache rejected a new source
  name before fitting. Used the system compiler
  for that counter and froze the fits before
  ranking.
* Registered in `7d0f357b`. See
  `d28rv-frozen.json`, `d28rv-results.json`,
  `launch/d28rvgrid.py`, `launch/d28rvfix.py`,
  `launch/d28rvlib.py`, `launch/d28rvcpp.cpp`,
  `launch/d28rvscore.py` and
  `launch/plot-generating-trees-from-the-goal.py`.
  2026-12-30 Pacific.
