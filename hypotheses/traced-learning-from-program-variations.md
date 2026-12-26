# What can changing one operation teach the solver?

## Before generating variations, 2026-12-26 Pacific

Take a program discovered during search. Replace one
operation and run the program again. For example, change
`sum(reverse(xs))` to `head(reverse(xs))`. An observer who
can tell which task belongs to which program has learned
something about those two operations in a common context.
Can learning to tell the difference guide future search?

[DreamCoder](https://arxiv.org/abs/2006.08381) uses programs
generated from a learned language for practice. The choice
of examples can affect both discrimination and transfer
in [synthetic program generation](https://proceedings.mlr.press/v108/clymo20a.html).
Our nearest comparisons are [changing the inputs](traced-practising-on-new-inputs.md)
and [asking about intermediate results](traced-learning-from-discarded-work.md).
Here change one cause in the computation and observe its
effect on the entire task. This signal needs no answer
to a second search and no external grade for the variant.

* Rebuild the verified training paths of the original
  corrected student, including its learned functions.
  Use the original shown inputs, token weights,
  vocabulary and feature scaling. Check reconstruction
  against the saved labels and fitted prices. Generate
  only from the training side of the split. No tune
  or dev programs can enter the learner.
* First require exact replay on the shown examples.
  Visit the operation sites of each path in random
  order. At each, sample uniformly without replacement
  up to eight other operations with the same argument
  signature. Require legal numeric results of the
  same top-level type on every example, variation
  across examples, a changed panel of outputs and
  no identity or duplicate. Keep the first success
  per site and at most four per program. Replay
  independently and record any exceptions.
* Let `s(a,x)` be the logit of operation a on request x.
  After changing a to b obtain request y. Fit the
  **paired** loss, negative log sigmoid of
  `s(a,x) − s(b,x) + s(b,y) − s(a,y)`. Prior terms and
  unchanged parts of the program cancel. This can
  teach a difference even when one operation is
  generally rare.
* Compare with **separate**, averaging the binary
  logistic losses for choosing a over b on x and b
  over a on y. Compare **whole**, using ordinary
  action prediction on each new program including
  its unchanged operations, and **shuffled**,
  permuting the paired changes in request features
  within replacement signature. Hold the original
  feature scaling and priors fixed. Weight events
  equally within each source path and eligible paths
  equally. Use an auxiliary weight of one quarter
  of the original action mass with the original
  objective and regularization unchanged. Start from
  zero weights, use the existing optimization settings
  and check that removing the auxiliary loss recovers
  the baseline. These are linear models with the same
  evaluation cost per prediction.
* First run seed zero against the original policy on
  tune at 10k and 50k. Rotate launches and independently
  regrade. Expect better discrimination of matched
  programs, but the goal is solving new requests.
  Continue a rule if across the two budgets it gains
  at least half a point over stock on average, neither
  loses more than half a point, mean 4+ improves and
  it beats shuffled on average. Report wrong answers,
  solver CPU, job costs and the cost of generating
  and fitting. Use fresh seeds before any transfer.
  Test the paired mechanism against both supervised
  alternatives, even if another method does better.
  Do not claim a fixed-cost gain before charging all
  preparation and extra search for cheaper controls.
  Evidence prefix `play` in `checkpoints/learning-value-20261221/`.
  No dev or locked test.
