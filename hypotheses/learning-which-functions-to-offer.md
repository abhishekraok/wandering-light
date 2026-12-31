# Can a solver learn which functions to offer for each request?

## Before using a separate decision for availability

[Training with a larger vocabulary than deployment](traced-training-with-extra-functions.md#the-smaller-menu-leads-at-covered-cost-with-an-uncertain-gain)
looked promising at matched cost. Can the
small set depend on the problem? [DeepCoder](https://arxiv.org/pdf/1611.01989)
uses predicted functions to grow a search
language. Here we keep a single search, all
original operations and the full model's
prices. Choose the learned functions once for
each incoming request. A high probability call
can already be cheap to try. The point of
selection is to save enough effort elsewhere
to solve harder problems.

* Freeze [the previous fits](learning-from-overlapping-solutions.md)
  and use **compressed** action prices for
  everything including subqueries. Primary
  keeps the smallest set covering 90% of
  predicted probability conditional on a learned
  call. Compare equal coverage by marginal
  prior and applying a different request's
  selection. Compare selecting by the separate
  model that credits all matching calls.
* Also use fixed capacities of 24 and 48 out
  of 96. Try probability, log probability
  gain over prior, marginal prior, and original
  rank by saved code. Keep the caller's
  original order within any selection, all
  original prices and the same stopping rule.
  Full, no learned calls, and the fixed 48
  are important controls. Compare to choosing
  the same functions for every request.
  Reproduce full answers and check activated
  paths against the selected sets. Track
  how often the selected set would have
  covered the successful full solver's visible
  learned calls.
* Trial at 175k on training tune with ordinary
  practice and each prior updated teacher.
  Predict at least 10% fewer executions with
  a gain of 0.25 points over full. Advance
  if ordinary gains at least 0.25 points or
  ties at 10% fewer executions, with no loss
  on ordinary 4+, no loss on average over
  updated teachers, and no more than 0.25
  points more wrong for either comparison.
  For evidence of useful conditioning require
  improvement in average solve over the
  corresponding prior and the fixed 48.
  Check these gates for alternatives, too.
  Pair by generating source. Before dev,
  compare on excluded sources including the
  cost of making and using each selection.
  No dev or locked test. Files under
  `checkpoints/learning-value-20261221/`,
  prefix `d28vy`. 2026-12-30 Pacific.
