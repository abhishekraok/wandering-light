# Can a solver learn to plan using a coarse model of execution?

## Before summing over possible calculations

A learner that has seen lists turn into
integers and integers turn into lists can
imagine routes between new inputs and
outputs. Try keeping a table of **what each
operation did to the shape of its arguments**
in programs found by search. On a new request,
sum over possible trees made from those
observed transitions. Ask which operations
are most likely along the way.

[Abstract tree automata](https://arxiv.org/abs/1710.07740)
use coarse semantics for synthesis.
[Expected counts on packed trees](https://aclanthology.org/D09-1005/)
can be calculated without enumerating them.
Here all transitions are empirical. The model
only changes search order. Every result still
needs concrete execution.

* Reconstruct the [20k student](traced-rounding-search-prices.md)
  separately in each training source fold. Replay
  the compressed verified practice paths on the
  shown examples. Split a path's weight equally
  across its examples. For each result class
  count how often it was read from an input
  or created by an operation from particular
  ordered child classes. Use integer sign and
  magnitude (negative, zero, one, two, three to
  seven, larger) or list length (zero through
  three, four to seven, longer). Retain nested
  lists separately. Skip a path on failed bounded
  replay, report coverage. Check the root.
* Normalize outgoing alternatives for each
  result to probabilities. Cap depth at four
  operations from root to any leaf. Permit
  immediate reads at depth zero. On a new
  example, multiply the probability of a read
  by the ratio of its class frequency in the
  inputs to its frequency among training reads,
  clipped to [0.05, 4]. Compute the sum of
  derivation weights for each result bottom up.
  Start with the class of the requested result,
  then propagate derivatives back down the tree
  to get expected operation counts. Check on
  small trees against explicit enumeration.
* Normalize the expected counts to a distribution
  and average over examples. Back off to the
  ordinary smoothed vocabulary frequencies
  for empty predictions. Mix in 25% of those
  frequencies. Add half the log ratio of this
  forecast to those frequencies to the usual
  learned logits. Compare the original predictor,
  the full correction, the same calculation
  ignoring which inputs are available, and
  correcting just for input availability by
  dividing by the forecast without the new
  inputs. Compare a simple lookup of **all**
  action counts by observed input and output
  classes with the same smoothing. Average
  classes over input positions. Check forecasting
  with the tree model alone.
* Freeze predictions and concrete forward
  searches before independent grading. Use
  the original 10k and 50k limits, cached calls,
  and excluded training sources. Compare log
  loss for operations in verified ordinary 50k
  solutions and live solves, wrong answers,
  and solves on longer programs. Match the
  original answers. Report paired intervals
  by generating program. No tune, dev or test.
* Predict that conditioning intermediate
  steps will improve on flat lookup. For a
  timed comparison require at least +0.50
  solve points with a positive 95% lower
  bound at either limit, a nonnegative change
  at the other and positive change for longer
  programs at the winning limit. Prefer the
  smallest passing method. To attribute a
  benefit to the intermediate states require
  improvement over lookup and ignoring inputs.
  The screen gives learning and inference free
  of charge. Evidence under
  `checkpoints/learning-value-20261221/`
  with prefix `d28qh`. 2026-12-30 Pacific.
