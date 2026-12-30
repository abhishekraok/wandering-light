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

## Conditioning on available inputs helps short forward searches

![Solve rates for the coarse execution model](../reports/learning-value-20261221/planning-with-coarse-values.png)

**Time the input correction.** At 10k it improved solve
by 0.63 points [+0.05, +1.26], with 1.27% newly solved
and 0.63% newly lost. For 4+ the change was +0.98
[−0.14, +2.15]. At 50k the overall gain shrank to
+0.24 [−0.29, +0.79]. These are matched attempt limits
on excluded training sources. Extra model costs are
still unpaid.

| Prediction used to order search | Log loss change | Solve 10k | 4+ 10k | Wrong 10k | Solve 50k |
|---|---:|---:|---:|---:|---:|
| Original | — | 63.47% | 42.42% | 10.81% | 69.02% |
| Coarse trees alone | +25.89% | 59.81% | 39.04% | 9.94% | 66.44% |
| Add full tree correction | −2.21% | 63.86% | 42.98% | 10.96% | 69.17% |
| Ignore available inputs | −1.43% | 63.71% | 42.13% | 11.11% | 69.17% |
| Add input correction only | −1.04% | **64.10%** | **43.40%** | 10.91% | **69.26%** |
| Add direct lookup | −1.91% | 64.00% | 42.70% | 11.35% | 68.83% |

The input correction uses the change in predicted
operations when read frequencies are adjusted to the
actual arguments. Its 10k leads over lookup and ignoring
inputs were just +0.10 [−0.59, +0.80] and +0.39
[−0.29, +1.06]. The role of the intervening calculations
remains open. The full model was best at predicting
operations in verified ordinary solutions. This measure
misses which changes actually reorder competing paths.

The depth calculation matched explicit enumeration.
The bounded interpreter replayed 100% of practice paths
in each fold. The first run stopped at a list versus
tuple check. With sequence types normalized, the
ordinary solver reproduced the archived first proposals
and grades. Independent grading passed. Registered
in `463efbdd`. See `d28qh-frozen.json`,
`d28qh-*-choices.json`, `d28qh-results.json`,
`launch/d28qhcore.py`, `launch/d28qhgrid.py`,
`launch/d28qhfix.py`, `launch/d28qhscore.py` and
`launch/plot-planning-with-coarse-values.py`.
2026-12-30 Pacific.

## Before charging for learning to plan

* Repeat the input correction above with the 20k
  practice procedure and complete 10k forward search
  under the original learner and the corrected one.
  Also use the stronger deployment with early exits,
  indexed search and affine completion from the
  [short practice comparison](traced-fast-bootstrap.md).
  Adjust ordinary operation prices, keeping the
  stopping model the same. Charge all practice, fitting
  including replay, prediction, deployment and grading.
  Share the same practice bill within each comparison.
  Separate timed processes and rotate order as in
  the short practice comparison. Compare medians of
  totals across folds over the original rotations.
  Use CPU and elapsed together.
* Cache or compile the sum over trees. Match the
  reference prices and forward programs before drawing
  conclusions. Give the ordinary learner extra attempts
  if needed to cover both clocks of the corrected one.
  Start at 10k, then 11k, 12.5k, 15k, 20k, 25k, 30k, 40k,
  50k and double as needed. Freeze the first covering
  comparison by timing alone and include the largest
  affordable one. If needed shrink from 10k by
  1k to 5k and then halve. Verify proposals and independently
  regrade.
* Expect the small effect to shrink after paying.
  Require at least +0.50 solve points, positive lower
  bound by generating program and positive 4+ change
  against the covering learner to continue. For dev
  require that result with the stronger deployment
  and a check on unseen behavior in training tune.
  No dev or test here. Prefix `d28qi`.
  2026-12-30 Pacific.
