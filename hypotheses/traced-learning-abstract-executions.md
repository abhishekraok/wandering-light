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

## More search beats the planner after charging for it

![The stronger solver can buy more solutions](../reports/learning-value-20261221/charging-for-coarse-planning.png)

**Keep the ordinary model.** At the largest tested
limits that fit both clocks of planning at 10k, the
plan's 0.63 point gain in forward search shrank to
0.05 [−0.52, +0.63]. The stronger solver's change
went from +0.34 [−0.15, +0.87] to −1.12 [−1.78,
−0.48]. For 4+ it went from +0.56 to −2.53 points.
The ordinary solver did give more wrong answers at
the larger limits.

| Deployment | Attempts | Solve | 4+ | Wrong | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Forward + planning | 10k | 64.10% | 43.40% | 10.91% | 100.00% | 100.00% |
| Forward | 10k | 63.47% | 42.42% | 10.81% | 95.85% | 93.33% |
| Forward | 11k | 64.05% | 43.26% | 11.25% | 97.83% | 94.65% |
| Forward | 12.5k | 64.83% | 44.52% | 11.35% | 100.76% | 96.44% |
| Forward | 15k | 65.61% | 45.22% | 11.45% | 104.59% | 99.06% |
| Forward | 20k | 66.49% | 46.49% | 11.64% | 109.52% | 101.90% |
| Strong + planning | 10k | 72.38% | 54.07% | 15.88% | 100.00% | 100.00% |
| Strong | 10k | 72.04% | 53.51% | 16.07% | 95.94% | 92.96% |
| Strong | 11k | 72.53% | 54.49% | 16.12% | 96.63% | 93.57% |
| Strong | 12.5k | 72.72% | 54.92% | 16.42% | 99.28% | 95.09% |
| Strong | 15k | 73.50% | 56.60% | 16.51% | 99.08% | 95.20% |
| Strong | 20k | 73.94% | 57.58% | 16.66% | 100.54% | 95.63% |
| Strong | 25k | 74.23% | 57.72% | 17.15% | 103.95% | 98.27% |
| Strong | 30k | 74.48% | 58.15% | 17.34% | 105.96% | 99.67% |
| Strong | 40k | 74.87% | 59.27% | 17.34% | 110.26% | 102.38% |

* Times include shared practice, fitting, deployment
  and grading. Each deployment uses its own 10k
  planning job as reference. With the stronger solver
  the extra table cost 23.95% more CPU at fit and
  7.20% more in deployment. The whole job cost 4.23%
  more CPU and 7.57% more elapsed at the same cap.
  The elapsed difference at 30k is small enough for
  noise to move the crossing. The loss already appears
  inside the budget.
* At the first ordinary limits covering both clocks,
  the plan lost 2.39 points [−3.19, −1.63] and
  2.48 [−3.36, −1.64] respectively. Do not advance
  to training tune or dev.
* The cached forecasts reproduced the reference prices
  on every excluded request. Forward programs matched
  the earlier screen. Practice, price fits, stopping
  rules, charge calculations, repeated decisions and
  independent regrading passed. Registered in
  `3e2a8922`. See `d28qi-training.json`,
  `d28qi-frozen.json`, `d28qi-results.json`,
  `launch/d28qifit.py`, `launch/d28qientry.py`,
  `launch/d28qicell.sh`, `launch/d28qigrid.py`,
  `launch/d28qiscore.py` and
  `launch/plot-charging-for-coarse-planning.py`.
  2026-12-30 Pacific.

## Before replacing the tree calculation with counts of reads

What can the solver infer from the way its old
solutions used the inputs? A value read from an
input is cheap to describe. A learned transition
table for all intermediate values costs more.
Consider storing the number of visits to each
kind of input in programs using a particular
operation. The broad idea of retaining expected
feature visits for reuse is related to
[successor features](https://proceedings.neurips.cc/paper/2017/file/350db081a661525235354dd3e19b8c05-Paper.pdf).
Here there is no temporal discount or policy
improvement guarantee.

* Use the same verified compressed practice programs,
  argument and result classes, and read weights as
  in the tree experiment. For every shown example
  of a solution, count all operations in the program
  under the displayed result class. For each operation
  also accumulate the histogram of the whole program's
  input reads, normalized to unit mass. Repeated
  reads count. Assign each request unit weight before
  counting actions. No intermediate replay.
* For a new pair, reweight each operation count by
  the **mean** importance of its associated reads.
  For a read of class c use the ratio of the frequency
  of c in the new input to that in old program reads,
  clipped as before. Treat a constant program as
  having weight one. Normalize to an action distribution.
  Average across pairs and add the same 25% marginal
  smoothing. Divide by the same forecast with unit
  weights. Add half the log ratio to the usual logits.
  This needs one small table of read frequencies
  by operation and displayed result class.
* Check against explicitly weighting intact paths.
  Compare multiplying the read weights instead of
  averaging, counting all arguments instead of actual
  reads, and dividing the previous direct lookup
  forecast by the result-conditional forecast. Also
  ignore result class to test whether a single table
  suffices. The intact path product uses the same
  read factor as the tree model but cannot combine
  parts of different programs.
* Predict that averaging over actual reads retains
  the tree gain. Repeat 10k forward on the same
  excluded training sources. Compare the original,
  planning and each table, checking first programs,
  4+ performance and paired intervals by source.
  Bound probes to these visible inputs. Freeze first
  programs before regrading. Advance at +0.50 solve
  points over original, positive lower 95% bound,
  positive 4+ change, and within 0.20 points of
  planning. Prefer a single table, then mean reads,
  then equal availability, then direct lookup and
  intact products. For a claim about actual reads
  require a positive lower bound over equal
  availability. Confirm the direction at 50k and
  with the stronger solver at 10k before the
  next timing. No tune, dev or test. Prefix
  `d28qj`. 2026-12-30 Pacific.

## Counting reads leaves little of the planning gain

![Replacing planning by direct counts of reads](../reports/learning-value-20261221/counting-reads-for-planning.png)

**Keep the original policy.** With mean read
weights the solve change was +0.29 points
[−0.30, +0.91] vs the original, −0.34
[−0.81, +0.10] vs planning and +0.10
[−0.29, +0.50] vs using every available
argument. No table passed the 10k screen.

| Additional information | Solve | 4+ | Wrong |
|---|---:|---:|---:|
| None | 63.47% | 42.42% | 10.81% |
| Planning | 64.10% | 43.40% | 10.91% |
| Mean over reads | 63.76% | 42.98% | 10.86% |
| Product over reads | 63.27% | 42.56% | 10.96% |
| All available arguments | 63.66% | 43.12% | 11.20% |
| Input and output lookup | 63.86% | 43.26% | 11.06% |
| Reads ignoring output class | 63.71% | 43.26% | 11.01% |

The mean and the tree model both reduced log
loss by 1.16% for operations in verified baseline
solutions at this cap. That agreement did not
extend to the solves. A ratio of direct lookups
was competitive. No claim that reading an
argument supplied specific value beyond having
it available. The comparison gives every forecast
free of charge. Stop before a larger run.

Direct calculation matched the tables, the ordinary
and planning arms reproduced prior programs and
independent regrading passed. Registered in
`6d7f018d`. See `d28qj-frozen.json`,
`d28qj-results.json`, `launch/d28qjcore.py`,
`launch/d28qjgrid.py`, `launch/d28qjscore.py`
and `launch/plot-counting-reads-for-planning.py`.
2026-12-30 Pacific.
