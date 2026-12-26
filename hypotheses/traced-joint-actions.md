# Can search learn that some actions belong together?

## Before fitting, 2026-12-21 Pacific

Our [price model](traced-counterexample-teacher.md) learns
the frequency of individual actions conditional on the
request. It might find two different algorithms plausible,
assigning a low cost to hybrids that rarely work. Try
learning the distribution of a whole solution. Related work
on [learning context for code](https://proceedings.mlr.press/v48/bielik16.html)
and [bottom-up search](https://arxiv.org/abs/2203.10452).
Local context was [expensive](traced-expression-grammar.md).
A single shared choice for the entire solution might be
an affordable source of context.

* Learn a small mixture of action distributions from the
  verified, compressed training solutions. Fit a departure
  from the conditional logits for each component and a
  distribution over components given the question. The
  probability of a path, conditional on its length, is
  the average product of action probabilities weighted by
  the component probabilities. Use two, four or eight
  components, with shrinkage toward the original prices.
  Try with and without conditioning the mixture weights on
  the question. Exclude reads as in the original model.
  No new search or synthetic labels for learning. Also
  test a simple alternative using the co-occurrence of a
  predicted action and its neighbors in the action counts.
  Compare held-out path log likelihood across source groups
  within training. Do not select on dev.
* At search time use the cheapest complete encoding across
  a small menu of price tables, charging for selecting a
  table once. Approximate the log sum by its largest term.
  Keep the combined table of discovered values and the
  original attempt cap. Each candidate gets executed at
  most once across tables. The first representative of a
  column can cost more under another table. Keep this
  compromise explicit. Leave the final joins with their
  original operation price. Inspect work contributed by
  each table. Verify repeated identical tables against the
  usual solver for path, work, and grade.
* Include the ordinary model, a single predicted component,
  all components collapsed to a single word distribution,
  and equal-probability or permuted alternatives for any
  winner. For a menu keep the original and up to three
  high-weight components. Try bias zero, twice the
  negative log of the component weight, or a flat two.
  Try scaling deviations by half or leaving them intact.
  Match training labels, penalties, schedule and inference
  costs in the comparison to shuffled controls.
* Predict a reduction in held-out path loss, especially on
  longer expressions. Test tune at 10k and 50k attempts
  with delayed evaluation, cached calls, lifted functions
  and 10% joins. Advance for at least one percentage point
  in either, positive 4+ there and no loss above half a
  point at the other, or 15% lower CPU and elapsed and
  equal or higher scores. To credit mixtures, require a
  lead over the best single table. Give cheaper controls
  25%, 50% or 100% more search until both clocks cover.
  Repeat close timings in rotated order. Require positive
  intervals on held-out source groups and independent
  regrading before registering dev. Include learning in
  first-use costs. No training on tune or dev. No test.

Evidence and experimental sources in
`checkpoints/learning-value-20261221/` in the main checkout.

## Is the set of actions in a whole path more predictable?

On verified first fits of the frozen 50k search, outside
the source groups used to train each policy, negative log
likelihood changes as follows. Lower is better. Word order
is ignored. A longer reference has 4+ steps. The final
column uses paths with at least three calls, excluding input
reads. The diagnostic uses the searcher's paths. It can
reward learning its own biases.

| Estimator | Overall | Longer reference | Longer path |
|---|---:|---:|---:|
| Conditional mixture of eight | −0.95% | −0.73% | −0.43% |
| Same, half the logit change | −0.88% | −0.81% | −0.59% |
| Same, collapsed into one table | −0.81% | −0.80% | −0.22% |
| Conditional mixture of two | −0.65% | −0.17% | −0.69% |
| Unconditional mixture of four | −0.50% | −0.27% | −0.89% |
| Pairs, shrinkage 64, half change | −0.09% | +0.05% | −0.88% |

The first fit has a small overall advantage over collapsing
its components. The benefit on longer references is
uncertain. Initialize component offsets from a centered
normal with standard deviation 0.45, optimize full-batch
likelihood with Adam for 120 steps using L2 penalties
0.5 or 2 on the offsets, 16 on the mixture predictor.
Use the sharper models (0.5) above on tune. For pairs,
condition on each of the four most likely actions,
using smoothed log ratios of conditional to marginal
counts. The best setting on path likelihood used 64
pseudo-observations. Check the half change.

See `launch/{fit-plan-pl.sh,planfit.py,plandiag.py}`,
`pl{0,1,2,t}.npz` and `pl-loss.json`. These fits overlapped
an independent check. No timing result from them.

## Joint prices did not improve live search, 2026-12-25 Pacific

Changing the score of a training path did not reliably
change which problems were solved. The best equal-budget
tune score at 10k was the original 71.48%. At 50k,
offering the original price table and the most probable
component of the conditional eight-way model reached
74.23%, vs 73.88% originally. The change was 64.60% to
65.49% on 4+ steps. At 10k the same model gave 71.13%.
Giving the original table 25% more attempts reached 71.82%
and 74.57%. None met the advancement criteria.

In that 50k mixture the original table produced 73.20%
of proposals and the alternate produced 26.80%. The alternate
delivered a correct answer on 15.12% of requests. With the
next most probable component also available the work split
was 71.29%, 26.76%, 1.95%. Accuracy was the same. Identical
tables reproduced the original search paths, proposals,
executions and grades exactly. Independent grading agreed.

See `launch/{planned-trial-plan-pla.sh,planvm.py,extra-checks.py}`,
`pla{10,50}-proof.json`, `pla{10,50}-*.rows.jsonl`,
`audit-pla{10,50}.json` and `extra-checks.json`.
