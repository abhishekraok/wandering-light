# Does a useful intermediate have to be a likely answer?

## Before separating continuing from finishing

A search that has learned to do useful work
often still tries to finish a program with
that same work. A step that makes a good
answer can also be an expensive distraction
if it becomes an input to everything else.
Can search learn this distinction cheaply?

[Earlier work](traced-learning-goal-tests.md)
tried a menu of last steps on misses.
[Delaying by inferred type](traced-learning-completion-costs.md)
saved attempts on shared solutions but cost
execution time. Here price **each step twice**,
once as the end and once for reuse. Pay for its
execution only once. The second price changes
the cost of reaching every later expression.
This borrows the idea of accounting for work
outside a fragment from [Klein and Manning](https://aclanthology.org/N03-1016/).
There is no optimality claim for a capped search
with merging and backward jumps.

* Keep the [one-pass solver](traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
  with selective verification at 100k, 96
  learned functions, PCG, deferred evaluation
  by type, caching and 10% refined backward
  search. In the compressed verified paths,
  count how often each operation is the root,
  ignoring reads. Estimate the chance of ending
  per operation by shrinking toward the pooled
  ending rate with four observations of prior
  weight. Multiply the existing conditional
  probabilities by this chance and renormalize
  for the final operation. For interior steps
  use its complement. Keep the same rounding,
  limits and input-copy cost.
* Schedule a proposal using the sum of its
  children's interior prices plus its ending
  price. Cap that last price by its interior
  price plus the cheapest consumer across
  both price lists minus one. Then even a step
  delayed as unlikely to finish is screened
  before it could serve another step. Accept
  matches when screened. File any other result
  for reuse at the interior price. Use ending
  prices for the last operation of backward
  search as well. Check that setting the two
  prices equal recovers original decisions,
  work and submissions. Check a delayed child,
  a child screened ahead of its reuse price,
  and a binary call.
* Compare using both prices, changing only
  endings, changing only interior costs, and
  shuffling the ending rates among operations
  of the same signature (seed 0). Also estimate
  the two conditional distributions directly
  from the same paths with separate regularized
  fits to terminal and interior action counts.
  The last comparison asks if the role of an
  operation depends on the problem. Match
  features, optimizer and regularization.
* Start on training tune at 10k and 100k.
  Predict fewer attempts to shared correct
  answers and a gain for the two-price learner
  on longer tasks. Advance on at least one
  point with higher 4+ on either budget and
  no more than half a point lost overall on
  the other, or a 10% saving on both search
  clocks with no loss at either limit. Compare
  mistakes and independently grade submissions.
  Compare against shuffling before attributing
  gains to the roles. Fit time excluded here.
  For any survivor, refit on excluded sources
  and cover complete job CPU and elapsed with
  longer control search before considering a
  frozen dev comparison. Require a positive
  paired lower bound by generating program
  and no 4+ loss at covered cost. No locked
  test. Prefix `d28bv` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A cheaper route to shared successes saves little overall

**Keep one price per step.** At 100k, fitting both
roles separately saves 19.64% of attempts and
11.95% of search CPU on the requests where both
the original and that variant succeed. The same
comparison at 4+ saves 25.16% of attempts and
21.37% of CPU. But shared successes account for
just 23.35% of original search CPU overall.
The separate fits gain on 1.37% of requests and
lose on 1.72%. They leave total CPU nearly
unchanged even before charging for fitting.

| Training tune | 10k solve | 4+ | Wrong | 100k solve | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Original | 71.82% | 61.06% | 15.81% | 74.91% | 67.26% | 17.87% |
| Both roles from counts | 72.16% | 61.06% | 15.46% | 74.91% | 66.37% | 17.87% |
| Shuffle rates within type | 71.48% | 59.29% | 15.81% | 75.26% | 67.26% | 17.18% |
| Adjust endings | 72.51% | 61.06% | 15.12% | 75.26% | 67.26% | 17.18% |
| Adjust reuse | 71.82% | 61.06% | 15.81% | 75.26% | 67.26% | 17.53% |
| Separate predictors | 70.79% | 61.06% | 16.84% | 74.57% | 69.03% | 17.87% |

| Change at 100k | Attempts on common successes | All attempts | Executions | Search CPU | Summed time |
|---|---:|---:|---:|---:|---:|
| Both roles from counts | −3.57% | −0.20% | −2.27% | −3.93% | −4.18% |
| Shuffle rates within type | +0.61% | +1.05% | −0.32% | −2.43% | −2.24% |
| Adjust endings | −2.37% | −1.12% | −1.82% | −1.42% | −0.55% |
| Adjust reuse | −1.66% | +0.00% | −1.62% | +1.25% | +1.24% |
| Separate predictors | −19.64% | −0.42% | −3.49% | −0.16% | −0.00% |

* The common successes depend on the comparison.
  At 10k the largest CPU and time savings were
  6.89% and 7.02% from adjusting endings. Single
  timings. No variant met the solve or time screen.
  The 100k gains from changing one role matched
  shuffling, which also gave the same 4+ result.
* The first synthetic check omitted the required
  backward allowance. Correcting that invocation
  passed the scheduling checks. The unchanged
  costs reproduced every decision, execution
  count and submission at both caps. All
  independent regrades agreed. The standard
  PCG fit matched the practice archive exactly.

[Figure](../reports/learning-value-20261221/end-or-reuse.png).
See `launch/d28bvsrc2.py`, `launch/d28bvfit.py`,
`launch/d28bvlive.py`, `launch/d28bvcell.sh`,
`launch/d28bvgrid.py`, `d28bvsmoke.log`,
`d28bvcheck.log`, `d28bv-results.json`,
`d28bv100000-direct.rows.jsonl` and
`d28bv100000-stock.rows.jsonl`.
2026-12-29 Pacific.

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

### How this follows the earlier tune comparison

The earlier [tune result](#a-cheaper-route-to-shared-successes-saves-little-overall)
already tried separate fits. I found that
record after registering this follow-up in
`98b963c5`. It reduces my expectation of
a gain from full separation. The additional
questions here are whether shrinking the
two fits toward the shared learner helps,
and whether the effect transfers to excluded
sources with the learned early check. Keep
the original predictions and criteria above.

The first attempt stopped during cost checking
before any fold was frozen. A diagnostic repeat
isolated the base solver's immediate returns
of an input. Those happen before entering
the search loop, so the recorded search
layer is zero. Keep the charge of 3 for
reads inside expressions and check direct
returns separately. 2026-12-30 Pacific.

## Blending roles saves executions on excluded sources

![Two prices on the combined learner](../reports/learning-value-20261221/giving-calls-two-prices.png)

**Keep the shared learner.** The equal blend
reduced executions by 4.47%, 5.81% and 2.70%
at 10k, 50k and 200k. The random-role blend
increased them by 2.23%, 1.28% and 2.97%.
Even with the extra fits free, the solve-rate
difference between these blends was uncertain.

| Change for the blend in points | 10k | 50k | 200k |
|---|---:|---:|---:|
| vs ordinary | +0.68 [−0.05, +1.41] | −0.19 [−0.85, +0.48] | +0.19 [−0.39, +0.78] |
| 4+ vs ordinary | +1.12 [−0.29, +2.62] | 0.00 [−1.38, +1.38] | 0.00 [−1.24, +1.27] |
| vs random roles | +0.10 [−0.58, +0.78] | −0.44 [−1.02, +0.14] | −0.19 [−0.91, +0.53] |
| vs adjusting by role frequencies | +0.34 [−0.29, +0.98] | −0.29 [−0.88, +0.29] | +0.24 [−0.38, +0.85] |

* On shared correct answers, attempts fell
  5.19%, 7.06% and 1.55%. Across all requests
  they fell 3.47%, 3.87% and 0.69%. At 200k,
  changing reuse alone reached 77.55% and
  65.59% at 4+ versus ordinary 77.30% and
  64.89%. Fully separate fits reached 77.69%
  and 64.19%. No method qualified for timing.
* The cap on the final price affected
  6.51% of blended prices after 20k practice
  and 7.26% after 100k, averaging folds. Under
  full separation the shares were 19.43% and
  20.90%. Matched the ordinary solver's attempts,
  executions, prices and proposals. Reconstructed
  returned expression costs before any indexed
  or affine packaging, checked input returns
  separately and regraded all frozen proposals.
  Paired 95% intervals by source. No tune, dev
  or test.
* Registered in `98b963c5`, consolidated in
  `ec37d16f`. See `d28rw-frozen.json`,
  `d28rw-results.json`, `launch/d28rwcost.py`,
  `launch/d28rwrerun.py`, `launch/d28rwgrade.py`
  and `launch/plot-giving-calls-two-prices.py`.
  2026-12-30 Pacific.
