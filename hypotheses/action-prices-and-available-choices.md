# How do predicted action counts become a search policy?

## Before conditioning on where a decision can be made

A rare operation can be the obvious thing to do once
its input exists. An [action predictor](../experiments/search_prices.py)
trained on every step of past solutions estimates
how often each action occurs in an answer. Charging
−log p for **every occurrence** makes the solver
pay once for reaching an unusual kind of state,
then again because the actions available there are
themselves rare.

Try treating the predicted frequencies as expected
visits in a path through a graph. Divide by expected
visits to each state to turn them into a policy.
This is different from changing the model or
[simulating competing programs](traced-learning-from-search-boundaries.md#counting-possible-programs-nearly-matches-executing-them).
First test chains with declared argument and result
types. Then consider trees, where operations can
require several earlier computations.

For each request, let f(e) be the estimated share
of all operation calls accounted for by e.
Use the same learned price logits, normalized across
all actions. Estimate end mass h as the reciprocal
of the mean length of earlier submitted paths.
For each type t define

    out(t) = sum f(e) leaving t + h if t is the goal type
    in(t)  = sum f(e) entering t + h if t is the start type

The additions account for ending and starting the
path respectively. Actual counts obey in = out at
every vertex. With exact balanced predictions,
using f(e) / out(source) to go forward or
f(e) / in(destination) to go backward gives the
same path preferences. The product of their ratios
telescopes to a factor depending only on the
endpoints. A shortest remaining type cost preserves
this equivalence for partial paths as well.
Predictions need not balance. Rounding and
clipping break the equivalence too.

* Use the [typed list stream](traced-preserving-distinctions.md#both-search-directions-benefit-from-rejecting-lost-distinctions)
  in the first order with learned inverses and
  pruning lost distinctions after the equal-price
  12.5% start. Refit from the learner's own answers
  each time the prefix doubles. Keep the 256-call
  limit, including failures and reverse probes.
  Freeze all submissions before loading reference
  distances. Replay answers, count all calls at
  execution, and reproduce the original results.
* Compare ordinary probabilities to normalizing
  over actions leaving the current type, including
  the option to stop at the goal type. Use the same
  prices for ordering both directions. Compare also
  conditioning on the destination, splitting the log
  correction equally between source and destination,
  and applying half of each of these corrections.
  Controls remove the terminal mass, replace type
  mass by its geometric mean under f, or shuffle the
  forward log adjustment across actions at seed 0.
  The latter two retain the stop mass before changing
  the adjustment. Apply the usual factor two, round
  and clip to [3,24]. No paths are filtered by price.
  Track forward depth. After the [restart failure](learning-where-to-restart-search.md#the-unrestricted-priority-update-exhausted-memory),
  stop expanding a forward prefix of length eight
  in all methods. Keep replay of inverse suffixes.
* Check flow balance on actual solutions, discrepancy
  in predictions, telescoping with shared vertex
  masses, and disagreement between price rules
  before and after rounding and clipping. Predict fewer calls
  per solve for the forward rule, especially on long
  requests. Proceed to changed goals and a timing
  test at a gain of at least 0.75 points overall,
  positive source-paired 95% lower bound, positive
  4+ change and fewer calls per solve. Prefer full
  forward, backward and split in that order, then
  half. To credit conditioning require a lead over
  both the common shift and shuffling. No traced
  dev or locked test. Prefix `d28ri` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.

## Local prices hurt on input types and tie on output types

![Action frequencies, solves and costs per solution](../reports/learning-value-20261221/prices-at-a-choice.png)

**Keep the global prices.** Dividing by predicted visits
to the input type lost 2.02 points [−2.93, −1.17]
overall and 2.52 [−3.69, −1.34] on reference paths
of at least four steps. Calls per solution increased
6.47%. Removing the prediction of stopping still
lost 1.38 points overall [−2.18, −0.59].

| Adjustment | Solve | 4+ | Later | Calls per solve |
|---|---:|---:|---:|---:|
| None | 43.14% | 15.11% | 44.92% | 100.00% |
| Source | 41.12% | 12.59% | 42.61% | 106.47% |
| Destination | 42.77% | 14.95% | 44.50% | 101.63% |
| Split | 42.50% | 14.36% | 44.19% | 102.55% |
| Source, half | 43.03% | 15.03% | 44.80% | 100.57% |
| Destination, half | 43.19% | 15.28% | 44.98% | 99.98% |
| Split, half | 43.19% | 15.11% | 44.98% | 100.09% |
| Source without stop | 41.76% | 13.77% | 43.34% | 104.88% |
| Common shift | 42.02% | 14.11% | 43.65% | 103.59% |
| Shuffled | 38.94% | 11.25% | 40.12% | 114.75% |
| Common shift, half | 42.29% | 14.44% | 43.95% | 102.53% |
| Shuffled, half | 42.18% | 14.19% | 43.83% | 103.30% |

* Half of the destination adjustment beat the
  corresponding shift by 0.90 points [0.32, 1.49]
  and shuffle by 1.01 [0.05, 1.97]. Both controls
  hurt. Against ordinary prices the gain was only
  0.05 [−0.48, +0.59]. Later excludes the first
  12.5%. The paired intervals use starting inputs,
  in one order only. No timing comparison.
* Measured on the ordinary trajectory, the two
  predicted visit distributions disagreed by 26.27%
  total variation on average after allowing for
  starting and stopping. Forward and backward
  conditional prices differed on 100.00% of
  actions before rounding and 76.63% after rounding
  and clipping. The algebraic checks concern
  **shared** visit masses. They hold on actual paths.
  They need not hold for two separately normalized
  sets of predictions.
* The forward depth bound blocked expansion on
  0.48% of ordinary requests. Programs and charges
  still matched the unrestricted ordinary archive.
  Counted all primitive calls and replayed answers
  independently. Registered in `4704bf1b`. See
  `d28ri-results.json`, `d28ri-frozen.json`,
  `launch/d28ricore.py`, `launch/d28rigrid.py`,
  `launch/d28riscore.py` and
  `launch/plot-prices-at-a-choice.py`.
  2026-12-30 Pacific.
