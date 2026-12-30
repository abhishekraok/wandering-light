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
