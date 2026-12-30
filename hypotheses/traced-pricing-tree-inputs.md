# How should an action model price the inputs of a computation?

## Before separating operation likelihood from paying for reads

The [competitor correction](traced-learning-from-search-boundaries.md)
compares a predicted distribution over actions with
the distribution of calls actually tried. Actions at
the same price may face very different competition
depending on how many arguments they take. There is
a simpler reason to care about that difference.

The [training counts](../experiments/traced_fragments/library.py)
omit input reads. The [search](../experiments/traced_fragments/search.cpp)
charges 3 per read. Write R for their count in a
tree, and k(w) for the number of arguments of each
non-read operation w, including 0 for a constant.
Counting edges gives

    R = 1 + sum over operation occurrences of (k(w) − 1).

Thus the fixed read charge adds 3 per binary action
and effectively discounts a constant by 3 relative
to a unary action. This is true in the compressed
vocabulary as well. To change the read charge from
3 to r, add (r − 3)(k(w) − 1) to each operation
price. This leaves a constant 3 − r per completed
tree before rounding and clipping. It only models
the *order of complete forward trees*. It need
not reproduce the execution of a different
enumerator with other tie breaks, retained states
or a backward search.

* Verify both identities on compressed practice
  paths. Fit an offset and a slope on k − 1 to
  the continuous price changes learned from
  [64 attempts on each earlier problem](traced-learning-from-search-boundaries.md#brief-searches-on-every-problem-keep-most-of-the-improvement).
  Use verified practice requests and weight
  operations by the original action probabilities.
  Report the slope and variance explained. This
  describes the earlier update, with no fitted
  slope used in the new model.
* Reuse 20k practice and the same fitted models,
  features, functions and stopping rules. Before
  clipping and rounding try r equal to 0, 1.5,
  4.5 or 6 alongside the original 3. My prediction
  is that paying less per read improves 4+,
  especially at 10k. Also try r = 2 log m, the
  cost of choosing uniformly among the m input
  positions. This keeps a charge when there really
  are more choices. Use the first shown input.
* Separately learn a single parameter q, the
  fraction of all nodes that are reads in compressed
  verified programs. A grammar that first draws
  whether to use an input would give every action
  a surcharge u = −2 log(1 − q), and price each
  read at −2 log q with another 2 log m for its
  position. Compare this model with the surcharge
  alone and with omitting the position price. This
  ignores type compatibility and correlations
  between reads. No new executions or grades to fit.
* Freeze the combined solver at 10k and 50k on
  excluded training sources before regrading.
  Reproduce ordinary answers and charges. Report
  solve, 4+, wrong, attempts and paired differences
  by generating program. Require at least +0.50
  points at either limit with positive lower bound,
  positive 4+ change there and no loss over 0.25
  points at the other. Prefer constant prices in
  order of increasing distance from 3, cheaper read
  first in ties, then surcharge alone, uniform
  positions, grammar without and with positions.
  Require a fresh whole-job cost comparison and
  confirmation on training tune before dev. No
  dev or locked test here. Prefix `d28ra` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
