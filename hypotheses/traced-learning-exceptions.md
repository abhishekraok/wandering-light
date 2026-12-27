# Can mistakes teach a small condition for using a skill?

## Before learning conditions on a successful call

A solver gives substantial search time to operations
that look useful but never appear in its solution.
Can it learn a reason to hold **one** of them back
while preserving every earlier success with that
operation? A missed operation might also have worked.
Delay the call, keep it available and measure the
cost of being too confident.

[Mitchell's version spaces](https://ijcai.org/proceedings/1977/68)
motivate generalizing just enough to retain earlier
positive uses. [TF-Coder](https://arxiv.org/abs/2003.09040)
uses predicted operations to guide enumeration.
Here a condition is a correction to learned
probabilities. It selects its own input coordinate
and bounds from search, unlike adding the same
[random features](traced-nonlinear-prices.md)
to every prediction.

* Take the [single verified practice pass](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k),
  including the library and fitted operation scores.
  Use each request as one positive for each distinct
  operation in the compressed solution. Learn only
  with at least eight positive requests. For each
  coordinate the tightest closed interval retaining
  all these requests defines a candidate condition.
* Pick the condition that catches the largest total
  predicted mass on other requests, weighting each
  by its number of operations. Try just one, and a
  greedy sequence of up to four, discounting only
  once on any violation. Compare choosing by frequency
  of violations alone, choosing random informative
  conditions, and shuffling which requests trigger
  the delay at deployment in an offline diagnostic.
  Do not use a shuffled test input in live search.
  Check preservation of training positives.
* Subtract one log unit on violation before pricing
  and renormalize. No intervention on actions without
  a condition. Use the archived practice run
  `sdv0-s100j` on train mine. Read no dev labels.
  On training tune run 10k and 100k, 10% handcrafted
  joins, lift, cache, delay and refinement. Preserve
  original costs and calls with the rule disabled.
  Use independent grading. On the ordinary solver's
  correct tune solutions also estimate which calls
  the rules would have delayed, how much probability
  they reach and the change in predictive loss.
  Include a stronger two-log-unit delay offline.
* Predict improvement on tune from a single selected
  condition. Require a gain of at least half a point
  averaged across the two caps, a 4+ gain, no loss at
  100k and a lead over random to continue. For a
  benefit from predicted mass require beating
  frequency too. Compare widths by the mean solve
  change, simpler first on ties. For confirmation
  refit within excluded sources, charge for learning
  and inference, and buy extra search for the cheaper
  solver to cover median CPU and elapsed. Require a
  paired lower 95% bound above zero and 4+ gain before
  any transfer to dev. No locked test.
  `knf` in `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.
