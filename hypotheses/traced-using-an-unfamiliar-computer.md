# How far can a solver get with a menu of unfamiliar calls?

## Before learning how to call, combine and undo the operations

**Can the learning system recover most of
the benefit of a programmer's advice?** [Short
experiments identify input types](traced-discovering-signatures.md#varying-each-argument-exposes-accidental-success)
and [playing with small values teaches backward
steps](traced-learning-without-requests.md#the-rules-help-when-solving-the-new-question-2026-12-25-pacific).
[Execution cost](traced-learning-prices-without-requests.md#operation-cost-predicts-time-better-than-usefulness)
alone makes a poor substitute for relevance.
Combine the first two discoveries with learning
from verified solutions. Withhold the identities,
prices, signatures, symmetries and backward
rules at once. Find out what advice is still
worth giving.

* Shuffle the ordinary lifted menu and give
  the calls anonymous IDs. The learner knows
  that inputs are integers or lists, calls
  take up to two arguments and return a single
  value on success. Keep access to the same
  input reads, wiring operators and verifier.
  The implementation can store, compare,
  compose and execute bodies. No decisions
  from their text, lengths or original names.
  This measures transfer to a hidden interface
  for familiar primitives, not a new machine.
* Use the preceding small type panel, taking
  the argument pattern with the highest
  success rate. Require at least four distinct
  successful unequal pairs, with no disagreement
  on swapping including failures, to skip a
  repeated ordering of like arguments. Use
  the same direct inverse learner on self-made
  data, with equal prices. Freeze everything
  before real requests. Check predicted types
  against declarations and symmetry on a
  fresh product of inputs. Report observed
  mistakes without resetting to the declarations.
* Fit action prices by PCG and learn 96
  functions on verified non-tune training.
  Use equal prices at first and for fallback.
  Use 100k practice and 100k tune, selective
  checks in practice and ordinary grading
  on tune. Charge discovery, practice, fit,
  deployment and grading. Regrade separately
  and verify action and rule availability.
  No dev or locked test.
* Compare learning on the discovered interface
  with learning using declarations and the
  hand-written backward steps at equal prices.
  Compare also to restoring expert prices in
  practice. Give every method the same
  shuffled IDs. Measure no learning on each
  interface, plus learning on the discovered
  one without backward steps in deployment.
  Restrict the latter comparison to forward
  search at the same overall cap. Use the
  first shuffle for a screen. If the learned
  interface gains at least five points over
  using it without learning, three points
  from using the inverse rules and stays within
  two points of learned search with declarations
  at equal prices, try more shuffles on excluded
  sources. Compare at paid limits there before
  claiming any advantage. Prefix `d28lh`.
  2026-12-29 Pacific.

## The solver recovered the interface but still needed search advice

![Learning a menu from scratch](../reports/learning-value-20261221/learning-a-menu-from-scratch.png)

**Practice works after the solver discovers
how to use anonymous calls.** With
the discovered interface, training raised tune
solves from 60.82% to 69.07%, a gain of 8.25
points [+3.18, +13.31]. The price of practice
is substantial. This compares at equal search
limits. It does not establish a gain at equal
total cost.

| Starting information | Practice | Tune before training | Tune after training | 4+ after | Wrong after |
|---|---:|---:|---:|---:|---:|
| Expert | 69.90% | 67.70% | 74.57% | 67.26% | 18.90% |
| Declarations and equal prices | 62.01% | 60.82% | 71.48% | 62.83% | 21.31% |
| Discovery and equal prices | 62.98% | 60.82% | 69.07% | 59.29% | 21.65% |

* Before any requests, the learner recovered
  100% of input signatures and 100% of
  declared symmetries. It also detected that
  the equality predicate could take its inputs
  in either order. Every predicted symmetry
  agreed on the independent product of inputs.
  The machine's real operation bodies were
  available to the interpreter and compiler.
  The learner used its own calling conventions
  and inverse proposals.
* Forward search after the same learning scored
  68.04%, with 57.52% on 4+ and 17.53% wrong.
  Using learned backward steps added only 1.03
  points [−0.35, +2.64]. The combined procedure
  still lost 2.41 points [−4.73, −0.33] to
  starting with declarations and handwritten
  inverses. It saved 18.36% CPU and 7.93% elapsed
  against that control. Differences in practice
  as well as deployment can contribute to the
  gap. The same discovery and training cost
  45.76% more CPU and 70.49% more elapsed than
  when also given expert prices. Keep the
  expert control. Skip the proposed confirmation.
* One shuffle, tune only. Paired 95% intervals
  by source with the interface held fixed.
  Type and swap checks, inverse alignment,
  action availability and independent regrading
  passed. The supplied operations, synthetic
  value families and question features are
  still specific to this system.
* Registration `29316ec3`. In
  `checkpoints/learning-value-20261221/`
  see `d28lh-discovery.json`, `d28lh-results.json`,
  `d28lh.log`, `launch/d28lhgrid.py`,
  `launch/d28lhdiscover.py`, `launch/d28lhentry.py`,
  `launch/d28lhcell.sh`, `launch/d28ksprobe.py`,
  `launch/intrinsic.py` and `launch/projectdisc.py`.
  2026-12-29 Pacific.
