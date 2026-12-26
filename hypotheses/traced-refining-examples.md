# Can the solver learn which distinctions to make on demand?

## Before refining example sets, 2026-12-25 Pacific

**A small observation can be enough until a counterexample
proves otherwise.** Every shown example separates programs
that could otherwise share a single value in the chart. On
the other hand, many programs can already be distinguished
or eliminated on the cheapest observations. Start a problem
using a coarse equivalence. If an answer fails an unused
shown example, make that example part of the definition of
equivalence and try again. Learn which examples are useful
from the disagreements. This follows the general idea of
[abstraction refinement](https://arxiv.org/abs/1710.07740).
Here there is no abstract interpreter or additional oracle.
A request supplies all the observations.

[Choosing a fixed subset](traced-open-search.md#selection-on-traced-dev)
saved time against an eager solver. Training a selector cost
more than one deployment saved. The current solver already
delays evaluation and includes [backward steps](traced-learning-without-requests.md).
Most proposals only see the cheapest example during a screen.
For a win we need to save on the remaining work without
merging away too many useful programs.

* Use the corrected student on tune, 10% handwritten joins,
  lifted words, delayed evaluation and caching. Keep prices
  based on the complete request constant throughout. Use the
  shortest two or three pairs by combined serialized size.
  Compare with preferring distinct outputs, taking the original
  order, and using long pairs first. Include one or four
  active pairs as extremes. Test at 10k and 50k. Verify **all**
  other shown pairs before returning. A rejected fit can trigger
  a restart with just the failed pair added, a restart on every
  pair, or abstention as a diagnostic. Count every restart and
  extra replay against the same budget. Run ordinary independent
  grading. No hidden examples or task metadata enter search.
* Record rejections, repairs, changes to the search at 4+ steps,
  and both CPU and elapsed. Check all-pairs parity on stock
  search. Expect that growing the subset helps most on longer
  programs. A miss can have lost a useful intermediate through
  a collision without ever getting a chance to refine it.
* If a subset can save 15% of solver CPU with at most two points
  lost, learn to choose the observations from **existing** paid
  training trajectories. Replay the successful intermediate
  expressions on the shown pairs. Estimate which examples
  distinguish an intermediate from other available values or
  expose failed fits and how much they cost. Start with a
  linear rule. Distinguish the effect of the learned order from
  the effect of refinement. Charge the extra fitting and replay.
* Require at least 10% less solver CPU at equal or better
  solve rate with both whole-job clocks reduced, or an extra
  point with positive 4+ and at most half a point lost at the
  other cap. Confirm on excluded training source groups after
  refitting there. Give the cheaper solver additional attempts
  in steps of 25%, 50% and 100%, then double until covering
  both median costs, including training. Only a positive
  paired result warrants registering a dev test.

Evidence in the main checkout under
`checkpoints/learning-value-20261221/`. No locked test.
