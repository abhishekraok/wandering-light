# Can a program learn what to remember without assuming linear updates?

## Before learning how to keep a prediction current

If two histories have the same answer and react
differently to the same item, remembering the
answer alone cannot suffice. A witness to the
problem is also a proposal for a useful question
about the history. For example, to remember whether
an old value will matter after appending zero,
compute what the procedure **would** answer after
zero. Learn how that prediction changes with every
new item. The second update can be as hard as
the first.

This combines [distinguishing continuations](https://www.sciencedirect.com/science/article/pii/0890540187900526),
[nonlinear predictive state](https://papers.neurips.cc/paper_files/paper/2003/hash/72e6d3238361fe70f22fb0ac624a7072-Abstract.html)
and [synthesis of online algorithms](https://arxiv.org/abs/2404.04743).
The [linear approach](traced-learning-predictive-state.md)
can require many coordinates to express a simple
nonlinear rule. The [earlier symbolic learner](traced-learning-updates.md)
could express nonlinear updates but needed help
from other tasks when its memory was insufficient.
Can we combine the advantages?

* Use every varying integer procedure on integer
  lists from the earlier ungraded learner. Same
  inventory and practice as the
  [service comparison](traced-learning-predictive-state.md#the-cost-of-answering-at-every-step).
  Treat each program as a black box. Include all
  procedures in the denominator, even if discovery
  or execution fails on some inputs.
* Use the short practice streams with items in −6
  to 6. For each nonempty prefix and possible
  suffix store the observed answer to their
  concatenation. Try the empty suffix, singletons
  and the short random suffixes used in the linear
  study. Start with the empty suffix only. For a
  given item, count pairs of prefixes with identical
  current predictions and different next predictions.
  Choose the suffix separating most such pairs.
  Prefer earlier suffixes on ties. Repeat if
  necessary, with at most two additional predictions.
  Every added prediction has to be maintained too.
* Learn an update program per coordinate. Inputs
  are current predictions, new item and predictions
  starting with that item alone. The last inputs
  and initialization use only a table of singleton
  states on the alphabet from −50 to 50.
  Use the ordinary equal-price pupil with 25k
  attempts per update and no cross-lesson advice.
  Reject contradictions before synthesis. Keep
  the first fit passing all training transitions.
* Compare storing the answer alone, choosing a
  random available suffix when needed (three seeds),
  and choosing the first available, under the same
  limit. Check how often the state makes an update
  deterministic, the programs actually learned, and
  independent free rollout with no teacher calls.
  Use the same wider selection check as the prior
  service experiment, then freeze before scoring
  new streams with ordinary, constant and alternating
  items. Check every prefix. Compare to restarting
  the earlier frozen linear and singleton machines.
  In a combined solver prefer earlier validated
  machines and use new ones only on the remainder.
* Predict more coverage by learning nonlinear
  transitions than by using only the current answer,
  but less than by linear updates alone. Require
  three additional points above the union of both
  previous methods with at least 98% confirmation
  on newly accepted procedures to test service
  costs. Require beating random and first available
  on fresh recovery to credit suffix selection.
  Also report the contribution of extra state
  separately from having the raw symbol as input.
  Training only, no dev or locked test. Prefix
  `wns` in `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.
