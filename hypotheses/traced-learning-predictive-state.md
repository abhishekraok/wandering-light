# Can programs learn what to remember by predicting the future?

The [same present answer](traced-learning-updates.md#different-answers-can-use-the-same-update)
can lead to different next answers. Previously
we [borrowed hidden summaries](traced-learning-updates.md#changing-what-the-learner-remembers)
from other procedures. Try a route that needs
only a single black box. Remember what it **would**
return on a few short continuations. Use extra
queries during learning to discover which future
predictions to keep.

Use the prefix and suffix table behind
[extraction of weighted automata by Ayache,
Eyraud and Goudian](https://proceedings.mlr.press/v93/ayache19a.html).
Here we use exact rational algebra on integers,
test the entire computation, and try to learn how
transitions vary with the symbol by program search.
A tiny illustration for a sum is the state
(sum now, sum after appending 1). Their difference
is the constant one. This lets a linear transformation
on those two coordinates add any fixed number.

## Before learning states on ungraded programs

* Use the same population as in [the chunk
  experiment](traced-learning-to-merge-answers.md).
  Each teacher is an earlier submitted program or
  a retained skill, taking a nonempty integer list
  to a varying integer. Ignore names and bodies
  during inference. Score over the entire
  population, including discovery failures.
* Make a table of answers F(p ++ s) on prefix
  and suffix lists, with ++ denoting concatenation.
  Try every singleton from −6 to 6 and seeded
  additional short lists on each axis. Put the
  empty suffix first. Require complete answers.
  Keep a nonsingular submatrix H spanning that
  table, retaining the empty suffix. Stop if it
  needs more than six coordinates.
* For each symbol x between −6 and 6, ask for
  M(x) = F(p ++ [x] ++ s) at the selected pairs
  and initial answers F([x] ++ s) on the chosen
  suffixes. Start at these initial answers and
  update the row of predictions by multiplying
  by H⁻¹ M(x) on the right. The first coordinate
  predicts the new answer. Reject nonintegral
  states. This assumes the observed linear
  dependence extends to new inputs. Check every
  prefix on the earlier practice streams. Freeze
  tables that agree throughout.
* Evaluate every prefix of new length eight and
  16 streams on the same alphabet. Compare with
  the earlier append rule on raw items, append
  using singleton answers, and arbitrary merges.
  Compare on the same streams under free rollout.
  Keep unavailable results as failures. Separate
  gains on the earlier contradictory routines.
  Expect at least 10% overall and look for five
  additional points beyond the union of the three
  earlier methods. Report the effect of their
  coverage constraints.
* The finite alphabet alone could be enough to
  get an interesting result. Also test length
  16 with items up to magnitude 50. Compare
  querying the teacher on the same short contexts
  for each **new** symbol with synthesizing the
  initial values and entries of M(x) as unary
  programs learned solely from −6 to 6. Merge
  identical lessons by observed values. Use
  [counting with counterexamples](../experiments/traced_fragments/teach.py)
  without adding entries to the vocabulary, cumulative limits 2k, 7k
  and 25k. Frozen programs get no access to the
  teacher on new symbols. Ask if this retains
  at least half the coverage on the familiar
  alphabet. Report any cases where identical
  practice behavior hid a difference.
* This asks whether the algorithm can be
  learned. Price discovery and service separately
  before claiming efficiency. No benchmark grades
  or changes to the solver. Prefix `wax` under
  `checkpoints/learning-value-20261221/`.
  2026-12-27 Pacific.
