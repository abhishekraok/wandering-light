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

## Predicting future answers recovers updates that a single answer cannot

**The learned state for the square of a sum keeps
the current answer and the answers after appending
1 and −1.** A running sum of 2 or −2 produces 4.
Appending 1 would give 9 or 1. The extra
predictions distinguish histories that otherwise
look identical. The learner chose these suffixes
and found how to update the state. It even learned
the entries needed for new integers using small
programs that increment or decrement and square.

![Predicting continuations](../reports/learning-value-20261221/predicting-continuations.png)

| Approach | Familiar symbols | Also require new symbols |
|---|---:|---:|
| Append raw item | 25.00% | 25.00% |
| Append singleton answer | 42.74% | 42.74% |
| Merge chunks by appending | 41.94% | 41.94% |
| Any of these earlier methods | 42.74% | 42.74% |
| Predict answers to continuations | 53.23% | 53.23% with short probes |
| Same states with learned unary programs | — | 32.26% without probes |

A success predicts **every prefix** on both new
panels at the original scale. The right column
also requires the wider test. Baseline learners
are the earlier counting models. They start from a
correct singleton answer and, except for the raw
append, can still use the teacher on singletons.
All panels require complete answers. Allowing
the earlier coverage rule at the original scale
changed no rate. On 94.35% of functions the
original teacher was defined on every test prefix.

* The new approach adds 18.55 points and loses
  8.06 relative to the union. It reaches 31.67%
  on the earlier contradictory cases. The
  [other approach to hidden state](traced-learning-updates.md#changing-what-the-learner-remembers)
  already recovered 36.67% on different panels.
  How much the two overlap remains to be checked.
* Each axis of the initial table uses all the
  practice integers as singletons and 20 random
  lists of length two to five. An incomplete
  response ruled out 4.84%, too large a rank
  41.13% and a failed practice rollout 0.81%.
  All remaining models passed at the original
  scale and with short probes on the larger
  alphabet. They required a different amount
  of information from the earlier methods.
  Total work has yet to be compared.
* To dispense with probes on new integers, the
  learner recovered 62.81% of distinct unary
  response functions in practice. All required
  functions were available for 33.87% of the
  original procedures. Confirmed recovery was
  32.26%, including 13.71% beyond the union of
  the earlier approaches. Among equal practice
  columns checked on the wider inputs none
  diverged from one another. Programs fitting
  them could still be wrong. For instance the
  learner used a power of two followed by its
  logarithm for the positive part of an input.
  This trick has limited range on the machine.

The construction deals with exact integers and
small finite tables. It has no correctness proof
for further lengths or symbols. See
`launch/response_basis.py`, `launch/wax.py`,
`wax-windows.log`, `wax-results.json` and
`launch/plot-predicting-continuations.py`.
2026-12-27 Pacific.

### Before sharing transition programs

One entry in a transition table can be x for
an even x and zero otherwise. Another might
require adding two to that. The first fit was
found in practice while the second was missing.
Use [the rule learned from grids](traced-learning-analogies.md#all-the-confirmed-rules-are-the-same)
to make these the **same lesson**.

* Hold the extracted states fixed. Compare the
  original unary search with sharing a previously
  successful fit for any otherwise missing column
  differing only by a constant. Prefer earlier
  successful fits. Then center every column at
  its first value (the input 0) before learning
  and share across equal centered vectors. Restore
  its constant when computing an entry. Compare
  also normalizing by the signed greatest common
  divisor of differences, positive at the first
  nonzero training coordinate. Use this fixed
  sign convention without searching over signs.
* Count the actual work for all entry searches.
  Use the earlier settings for each distinct lesson.
  Require the old search to reproduce its original
  fits. For centered and scaled learners also
  keep the full earlier attempt allowance per
  entry **before** merging by pooling the sum of
  their limits within each group. This gives
  larger groups more opportunities. The primary
  comparison keeps the same limit for a group as
  for a single lesson. Never choose on the test
  inputs. Report any loss of distinct behaviors
  when merged.
* Check new length 16 streams over −50 to 50,
  new streams on the original alphabet and a
  stress test over −100 to 100 of length 24.
  Require every prefix correct. Predict at least
  five more points on the wide test and fewer
  attempts than the original by centering without
  reinvestment. Check the stress test separately
  in case the reference programs fail there.
  These remain comparisons of learning, with
  no speed claim. Prefix `way`. 2026-12-27 Pacific.
