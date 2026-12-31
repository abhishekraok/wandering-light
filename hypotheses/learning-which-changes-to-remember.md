# Can a learner discard examples and remember what changing its mind would cost?

## Before saving the response to each possible edit

The [learner for Python functions](learning-shared-functions-from-tests.md)
predicts the effect of an edit by running
competing implementations inside a program.
Usually it keeps the whole program and its
tests in case other parts later change.
Can it consolidate the experience into a
table with one signed number per alternative?

This is related to [elastic weight consolidation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/)
and [synaptic intelligence](https://proceedings.mlr.press/v70/zenke17a.html).
Here the learner can directly test the effect
of a discrete change. Two equally distant
substitutions can have opposite consequences.
There need be no preference for the current
choice if the old results did not depend on it.

* After each batch, for each name and
  implementation, add the change in tests
  passed by switching to it while holding
  other names fixed at the last assignment.
  Recalculate for that assignment if necessary.
  Discard all the tests and their inputs.
  When trying a change later, add the stored
  score of the proposed function less the
  stored score of the current function. This
  difference is exact for a single unresolved
  name. It can be stale when other names
  change. Do not assume votes are independent.
* Use the [multi-call discovery streams](learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them)
  with full and unreliable examples. Use the
  original typed menus. Split into consecutive
  eighths, then repeat in reverse batch order
  and with a seeded shuffle (seed from the lesson draw, fold
  and 329721). Keep discovery
  separate from other roots and targets.
  Average over lesson draws and orders by
  target before pairing by root.
* Start each update from the current choices.
  Compare storing only those choices, also
  storing one penalty for changing each choice
  equal to its nonnegative lead over the
  runner up, and
  storing every edit score. As controls, keep
  all tests and update exactly from those same
  choices, or refit the full prefix from scratch.
  Cap each update at eight passes, keep the
  original order on ties between improvements
  and stop on repeats. Check the last refit
  against the earlier learner. Count actual
  executions including refusals and any last
  refresh. Try sharing the unchanged evidence
  within a batch in every method.
* Freeze every prefix before grading. Measure
  whole-program recovery and execution on new
  calls, both at the end and averaged over
  prefixes. Check whether the learner loses
  earlier successes on new calls. Compare the
  state size of a signed table with serialized
  tests and distinguish a fixed menu from
  open-ended growth.
* Expect the edit scores to finish within two
  points of refitting and improve on carrying
  choices alone, with at least 50% fewer calls
  than repeated refits. Require both panels,
  also at most two points lost on average.
  A specific gain over remembering one margin
  needs a positive 95% paired lower bound on
  either panel and no more than a point lost
  on the other. Transfer promising results
  to learning from programs on the stack. No
  dev or locked test. Prefix `d28tl` under
  `checkpoints/learning-value-20261221/`.
  2026-12-30 Pacific.
