# Do search solutions reproduce the distribution of the examples?

## Before redrawing the inputs

Two programs passing the same examples make
identical predictions there. Their answers on
new inputs can still look more or less like
the displayed answers. For example, if the
answers are almost all different, a program
returning a constant on most new examples is
suspect. The [previous domain test](traced-behavioural-evidence.md#the-local-domain-seldom-distinguishes-competing-answers)
counted refusals. Here consider the distribution
**where both candidates return an answer**.
This is a heuristic. If examples are drawn
independently of the solution, passing programs
have equal likelihood given the inputs.

* Reuse the [first and next answers](traced-search-for-disagreement.md)
  after learning from 20k practice, excluding
  the scoring sources. Use 10k search attempts,
  then check 50k. For comparison take the first
  ordinary answer differing on any of the earlier
  edited inputs. Keep the initial answer when
  there is no alternative or evidence ties.
  These measures already assume free access to
  alternatives and probes. No timing credit.
* Draw new stacks by sampling each argument
  independently from its shown column. For the
  main comparison redraw the integer leaves of
  each argument independently from that column
  as well. Compare redrawing whole arguments
  alone. Exclude displayed inputs, allow repeats,
  use 64 draws from a fixed seed. Evaluate both
  programs in the bounded probe interpreter.
  Only use the comparison when this interpreter
  also reproduces the shown pairs.
* Prefer the smaller squared distance between
  histograms of shown and new answers. The
  decision maximizes twice the probability of
  matching a shown output minus the probability
  of a collision between two fresh answers.
  Use exact values. Compare the reverse, the
  match probability alone in both directions,
  the fraction of defined outputs, the shorter
  program and a uniform switch at matched rate.
  Also compare histogram distance for lengths
  and for individual integer leaves, giving
  each example equal weight.
* Expect the exact histogram to improve on the
  first program. Require at least +0.50 points,
  a positive 95% lower bound resampling by
  generating program, and positive change at
  50k before charging for more search. Check
  how often a distinction exists where only
  one proposal solves, and how often it goes
  the right way. Freeze features before independent
  grading. No tune, dev or test. Evidence in
  `checkpoints/learning-value-20261221/`,
  prefix `d28qg`. 2026-12-30 Pacific.
