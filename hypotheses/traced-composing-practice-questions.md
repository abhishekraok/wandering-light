# Can the learner make harder exercises by composing its own answers?

## Before teaching a second step with no second search

Suppose the learner discovered how to sort lists and
how to pick out a value. It can now ask for a value
at a position *after* sorting and already has a
program to demonstrate. Can an inexpensive survey
of easy problems teach the model how to solve harder
ones through this kind of play?

[DreamCoder](https://arxiv.org/abs/2006.08381) learns
from programs in a growing language. [Compositional
data augmentation](https://aclanthology.org/2020.acl-main.676/)
recombines pieces of existing examples. Here each
piece is an entire search result and the machine
makes the new question. [New inputs](traced-practising-on-new-inputs.md)
and [changing one call](traced-learning-from-program-variations.md)
kept the depth of an existing demonstration. The
aim here is to learn from longer problems than the
teacher usually solves. Test the short teacher first.

* Take only the verified programs from the uniform
  4V attempt on non-tune training, with V the size
  of the starting vocabulary. For each varying
  result, find a different solution that reads
  one input once. Give it the first solution's
  outputs in place of that input. Try at most
  16 compatible solutions in seeded random order.
  Require changed, varying outputs, no copy of
  an original column, and a valid composed program.
  Check by independent replay. Test whether the
  original 4V solver can match the new examples
  as an untimed difficulty diagnostic. No original target
  programs or hidden examples during generation.
* Use all the real lessons and at most one new
  exercise per eligible result. Keep prices only,
  no new functions. Fit PCG with regularization 16.
  Keep the original feature scaling and match
  the total weight of operations over all arms.
  Compare the new question with the same operations
  taught in two steps, replay of both original
  solutions, a permutation of whole synthetic
  labels within output kind, and the ordinary
  fit from real examples alone.
* Use 100k tune search with uniform fallback and
  ordinary backward steps. Report wrong answers,
  4+, CPU and elapsed for the whole job. Regrade
  independently. Screen for at least half a
  solve point over real lessons alone and a gain
  in both overall and 4+ over separate steps,
  replay and the shuffle. Repeat with new draws
  and use excluded sources with paid limits if
  it passes. No dev or locked test.
  Prefix `d28li`. 2026-12-29 Pacific.
