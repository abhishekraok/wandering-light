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

## Making harder questions did not improve the price model

![Practice difficulty, transfer and costs](../reports/learning-value-20261221/making-harder-exercises-from-short-solutions.png)

**The learner created a curriculum it couldn't
solve.** It extended 99.85% of verified
solutions. All the composed programs passed
independent replay. Of the resulting questions,
54.19% used at least four calls besides input
reads and the original short search solved
only 44.91%. The new exercises took 65.48% of
the training weight.

| Lesson | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real only | 64.60% | 46.90% | 23.71% | 19.71 | 4.28 |
| Replay both | 63.92% | 44.25% | 24.40% | 20.69 | 5.02 |
| Teach both steps | 63.92% | 45.13% | 25.09% | 20.77 | 5.22 |
| Teach the composition | 64.60% | 46.02% | 24.05% | 25.25 | 8.80 |
| Shuffle the new labels within output kind | 66.67% | 49.56% | 21.65% | 21.49 | 5.13 |

* No improvement over real examples at 100k
  on tune, 0.00 points [−1.92, +1.87]. The
  shuffle led real by 2.06 points [−0.36, +4.88]
  and composition by 2.06 [0.00, +4.58]. Paired
  95% intervals by source, holding the exercise
  draw fixed. No confirmation on excluded sources.
  The shuffle keeps operation frequencies and
  could simply soften the conditional predictions.
* Training weight, feature scaling and the
  operation prior across the augmented policies
  matched. The real-only fit reproduced the
  ordinary solver weights. All questions ran
  and independent grading agreed. CPU and elapsed
  include short practice, constructing the
  lessons, fitting, deployment and grading.
  The separate difficulty check is excluded.
  The first deployment, composition, took
  5.87 seconds elapsed, unusually slow. No
  cause established. One timing per policy,
  no claim about relative speed.
* Registration `d048d3f8`. In
  `checkpoints/learning-value-20261221/` see
  `d28lg-first.rows.jsonl`, `d28li-chain.exercises.json`,
  `d28li-results.json`, `d28li.log`,
  `d28li-chain-tune.time`, `launch/d28lifit.py`
  and `launch/d28ligrid.py`. 2026-12-29 Pacific.
