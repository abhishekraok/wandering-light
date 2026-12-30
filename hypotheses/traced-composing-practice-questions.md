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
  cause established during the run. [Later regrading](#a-correct-but-expensive-answer-explains-most-of-the-extra-cpu)
  explains most of the CPU gap. One timing per policy,
  no claim about relative speed.
* Registration `d048d3f8`. In
  `checkpoints/learning-value-20261221/` see
  `d28lg-first.rows.jsonl`, `d28li-chain.exercises.json`,
  `d28li-results.json`, `d28li.log`,
  `d28li-chain-tune.time`, `launch/d28lifit.py`
  and `launch/d28ligrid.py`. 2026-12-29 Pacific.

## Before testing whether the shuffle just softens advice

[Softening a mature policy](traced-relative-feedback.md#the-smoothing-gain-disappears-on-excluded-sources)
did little on excluded sources. Here a short search
can create a stronger selection bias. Does the
feature model draw too much from easy examples?
The unexpected shuffle result gives a way to
separate weaker advice from new supervision.

* Repeat the composition, shuffle and real-only
  comparison at 100k on tune. Use new composition
  seeds 15371, 46397 and 91553. Keep the original
  draw out of the decision. Average paired solve and
  wrong rates over draws before resampling sources.
  Also report the range across draws. Keep all other
  settings, weight matching and independent grading.
* Replace each new operation vector with the
  exact mean of those vectors within output kind.
  This optimizes the expected training objective
  under the shuffle. Also use the global mean.
  Compare with leaving out synthetic exercises
  entirely and keeping just a third of the fitted
  conditional logits on top of the real prior,
  and with the prior alone. Time whole jobs.
* Predict the simple one-third rule recovers
  the shuffle to within half a point. Consider
  testing that rule on excluded sources if it gains
  a point over real alone, improves 4+, and stays
  within that margin of both shuffle and the
  expected shuffle. If only the expected shuffle
  gains a point overall and improves 4+, require
  a half point over the global mean and the
  one-third rule to explore output-specific
  smoothing. Treat results as diagnostic until
  a separate test covers both clocks. No dev
  or locked test. Prefix `d28lk`.
  2026-12-29 Pacific.

## Less confident advice matched the shuffled lessons on tune

![A lighter lesson without generating more examples](../reports/learning-value-20261221/less-confidence-in-easy-answers.png)

**No extra exercises required for the best
point estimate.** Keeping a third of the fitted
conditional logits on top of the same learned
prior gained 2.06 solve points [−0.64, +4.85]
and 0.88 points on 4+ [−3.60, +5.83]. This
is weak evidence for the effect. It does not
establish why the shuffled lessons worked.

| Advice | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real only | 64.60% | 46.90% | 23.71% | 19.87 | 4.27 |
| Add compositions | 64.15% | 46.02% | 24.17% | 20.67 | 5.10 |
| Shuffle labels | 66.09% | 48.38% | 22.11% | 21.08 | 5.03 |
| Mean by kind | 65.29% | 47.49% | 22.68% | 20.63 | 4.95 |
| Global mean | 65.64% | 47.79% | 22.57% | 21.12 | 4.96 |
| One third | 66.67% | 47.79% | 21.99% | 20.18 | 4.29 |
| Prior | 64.95% | 47.79% | 22.34% | 21.17 | 4.43 |

* Solve rates ranged from 63.92% to 64.26%
  for composition, 65.64% to 66.32% for the
  shuffle and 65.29% to 65.98% for the global
  mean. The others had constant rates. Means
  over new draws only, paired 95% intervals by
  source conditional on those draws. Median
  whole costs with common saved practice.
* The one-third rule led the shuffle by 0.57
  points [−0.85, +2.08] and its expected
  objective by 1.37 [0.00, +3.01]. That
  exceeds the half-point margin in the favorable
  direction. The literal equivalence prediction
  misses. Test the cheaper rule against real
  and prior on excluded sources before drawing
  a conclusion. Prices and normalized training
  inputs matched the controls, independent
  grading agreed, and no question timed out.
* Registration `c06680c7`. In
  `checkpoints/learning-value-20261221/` see
  `d28lk-results.json`, `d28lk.log`,
  `launch/d28lkfit.py` and `launch/d28lkgrid.py`.
  2026-12-29 Pacific.

## Before checking why some deployments were slow

A retrospective check of the saved responses in
the exercise and [migration](traced-recovering-operations.md#rewriting-old-answers-recovered-most-of-a-selected-loss)
experiments found a correct range construction
followed by length in slow deployments. A
different correct program subtracts the extrema
instead. Is this grading cost large enough to
explain the timing difference? Regrade those
saved solutions in fresh processes, rotating
order and retaining ordinary time limits.
Compare to the extra CPU of deployment. This
diagnostic uses tune after looking at times.
Keep all original measurements. No rule specific
to this request. Prefix `d28lkclock`.
2026-12-29 Pacific.

## A correct but expensive answer explains most of the extra CPU

![Regrading a correct range calculation](../reports/learning-value-20261221/cost-of-running-a-correct-answer.png)

**Building a range just to measure it took 3.957
seconds of grading CPU.** Subtracting the extrema
took about 0.005 seconds for either alternative
program. All were correct. The difference accounts
for 81.30% of the CPU gap between teaching the
composition and training on real examples. The
median elapsed difference in isolation was 4.16
seconds, large enough to explain the observed
3.79 seconds with parallel workers.

Across the composition, migration and confidence
comparisons, runs with that exact answer spent
5.43–5.71 seconds inside the deployment command,
versus 1.43–2.20 otherwise. This is a retrospective
explanation of timing on tune. A general argument
for [avoiding needless intermediates](traced-learning-to-skip-intermediates.md)
would require broader evidence. All original
measurements stand.

Registration `7bca6b20`. See
`checkpoints/learning-value-20261221/` for
`d28lkclock-results.json`, `d28lkclock.log` and
`launch/d28lkclock.py`. 2026-12-29 Pacific.

## Before reducing confidence outside the practice sources

Cheap practice might teach what is popular long
before it teaches when to use it. If so, shrinking
only the dependence on the question should help
more after short practice than after full practice.
This differs from [mixing in expert prices](traced-fast-bootstrap.md#single-pass-results-outside-the-fitting-groups)
and [changing advice for unfamiliar questions](traced-uncertain-predictions.md#more-likely-actions-do-not-reliably-solve-more-tasks).

* Practice on each existing fold without the
  sources to be scored. Run equal starting prices
  with ordinary 10% backward reserve, lazy calls,
  type delays and selective verification at 4V
  or 100k. V is the vocabulary size. Fit PCG
  only on verified search results. No inventions
  or synthetic exercises. Keep the original
  feature scales, operation prior and penalty.
* Compare 100k deployment with full conditional
  logits, a third of them and the prior alone.
  Check against the same solver with equal and
  expert prices and no learning. Independently
  replay labels and grades. Sum whole costs over
  folds for each deployment including training
  and verification. Charge the same practice to
  all models using it. The prior baseline fits
  the same model before zeroing the weights.
* Test the change from full to one third after
  short practice and the difference between
  that change and the change after full practice.
  Pair by source, include wrong answers and 4+,
  and report single timings. Expect a positive
  solve difference after short practice, smaller
  after full. Require positive lower 95% solve
  bounds over full and prior and no loss on 4+
  over either to pursue a paid comparison with
  repeated clocks. Do not select the amount of
  shrinkage on these results. No dev or locked
  test. Prefix `d28lm`. 2026-12-30 Pacific.

## A smaller conditional effect after short practice

![Price advice at two levels of practice](../reports/learning-value-20261221/how-much-to-trust-the-question.png)

**Keep the full fit.** Using just a third of
the question-dependent adjustment gained 0.34
solve points [−0.73, +1.39] after short practice
and lost 0.88 [−1.97, +0.19] after deep practice.
The difference between effects is 1.22 points
[0.00, +2.50]. The short-practice result fails
the screen for a larger cost comparison.

| Practice and advice | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| None, equal prices | 64.34% | 45.65% | 21.33% | 130.95 | 18.24 |
| None, expert prices | 69.80% | 51.83% | 18.36% | 75.47 | 11.01 |
| Short, prior | 68.39% | 50.28% | 18.66% | 110.98 | 18.51 |
| Short, one third | 69.41% | 51.26% | 19.29% | 107.75 | 18.12 |
| Short, full | 69.07% | 49.72% | 20.17% | 107.01 | 18.13 |
| Deep, prior | 70.09% | 52.53% | 19.39% | 301.92 | 44.44 |
| Deep, one third | 72.82% | 56.32% | 19.19% | 289.38 | 42.82 |
| Deep, full | 73.70% | 58.29% | 19.19% | 292.99 | 43.40 |

* Conditioning on the question with full
  weights gained 0.68 points [−0.58, +1.95]
  over the prior after short practice and
  **3.60 [+2.27, +4.99]** after deep practice.
  Keeping one third gained 1.02 [+0.29, +1.78]
  over the short prior but hurt 4+ relative to
  full after deep practice by 1.97 points
  [−3.85, −0.14]. Easy examples teach useful
  frequencies. They supply weaker evidence about
  which particular operation to use.
* Paired 95% intervals by source, with those
  sources excluded from fitting. Short practice
  used 4V and deep practice 100k. Sum of single
  whole costs over folds, including the same
  price fit for all advice at each level.
  Independent grading and policy checks passed.
  The deep fit spent substantially more than
  expert search. No equal-cost win claimed.
* Registration `4e751607`. In
  `checkpoints/learning-value-20261221/` see
  `d28lm-results.json`, `d28lm.log`,
  `launch/d28lmfit.py` and `launch/d28lmgrid.py`.
  2026-12-30 Pacific.
