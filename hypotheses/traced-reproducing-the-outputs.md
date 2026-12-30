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

## The closer output distribution spoiled more good answers than it repaired

![Switching alternatives by comparing their output histograms](../reports/learning-value-20261221/reproducing-the-answer-distribution.png)

**Keep the first answer.** Redrawing inputs
distinguished outputs on 11.93% of requests at
10k. The exact histogram distinguished 67.82%
of consequential pairs, picking correctly on
46.61% of those distinctions. When it actually
switched and changed the outcome, just 25.00%
of the changes helped. The solve change was
−1.36 points [−2.08, −0.67]. Random switching
at the same rate among available alternatives
would score 63.15%.

| Choose by | Solve 10k | Solve 50k |
|---|---:|---:|
| First program | **63.47%** | **69.02%** |
| Closer histogram | 62.10% | 67.17% |
| Reverse the decision | 62.49% | 67.80% |
| More matches alone | 62.01% | 67.02% |
| Fewer matches alone | 63.03% | 68.39% |
| More defined returns | 63.37% | 68.92% |
| Length histogram | 63.42% | 68.92% |
| Integer histogram | 62.01% | 67.17% |
| Whole argument redraw | 62.49% | 67.80% |
| Shorter program | 63.18% | 68.58% |
| Choose perfectly | 65.61% | 71.36% |

With an alternative already required to disagree on
an edited input, matching the output distribution
dropped the 10k solve rate to 60.06%. The two
programs are very unequal in prior reliability.
A signal must be strong enough to reverse that
difference on the cases it switches. Even these
comparisons omit the cost of finding alternatives
and running probes. Stop before a timed comparison.

Registered in `d740b71c`. The displayed examples
and independent answer grades were checked against
the archived proposals. See `d28qg-frozen.json`,
`d28qg-results.json`, `launch/d28qggrid.py`,
`launch/d28qgscore.py` and
`launch/plot-reproducing-the-answer-distribution.py`.
The first render missed the arm list in figure metadata
and was rerun. 2026-12-30 Pacific.
