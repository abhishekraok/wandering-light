# Can a learner recognize a good program from the steps it took?

## Before predicting each operation from its effects

A successful search teaches a whole program and a
set of smaller examples. Each intermediate step
transforms known operands into a result. Can a
learner recognize the operation given just those
examples? An apparently successful program may
contain steps whose effects suggest a different
operation. Can this guide the choice of a program
when several fit all the observations?

* Earlier [outcome models](traced-credit-from-outcomes.md)
  tried to assign credit for a failure. Here fit
  **only to the individual actions in verified
  successes**. A [substitution experiment](traced-resolving-ambiguity.md)
  compared two operations on a deliberately
  ambiguous subset. Use complete observations
  here, and score the whole proposed computation.
  The previous [recognition test](traced-behavioural-evidence.md#would-the-solver-recognize-the-answer-again)
  reinterpreted new inputs using the global policy.
  No new examples here.
* Reuse the checked replay from the outcome study
  (`d28bq`). Same 100k practice and excluded
  sources, same separate replication on training
  tune. Use its expanded primitive operations,
  operands and results on the visible examples.
  Check digests, exclusions and first-fit outcomes.
  Reads and constants have no operand. Omit them
  from the new scores. Keep every first fit,
  alternative and miss from the 50k archive, up
  to eight options in a window of 4096 attempts
  after first fit. Repeat with 512.
* Train a softmax to guess the named operation
  from the anonymous relations between operands
  and output. Also condition on arity and
  whether the operation finished the solution.
  Use a marginal log prior with one pseudo-count,
  training standardization with scale floored
  at 0.25 and a quadratic penalty of strength
  16. Compare role alone, the rest of the task
  (initial inputs to this result and this result
  to final output) plus role, and all together.
  Shuffle the local observations within arity
  and final position during training as a control.
* Rank by original log preference (negative
  half search cost) plus mean log probability
  of recognizing the operations. Use zero for
  no scored operation and prefer earlier on ties.
  Also try the sum, the least recognizable step,
  average without the search preference, and
  the average improvement over roles alone.
  Report recognition loss on verified excluded
  practice when available, preference between
  right and wrong options, changes to solves
  with 95% source-paired intervals, and 4+
  separately.
* Predict that local evidence improves action
  loss by at least 10% over role alone and
  gives at least 0.25 points over the first
  answer on excluded sources with better 4+.
  Require the solve criterion, a lead over
  roles and shuffling and no loss on tune for
  a costed follow-up. A positive diagnostic
  alone will not justify charging for another
  search. Training data only. No dev or test.
  Prefix `d28fi` in the main checkout under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## The individual operations are predictable

![Recognizing operations and choosing programs](../reports/learning-value-20261221/recognizing-each-step.png)

**The learner can often infer a step from the
change it made.** On verified practice from
excluded sources, local effects reduced operation
log loss by 58.00% vs arity and final position.
Outer context alone reduced it by 42.76%.
Combining both gave 58.00%. Shuffling the effects
within roles made loss 1.27% worse than roles alone.

| Preference with search price | Solved | 4+ | Right over wrong | Tune | Narrow window |
|---|---:|---:|---:|---:|---:|
| First fit | 75.69% | 60.96% | 63.18% | 73.88% | 75.69% |
| Arity and position | 75.21% | 60.25% | 61.86% | 74.57% | 75.45% |
| Local observations | 75.89% | 60.67% | 63.96% | 74.23% | 75.84% |
| Shuffled local observations | 75.35% | 60.39% | 61.69% | 74.23% | 75.55% |
| Outer context | 75.35% | 60.81% | 63.98% | 74.57% | 75.45% |
| Both | 75.74% | 60.81% | 64.35% | 74.23% | 75.74% |
| Sum over steps | 75.94% | 61.10% | 64.25% | 74.57% | 76.08% |
| Least recognizable step | 75.94% | 60.96% | 64.25% | 74.57% | 76.04% |
| Improvement over roles | 76.08% | 60.67% | 63.71% | 73.88% | 76.23% |
| Local observations without price | 72.63% | 57.87% | 54.48% | 72.85% | 74.67% |

* The primary choice gained 0.19 points
  [−0.24, 0.64] vs first, 0.68 [0.29, 1.12]
  vs roles and 0.54 [0.05, 1.02] vs shuffling.
  It lost 0.28 [−0.85, 0.28] at 4+. The
  sum reached +0.24 [−0.24, 0.72], short
  of 0.25 before rounding. In the narrow
  window of 512, the improvement over roles
  as a score gained 0.54 [0.14, 0.97] vs first
  but lost ground on 4+. Keep the first fit.
* Right over wrong compares every unlike pair
  on the same problem and averages by problem,
  counting a tie as half. The main window has
  such a choice on 21.82% of questions. The
  solver that produced these alternatives used
  a different policy from the practice solver.
  This replay excludes training and collecting
  alternatives. The operational question worth
  following up is whether a learner can pick
  up a strategy from the effects of successful
  actions without access to their names.
* Archived features and practice digests agree.
  The first program reproduces the earlier
  rates. See `launch/d28figrid.py`,
  `d28fi-results.json` and the
  [observation archive](traced-credit-from-outcomes.md#choosing-by-step-probabilities-loses-solutions).
  Registration `e8142243`. 2026-12-29 Pacific.

## Before learning the search order from observations alone

How much search knowledge can transfer when
a teacher can show the work but cannot export
its policy or name its actions? Inspired by
[behavioral cloning from observation](https://ijcai.org/proceedings/2018/687),
infer which operations could have produced the
observations, then learn the search order on new
problems. Here the learner can run each of its
own operations. It has no labeled demonstrations.

* Start with the audited 100k fixed practice.
  Reveal the question and observations **only on
  successful searches**. Remove the actions. For
  each operation give its operands and result on
  either a single randomly chosen shown example,
  half of them rounded up, or the full panel.
  Use one seeded permutation per request. Supply
  operation boundaries and arity. Omit reads.
  Literals are observed via results with no
  operands. Use the primitive vocabulary on
  both sides. Preserve no learned dictionary,
  target action or ordered trace in the learner.
  The producer and final scorer may see actions.
* Group observations by operand types. Find
  every action producing the recorded results on
  the whole available subset. Use bounded native
  execution and check against ordinary execution.
  Keep an unexplained step in the denominator,
  with no learning signal. Give one vote to each
  step in total. Divide it uniformly among
  compatible actions, or allocate the vote in
  proportion to their probabilities under the
  previous price predictor for the question.
  Start with uniform and take up to three such
  updates. Compare marginal counts instead of
  the conditional predictor, and choosing just
  the first compatible operation. Include knowing
  only the operand types. Use no observations or
  true names from the held group in training.
* Keep the current task features, prior and PCG
  fit. On excluded sources compare to learning
  with names, to the marginal of that named model,
  and to using no task context. Check precision
  on the actual action and the likelihood of any
  compatible action on the **full** panel. Count
  the share of operations uniquely determined
  by each view. Report 4+ and source intervals.
  Include the effect of iteration on how much
  training mass reaches the demonstrated action.
  Any ambiguous choice may still solve the task.
* Predict that fitting on all observations
  with three updates retains at least 95% of
  the held-out action log loss improvement
  of fitting with names over its marginal.
  For the single example predict 75% and an
  advantage for conditioning on the task over
  updating marginal counts. Advance a setting
  clearing its retention screen and beating the
  types-only control to a fresh search trial.
  Do not attribute improvement to iteration
  unless it beats equal division. A later timing
  comparison must charge the cost of observing,
  inferring and fitting. No claim of earning
  that cost here. Training only, no dev or locked
  test. Prefix `d28fj`. 2026-12-29 Pacific.
