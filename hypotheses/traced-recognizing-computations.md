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

## Simple frequencies transfer more of the search order

![Recovered prediction gains from anonymous examples](../reports/learning-value-20261221/learning-with-hidden-actions.png)

**Advance both a single observation and all
observations to fresh search.** The learner
receives an unordered collection of local
inputs and outputs for each solved request.
It runs its own operations to find those
that could account for each observation.
Distributing ambiguous credit according to
aggregate frequency works better than using
the context of the whole request during that
step. Every final model sees the request.

| Observation | Unique action | Equal votes | Task updates | Frequency updates | First compatible |
|---|---:|---:|---:|---:|---:|
| Operand types | 0.00% | −73.40% | −73.40% | −73.40% | −313.90% |
| One example | 51.31% | 74.87% | 86.63% | **89.04%** | 80.71% |
| Half the examples | 80.56% | 93.28% | 93.45% | **97.25%** | 97.91% |
| All examples | 88.50% | 95.21% | 95.31% | **97.98%** | 99.01% |

* The last four columns measure retention of
  an improvement in **prediction**. Counting
  named actions gives the 0% reference.
  Conditioning those same names on the task
  reduces log loss by 24.96%, the 100% reference.
  A negative value is worse than counting alone.
  With one example, frequency updates reduce
  loss by 22.22%, retaining 89.04% [86.97%,
  91.07%]. With all, loss falls 24.45%, retaining
  97.98% [97.17%, 98.75%]. The corresponding
  retentions for 4+ are 82.98% and 97.62%.
* On one example, task updates improve
  retention by 11.76 points [9.62, 13.83]
  over equal votes but fall 2.41 [0.83, 4.04]
  behind frequency updates. On all examples
  the gain over equal votes is 0.10 points
  [−0.71, 0.87] and the loss against frequency
  updates is 2.66 [1.89, 3.52]. The first
  compatible choice has access to a shared
  vocabulary order. With full observations it
  assigns 99.68% of training mass to the
  original action. This may reflect shared
  tie breaking. Randomize that order in a
  follow-up.
* With single examples, task updates assign
  **more** training mass to the original action
  than frequency updates, 80.37% vs 76.12%.
  Equal votes assign 66.70%. The corresponding
  full-panel figures are 95.75%, 96.97% and
  94.04%. On excluded questions the top action
  is right 23.32% with names, 22.17% with
  single observations and frequency updates,
  23.24% with all. For predicting any compatible
  full-panel action, those settings reduce loss
  over counting by 25.00%, 23.22% and 25.09%.
* This test supplies operation boundaries,
  operand order and successful demonstrations
  on the same machine. It drops reads and
  includes constant outputs. The original
  action was always among the allowed choices.
  Every match used for learning was checked
  against ordinary execution. The first report
  tried to get a reference length from an input
  with that information removed. The corrected
  report uses the archived evaluation band for
  analysis only. No solve or timing claim yet.
  See `d28fj-observed.json`, `d28fj-truth.json`,
  `d28fj-results.json`, `launch/d28fjobserve.py`,
  `launch/d28fjchecked.py` and `d28fjfit.log`.
  Registration `cf042026`. 2026-12-29 Pacific.

## Before using the inferred order in a new search

Do observations buy the same search skill as
seeing the operations? What do they cost?

* Repeat on the excluded sources with a fresh
  demonstration order. Use the existing fixed
  100k selective practice on each complement.
  For each verified request draw the observed
  example with seed 1 and shuffle all local
  steps. Supply the full original question.
  Write the anonymous observations separately
  from any program or name. Train the predictor
  from that file alone. Use the same matching
  interpreter as above. Check execution and
  targets separately after the fit.
* Primary comparison with names is a single
  observation with three frequency updates.
  Include full observations with frequency
  updates, one with equal votes, operand
  types only, and one choosing the first
  compatible action under a shared **random**
  permutation of the vocabulary. Replicate
  the first-available rule on full observations
  with the same permutation. Include the
  original fixed prices. Same primitive actions,
  no learned calls, current solver with call
  cache and 10% joins. All learner fits have
  the standard PCG and price settings.
* Freeze the models and deploy each once at
  100k on the disjoint sources. Also test
  10k for the fixed, named and both frequency
  models. Verify source exclusions and grade
  independently. Report wrong answers, paired
  source intervals and 4+ results. Compare
  with the ordinary one-pass job including
  reusable functions for perspective. No
  training tune, dev or locked test.
* Predict recovery of at least 75% of the
  named gain in solves over fixed prices on
  the primary budget and 90% with all
  observations. Require a positive lower
  paired bound over fixed, a lead over
  types only and positive 4+ over fixed.
  Compare frequency allocation to equal
  votes and the random first choice before
  crediting the updates. If the named
  advantage is below one point, treat its
  retention as inconclusive.
* Record practice, demonstration production,
  interpretation, fitting and deployment on
  both clocks. No speed credit for omitting
  the teacher, the checks built into ordinary
  grading or the matcher. These first costs
  are indicative. Before claiming an efficiency
  gain, repeat timing and give the cheaper
  control more search until both CPU and
  elapsed are covered. Where the teacher has
  no action names to share, the test of
  transfer matters independently of cost.
  Prefix `d28fk`. 2026-12-29 Pacific.

## Unnamed demonstrations can teach the search order

![Solves and costs after teaching by observation](../reports/learning-value-20261221/solving-after-observation.png)

**With all examples, observing values recovers
94.44% of the solve gain from seeing operation
names.** At 100k this raises solves from
69.80% to 73.94%, a change of 4.14 points
[2.73, 5.56]. On 4+ the improvement is
6.60 [4.18, 9.16]. The single-example
prediction missed. It recovered just 64.44%
of the overall gain and 43.75% on 4+.

| Operation evidence at 100k | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Fixed prices without practice | 69.80% | 51.83% | 18.36% | 78.82 | 11.39 |
| Operand types | 63.86% | 42.98% | 20.85% | 250.65 | 38.38 |
| One example, first in random order | 69.90% | 50.84% | 21.48% | 246.76 | 43.26 |
| One, equal votes | 72.53% | 53.93% | 19.82% | 225.36 | 40.51 |
| One, frequencies | 72.63% | 54.78% | 19.87% | 216.49 | 39.28 |
| All, first in random order | 74.14% | 57.44% | 19.05% | 228.47 | 50.25 |
| All, frequencies | 73.94% | 58.43% | 19.19% | 223.72 | 49.29 |
| Names | 74.18% | 58.57% | 18.85% | 202.46 | 31.58 |
| Names plus learned library | 75.74% | 61.52% | 17.29% | 207.34 | 32.66 |

* Frequency updates beat choosing the first
  compatible operation in random order by
  2.73 [1.55, 3.96] on a single example. The
  difference vs equal votes was only 0.10
  [−0.57, 0.76]. With all observations the
  difference vs random order was −0.19
  [−0.86, 0.45]. The information survives
  randomizing vocabulary order. There is no
  clear advantage to iterating the updates.
* At 10k, fixed prices give 60.20%, names
  70.24%, one observation 68.63%, and all
  observations 69.85%. With one, 83.98% of
  the solve gain survives, with all 96.12%.
  These are different search budgets after
  the same practice.
* At 100k, full observations took 10.50%
  more CPU and 56.11% more elapsed than
  learning from names. Keep the latter when
  actions are known. These are single timings
  with equal search allowances, counting
  practice, creating the demonstrations,
  interpreting them, fitting and deployment
  including ordinary verification. The
  additional independent audits are outside
  the bill. Practice and the library timing
  come from the [previous run](traced-fitting-search-prices.md).
  No efficiency gain or semantic equivalence
  claim.
* The anonymous learner got the full question
  and local operands and results in shuffled
  step order. It ran with no solution log or
  operation labels as training data. The
  scorer independently replayed every panel,
  checked the paired single observation, the
  source exclusions and final grades, and
  reproduced the named fit with the public
  learner. Generation uses seed 1 as recorded
  in config. The shared summary wrapper
  records bootstrap seed 0.
* Evidence `d28fk-fit.json`, `d28fk-bills.json`,
  `d28fk-results.json`, `launch/d28fklesson.py`,
  `launch/d28fkgrid.py`, `launch/d28fksum.py`.
  Registration `a6627d49`. 2026-12-29 Pacific.

## Before treating other questions as anonymous demonstrations

A teacher may be expensive or absent. The
questions themselves sometimes reveal values
in the same computation. Suppose two examples
show the same inputs and one asks for the
length of a list, the other for twice its
length. A primitive can double a number.
That relation suggests an action even if we
cannot compute the length. Can the learner
benefit without asking for a program first?

* Use only the visible pairs of the training
  requests allowed for practice in each
  exclusion. Group questions with identical
  ordered visible inputs. No source identifier,
  step count, reference, hidden check or old
  solution is available for inference. For a
  given goal, try each primitive using original
  argument columns and **other goals** on
  that same input panel as its operands, also
  allowing a constant. Permit arbitrary order
  and repeated operands. Do not use the goal
  itself as an operand. Exclude operands equal
  to the requested result on all examples.
  Keep the operation if the entire result
  matches the question. Replay the matches
  independently. No earned credit for solving
  an intermediate problem.
* Teach a preference for each operation that
  can explain the observed transition. Give
  one total vote to each explained goal.
  Allocate it across distinct matching
  operations with three frequency updates,
  fitting the usual PCG conditional predictor
  after the last update. Also try equal votes.
  Test original inputs alone, the other goals
  too, and other goals with a nonzero cyclic
  shift of the examples to break the alignment.
  In a separate control use the frequencies
  alone at prediction. Compare with using
  earlier verified [programs as arguments](traced-reusing-answers.md)
  only as background. No new arguments are
  available at deployment here.
* Freeze without seeing the archived practice.
  Score verified 100k practice on excluded
  sources as in the preceding prediction test.
  Compare to a named model limited to correct
  answers within 128 and 512 attempts (forward
  answers before the join, a diagnostic giving
  them free verification). Measure action
  prediction loss on the whole solution and
  separately for the final action, with source
  intervals, 4+ steps and coverage. Exclude
  direct input reads as before. Do not claim
  to match the cost of those shorter teachers.
* Expect the additional observations to give at
  least two more points of explained requests
  and recover an additional two points of the
  action prediction gain over using only raw
  inputs. Require positive gains over shifted
  observations and inputs alone on 4+, as well
  as the overall retention criterion, for a
  live test of using other goals. If one-step
  observations alone recover at least half of
  the named improvement and match a named
  short teacher on 4+, test that cheap learner
  separately. No grade or program on any
  training problem enters either observation
  model. Training only, no dev or test.
  Prefix `d28fl`. 2026-12-29 Pacific.

## Other goals predict the ending better than the whole solution

![Visible responses used as local operands](../reports/learning-value-20261221/other-goals-as-observations.png)

**Using another question's answer as a possible
operand raises the share of goals explainable
in one step from 15.88% to 33.27%.** The
learner received no program or feedback. On
excluded sources the extra observations helped
predict the last step in particular. Across
the whole solution, counting operations from
ordinary practice still beats this learner.

| Source of lessons | Coverage | All steps | All, 4+ | Last | Last, 4+ |
|---|---:|---:|---:|---:|---:|
| Verified forward answers by 128 attempts | 10.62% | −20.53% | −38.92% | 14.58% | 7.85% |
| Verified forward answers by 512 attempts | 21.63% | 30.02% | −4.98% | 55.58% | 27.20% |
| Inputs only | 15.88% | −31.33% | −36.29% | 30.84% | 21.01% |
| Other goals, shifted | 16.07% | −32.39% | −37.13% | 30.91% | 20.59% |
| Other goals, aligned | 33.27% | −23.57% | −35.54% | 69.63% | 71.36% |
| Aligned with equal votes | 33.27% | −19.29% | −30.01% | 72.24% | 73.89% |
| Aligned, learn frequencies alone | 33.27% | −52.79% | −55.24% | −12.54% | −15.20% |

* Recovery is defined as in the previous
  [prediction check](#simple-frequencies-transfer-more-of-the-search-order).
  At 100% the named model cuts loss by 24.96%
  on all operations and 36.48% on final ones
  relative to the marginal of the same model.
  The scored answers are the same for every
  method. Direct reads carry no loss.
* Another goal was available on 41.72% of
  practice requests. Against using original
  inputs alone, recovery rose 7.76 points
  [2.88, 12.52] on all operations and 38.79
  [32.92, 44.86] on final ones. On longer
  programs the respective changes are 0.75
  [−9.37, 10.21] and 50.34 [37.72, 63.90].
  Against shifted goals, recovery rose 8.82
  points overall and 1.59 on longer programs.
  The point estimates clear the search screen,
  with little margin at 4+. Input-only
  training misses its separate screen.
* Matched each operation on the entire
  visible panel, replayed the matches with
  the ordinary interpreter and froze all
  observation policies before consulting old
  practice. Other goals need not be solvable.
  No deployment claim follows from this.
  The short teachers use the original forward
  prefix and free verification. Evidence
  `d28fl-frozen.json`, `d28fl-results.json`,
  `launch/d28flsearch.py`, `launch/d28flsum.py`.
  Registration `a9436095`. 2026-12-29 Pacific.

## Before testing a solver that learns from related questions

Do examples of what people ask for improve the
first search, with no search for training labels
beyond matching the one-step transitions?

* Deploy the frozen models on the excluded
  training sources. Use the same primitive
  vocabulary, lazy solver, call cache and
  10% joins as in the demonstration experiment.
  The deployed policy receives only the
  current request. No other goal is available
  at deployment. Compare aligned, rotated and
  input-only observations with frequency
  updates, equal votes on aligned examples,
  and just the marginal of the aligned model.
* At 10k and 100k keep the same fixed prices
  and the named primitive policy as reference.
  Primary is the aligned predictor at full
  strength and 100k. Also blend each of the
  three frequency-updated conditional policies
  halfway toward fixed prices. This may help
  when a model knows about likely final steps
  but less about what to do in the middle.
  Recheck the fixed reference at 100k. Verify
  independent grades, exclusions and model
  digests. Report paired source intervals,
  4+ and wrong answers.
* Expect at least one point over fixed at
  100k and a positive change on 4+. Credit
  aligned observations if they add at least
  0.50 points over both input-only and rotated
  at the same strength, and have the same
  sign over both at 10k. Carry a qualifying
  model or its half-strength counterpart into
  a costed run. Also check a generic cheap
  learner if it gains at least two points over
  fixed at either budget with 4+ improving,
  without a one-point loss at the other.
  This comparison excludes training cost.
  Time matching and fitting before any claim
  against longer fixed search or practice.
  Training only. Prefix `d28fm`.
  2026-12-29 Pacific.

## One-step lessons help short search at equal attempts

![Mixing the first predictions with fixed prices](../reports/learning-value-20261221/one-step-training.png)

**Check the cost of learning from matching
one operation on the inputs alone.** With a
half-strength blend it gained 2.68 points
[1.55, 3.82] at 10k and lost 0.05 [−1.15, 1.05]
at 100k. Wrong answers also rose. There is no clear
benefit from other goals at these prices.

| Training | 10k | 4+ | 100k | 4+ | Wrong at 100k |
|---|---:|---:|---:|---:|---:|
| Fixed prices | 60.20% | 35.96% | 69.80% | 51.83% | 18.36% |
| Original inputs | 58.50% | 37.92% | 66.83% | 49.16% | 22.31% |
| Other goals, shifted | 58.69% | 38.20% | 66.78% | 49.02% | 22.41% |
| Other goals, aligned | 59.77% | 39.04% | 66.49% | 47.89% | 22.84% |
| Aligned, equal votes | 59.67% | 38.48% | 66.39% | 48.17% | 22.99% |
| Aligned, counts alone | 57.92% | 35.39% | 67.41% | 49.44% | 21.14% |
| Half strength, inputs | 62.88% | 41.29% | 69.75% | 52.39% | 20.26% |
| Half strength, shifted | 62.79% | 41.43% | 69.90% | 52.39% | 20.31% |
| Half strength, aligned | 62.79% | 41.99% | 69.80% | 52.53% | 20.46% |
| Names from ordinary practice | 70.24% | 51.97% | 74.18% | 58.57% | 18.85% |

* At full strength the aligned policy lost
  3.31 points [−4.88, −1.76] vs fixed at
  100k. It beat the input-only model by 1.27
  [0.24, 2.33] at 10k but changed by −0.34
  [−1.40, 0.71] at 100k. At half strength
  the corresponding differences are −0.10
  [−0.88, 0.68] and 0.05 [−0.74, 0.84].
* At 10k the blended input-only policy spent
  13.86% fewer attempts than fixed but cost
  34.10% more deployment CPU and 29.72% more
  elapsed. Wrong submissions reached 16.22%
  versus 14.52%. Deployment bills are single
  measurements and exclude training. Repeated
  fixed 100k decisions and work agree. Grades
  were independently checked.
* See `d28fm-bills.json`, `d28fm-results.json`
  and `launch/d28fmgrid.py`. Registration
  `aa015d98`. 2026-12-29 Pacific.

## Before paying for the training demonstrations

The simplest cheap learner cleared the
short-search screen. The [earlier short
teacher](traced-fast-bootstrap.md#single-pass-results-outside-the-fitting-groups)
lost to spending the time on longer search.
Check the same question with **no teacher**
beyond applying each primitive once per
choice of operands.

* Reproduce the input-only frequency fit
  using a native matcher, full visible panels,
  no other goals. Reconcile every accepted
  transition with the checked archive. Use
  a fresh fit for each excluded source group
  and verify all solver outcomes and attempts
  against half strength at 10k. Include parsing,
  matching, updates, PCG, search and grading
  in the bill. Exclude compilation after warming
  the same versions for all cells and extra
  independent regrading for both solvers.
* Give fixed prices 10k, 12.5k, 15k, 17.5k,
  20k, 25k, 30k, 40k, 50k then double until
  CPU and elapsed both cover the trained
  job. Compare at the first covering budget.
  Also check strict dominance at a smaller
  fixed budget. Use a single timing screen.
  Repeat in rotating order before any positive
  conclusion or if the result depends on a
  timing difference under 5%. Reuse the
  existing solver, same controls and data as
  above. Predict a loss after buying search.
  A gain of 0.50 points or more with positive
  lower paired bound and better 4+ merits
  further comparison with the shortest practice
  learner. No dev or test. Prefix `d28fo`.
  2026-12-29 Pacific.

## Fixed search can match the learner for less

![Paying for the one-step training demonstration](../reports/learning-value-20261221/paying-for-observations.png)

**Keep fixed prices for this short job.** At
17.5k, independent search already solves 62.98%,
against 62.88% with training at 10k. The learner
has a −0.10 point difference [−1.25, 1.03] and
+0.98 [−1.13, 3.09] at 4+. At 20k fixed search
solves 63.57% and still uses less of both clocks.

| Search | Solved | 4+ | Wrong | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Fixed 10k | 60.20% | 35.96% | 14.52% | 28.48 | 4.61 |
| One-step learner 10k | 62.88% | 41.29% | 16.22% | 42.11 | 11.04 |
| Fixed 17.5k | 62.98% | 40.31% | 15.98% | 36.19 | 5.65 |
| Fixed 20k | 63.57% | 41.01% | 16.17% | 38.12 | 5.88 |
| Fixed 25k | 64.98% | 43.54% | 16.61% | 42.23 | 6.45 |
| Fixed 50k | 67.17% | 46.77% | 18.07% | 56.91 | 8.69 |
| Fixed 100k | 69.80% | 51.83% | 18.36% | 79.65 | 11.68 |

* The first fixed budget covering both clocks
  is 100k. The learner trails by 6.92 points
  [5.57, 8.31] at that rung, which costs
  substantially more CPU. The conclusion also
  holds below the narrow CPU comparison at 25k.
  These are single timings. No positive result
  or decision depends on a close clock margin.
* The native matcher reproduced the input-only
  observations. The half-strength fit, submitted
  programs, attempts and solve outcomes matched
  the offline version. Included training,
  inference and ordinary verification, with
  independent regrading and compilation outside
  both bills.
* See `d28fo-parity.json`, `d28fo-timing.json`,
  `d28fo-results.json`, `launch/d28fofast.cpp`,
  `launch/d28fomatch.py`, `launch/d28fofit.py`
  and `launch/d28fogrid.py`. Registration
  `98fe3a5c`. 2026-12-29 Pacific.
