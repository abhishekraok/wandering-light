# Can an answer teach the solver how to generate the next item?

## Before inferring a recurrence from output prefixes

**Try letting a program see the answers it
has already written.** The existing list
solver searches for a length and a rule for
the item at each position. That makes it hard
to discover a cumulative sum, a product or a
sequence of edits. The learner can infer
the state before each transition from the
requested answer. At execution it must make
those states itself. This connects the
[experiments on learning an update](traced-learning-to-read-answers.md#predicting-increments-recovers-more-text-routines)
to the [indexed search](traced-fragment-search.md).
The computation learned on other questions
can be used both inside and outside the loop.

* Use the one-pass PCG models trained with
  100k attempts, 96 functions and selective
  checks. Use frozen models on training
  sources excluded from fitting, plus the
  full learner on tune. No dev or locked
  test. Take list-valued questions with
  at least one visible answer longer than
  one item. Include every other request
  unchanged in the overall rates.
* Use the first third of 100k attempts to
  find a length function. Spend the unused
  balance on a single item rule. Supply the
  original inputs, the index and any aligned
  items the indexed solver would give. Keep
  its evenly spread visible transitions.
  Compare independent generation with adding
  the previous output item (zero before the
  first), or the full preceding output in
  reverse order, most recent first. Also
  predict the increment from the previous item,
  adding it back inside the loop. Use zero as
  its starting point and only try increments
  for integer sequences. Use the same direct
  route when a variant does not apply.
* Compile to real stack programs with `fold`
  over positions for the recurrent routes.
  Only accept candidates that produce every
  shown output under free execution with
  the ordinary interpreter. Check boundary
  cases on synthetic sequences before the
  run. For each route separately, freeze the
  first submission, then grade independently.
  Count a failure of the length subproblem,
  incorrect recurrence or fuel exhaustion as
  no extra answer. Timeouts are incomplete.
* How much room is there on questions missed
  by ordinary 100k search? Measure the gain
  possible using a new candidate only when
  it is right, then the change when answering
  only previously unanswered questions.
  Compare the direct item solver and the
  ordinary indexed filter and map. Compare
  both per eligible question and over all
  requests. Isolate answers for which neither
  of those existing approaches succeeded and
  check whether the rule actually reads its
  new state. Report wrong answers and 4+.
  No timing claim from this screen.
* I expect incremental generation to solve
  examples the original index cannot. Require
  at least 0.25 points of additional coverage
  over the union of ordinary and both independent
  routes on excluded sources, with a positive
  change at 4+ and some evidence on tune, to
  try a live policy. Then charge the length,
  step, verification and learning together,
  with controls for disabling learning and
  merely giving the current solver extra time.
  If it fails, separate a lack of recurrent
  demonstrations from failure to discover
  executable steps. Evidence under
  `checkpoints/learning-value-20261221/`,
  prefix `d28eq`. 2026-12-29 Pacific.

## Extra answers ignored the previous state

![List generation on excluded program sources](../reports/learning-value-20261221/learning-a-recurrence.png)

**Stop before timing the recurrence.** Even
with perfect choice, all recurrent routes
combined added 0.10 points on excluded
sources and 0.00 on tune beyond ordinary
and both independent searches. The change
on 4+ was +0.28 points. All the additional
correct step programs ignored the new input.
Reconditioning the solver and changing the
search space can find another program even
when the new state has no role in it.

| Route | Solved within eligible | Potential | New solves on blanks | New errors on blanks |
|---|---:|---:|---:|---:|
| Indexed solver | 54.78% | 1.66% | 0.93% | 0.49% |
| Independent items | 54.64% | 1.66% | 0.93% | 0.49% |
| Previous item | 53.35% | 1.51% | 0.83% | 0.54% |
| Earlier items in reverse | 54.21% | 1.61% | 0.88% | 0.49% |
| Predict an increment | 46.22% | 1.32% | 0.73% | 0.49% |

* Eligible questions were 34.15% of excluded
  requests. Potential counts additional correct
  candidates beyond ordinary 100k, even when the
  first submission was wrong. Blanks are requests
  with no submission. These last columns refer
  to **all** requests. Using the existing indexed
  solver on blanks also recovered 1.37% on tune.
  No cost match yet.
* The union of ordinary and both independent
  routes reached 77.45% from 75.74%. Among
  eligible problems left over, every visible
  sequence contained integers only. On 49.65%
  the prefix search could not find a step on
  its visible training transitions. Only 4.26%
  offered a verified visible answer that read
  the prefix. Generating by increments offered
  41.84% and none were correct. A visible step
  was often insufficient for later generalization.
  The presence of genuine recurrences outside
  the discovered programs remains unknown.
* Checked the compiled loops on empty, singleton,
  signed and nested sequences. The first toy
  builder confused literal numbers and references
  to inputs. Corrected it before running. Froze
  the proposals, then independently graded
  every submitted program. See `d28eqsmoke.log`,
  `d28eqcheck.log`, `d28eq-frozen.json`,
  `d28eq-results.json`, `d28eq-where.json`,
  `launch/d28eqloop.py`, `launch/d28eqgrid.py`
  and `launch/d28eqwhy.py`. 2026-12-29 Pacific.
