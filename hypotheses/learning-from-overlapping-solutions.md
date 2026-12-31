# Should learning a shortcut erase credit for its parts?

## Before predicting which computations apply

[Changing the search teacher](learning-what-makes-a-good-teacher.md#changing-the-price-of-old-actions-explains-most-of-the-loss)
changed the library. Rewriting the training
solutions in that library moved the learned
prices even for actions that remained available.
A system that keeps inventing functions faces
this problem every time a new function supplants
an older one in its training data.

**Train on what the program contains.** When an
expression matches a reusable function, credit
that function, its parts and any other matching
function. Adding a name can create a new label
without invalidating any previous label. Earlier
[alternate encodings](traced-recoding-solutions.md)
averaged over different ways to write the program.
Here the votes can overlap even at the same node.
The [streaming learner](traced-stream-learning.md)
already tracks recurring patterns and primitive
occurrences separately. Can the full learner use
this approach with precise occurrence labels?

* Keep the practice solutions, libraries, features,
  PCG fit at regularization 16, stopping model and
  175k deployment of each teacher. Cross two choices.
  Count primitives in the compressed path or in the
  original tree. Count calls in the compressed path
  or at every matching node of the original tree.
  Count each matching pattern at most once per node.
  Preserve the total training mass in each fit by
  one global multiplier. Keep reads unpriced by the
  learner. Reproduce the original models and answers.
* Primary uses original primitives and all matches.
  Also mix its scaled targets equally with the
  original compressed targets. To control the prior
  mass assigned to calls, repeat the primary with a
  separate scale per class of action, primitives and
  calls. No change to the price formula, menu or
  actions at deployment. Verify expansion, support
  and the invariance of raw common labels directly.
* On the ordinary lessons also switch only the
  vocabulary to that of each updated teacher.
  Measure how often a shared price changes after
  rounding. The joint softmax can still couple
  actions. Predict that counting all matches and
  parts at least halves this instability and gains
  0.5 points on average across the updated teachers
  on training tune. The original stronger teacher
  should also benefit.
* Require the mean gain, at least 0.25 points on
  ordinary, no mean loss at length 4+, at most
  0.25 points more wrong on average and no more
  than 5% extra executions before testing on
  excluded sources. Track the alternatives under
  the same gate. Report paired intervals by source.
  Compare total costs before any dev run. No dev
  or locked test here. Evidence under
  `checkpoints/learning-value-20261221/` with
  prefix `d28vx`. 2026-12-30 Pacific.

## More stable prices fail to improve the solver

![Price stability and correct answers](../reports/learning-value-20261221/stability-and-solving-with-overlapping-labels.png)

**Keep compressed labels.** Giving credit for
every match and every part reduced the share of
shared prices that changed from 20.77% to 6.03%.
The ordinary teacher lost 2.06 solve points
[−4.00, −0.34]. With teachers that update during
practice the mean gain was 0.21 [−1.05, +1.43].
No rule passed the screening criteria.

| Labels | Changed prices | Ordinary solve | Updated solve | Updated 4+ | Updated wrong | Updated executions |
|---|---:|---:|---:|---:|---:|---:|
| Compressed | 20.77% | 77.32% | 75.88% | 67.43% | 19.45% | — |
| Original primitives | 9.25% | 75.95% | 76.08% | 68.14% | 18.90% | +2.79% |
| All matching calls | 15.68% | 77.66% | 76.22% | 67.79% | 19.04% | +0.48% |
| Both | 6.03% | 75.26% | 76.08% | 68.32% | 18.83% | +3.77% |
| Mix both with compressed | 11.81% | 75.95% | 76.36% | 68.14% | 18.83% | +0.57% |
| Both with original share for calls | 7.63% | 75.26% | 75.88% | 68.14% | 19.45% | +3.57% |

* For each updated teacher, use its library
  on ordinary lessons and measure the fraction
  of rounded common prices that differ on tune.
  The first column averages this over teachers.
  All performance columns instead use each
  teacher's own library and lessons. Executions
  compare mean work to the corresponding mean
  under compressed training. Teachers share the
  same requests. Intervals pair by source.
* Crediting only extra matching calls increased
  their share of ordinary training mass from
  23.09% to 31.39%. The solve difference was
  +0.34 points [−0.73, +1.56] with 4.07% more
  executions. Across updated teachers the gain
  was +0.34 [−0.30, +1.15]. The ordinary
  solve rate at length 4+ stayed at 69.03%.
  It may be useful to predict **which functions
  to offer** separately from the cost of a call.
* Confirmed label invariance before rescaling,
  equal total weights, pattern support, path
  expansion, reference fits, submissions,
  stopping decisions and grades. No timing, dev
  or locked test. Registration `26b74ab6`,
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`,
see `d28vx-frozen.json`, `d28vx-choices.pkl`,
`d28vx-results.json`, `launch/d28vxgrid.py`
and `launch/d28vxscore.py`.
