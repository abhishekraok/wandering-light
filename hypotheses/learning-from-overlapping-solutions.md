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
