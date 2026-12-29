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
