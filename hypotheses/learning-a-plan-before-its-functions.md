# Can a solver learn when to use a function before learning what it does?

## Before separating learning to plan from learning to execute

A demonstration can contain a call to an
unknown procedure. It already says something
about the kinds of tasks on which that call
might be useful. Perhaps the learner can
learn this association and even combine calls
into a library without committing to what
any of them mean. When a better implementation
arrives, could the old policy use it without
looking at a single old demonstration?

[Policy sketches](https://proceedings.mlr.press/v70/andreas17a.html)
associate shared symbols with trainable
subpolicies. Here the symbols come from
ungraded searches. Some are wrong for their
tasks. The new solver needs to produce its
own plans for tasks without sketches.

* On the [same masked practice](learning-which-changes-to-remember.md#before-using-replay-to-teach-a-solver)
  keep only ordered anonymous call trees,
  argument signatures, input references and
  one desired pair per program. Learn up to
  96 templates and PCG prices with penalty
  16 in that language. Do not use the
  commutativity or identity of any function.
  Freeze before opening any assignment. No
  old input, output or program is present at
  the time of binding. Count the policy
  itself, including the templates.
* Use the [online learner with leads](learning-which-changes-to-remember.md#on-stack-programs-replaying-tests-of-individual-functions-matches-keeping-all-tests)
  for meanings. Bind the same policy with
  its first guess for each name after the
  first batch that used it or with its
  final guess. As a negative control shuffle
  the final guesses within argument type.
  Each translation uses the real definitions
  to compile the templates. Never assume
  one distinct operation per name. Sum the
  predicted mass for names assigned to the
  same operation, splitting the smoothing
  mass reserved for unused names equally
  over unused operations. Keep distinct
  templates even if their bodies coincide.
* Try saving each active coefficient vector
  in signed bytes with one scale per action.
  Drop features that are constant on every
  one-pair task when their weights are zero.
  Check the resulting changes to rounded
  prices. Report the size of this policy
  plus stored leads against the original
  tests with refit choices. Show a comparison
  using the same general compressor for both.
  This measures what survives after fitting.
  The initial fit has the entire archive
  and the price model has yet to be made
  incremental.
* Evaluate all draws, folds and orders
  on the same excluded training sources
  at 100k attempts and check 10k as well.
  Compare with binding first and fitting
  with all old lessons from scratch using
  the same final guesses. Keep the fixed
  and verified search comparisons. Pair
  by generating source after averaging
  draws and orders. Freeze before grading.
  Include wrong answers and long programs.
* Predict at least 90% of the refitted
  gain over fixed search with no more than
  half a point lost at 100k. Require a
  positive lower paired 95% bound against
  the first guesses to claim a benefit
  from *revision*. Require the same against
  shuffling to attribute a gain to the
  assignments. For a small saved policy
  seek at most 35% of the uncompressed
  archive size with at most a quarter
  point lost to rounding. Only consider
  a full cost test after the solve screen.
  No dev or locked test. Prefix `d28tt`
  under `checkpoints/learning-value-20261221/`,
  2026-12-30 Pacific.
