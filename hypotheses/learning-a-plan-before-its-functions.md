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

## Better functions improve a frozen search policy

![Programs solved before and after revising assignments](../reports/learning-value-20261221/revising-functions-after-policy-training.png)

**Learning when to call an operation can
precede learning what it does.** Keep the
policy and its invented expressions fixed.
Substituting final guesses for the first
ones raised solves at 100k from 72.51% to
**74.81%**, up 2.29 points [1.63, 2.98].
At four or more steps that was 56.10% to
60.11%, up 4.01 [2.74, 5.33]. At 10k the
overall gain was 3.46 [2.75, 4.19].

* Shuffling the assignments within argument
  type gave 61.75%. Using the original data
  to invent functions and train prices again
  with the final guesses gave 74.79%. The
  frozen policy differed from this refit by
  0.02 points [−0.21, 0.25]. The refit can
  use commutativity and combine aliases
  before learning. Named programs with
  verification and all shown examples
  reached 75.74% at the same cap.
* Revising the guesses changed 22.45% of
  names, touching 23.90% of the submissions.
  Neither policy fitting nor template
  invention consulted those guesses. Each
  template compiles again with the new
  meanings. At prediction the probability
  of a concrete action sums over all names
  currently assigned to it.
* Storing weights as signed bytes reached
  **74.75%**, down 0.06 points [−0.14, 0.01].
  It kept 99.13% of the refit's gain over
  fixed search. It preserved 99.47% of rounded
  prices but all prices on only 25.24% of
  requests. It used 99.38% of the refit's
  attempts.
* **No general storage win.** The compact
  policy and leads took 32.93% of the bytes
  of the original tests and refit choices,
  from 32.54% to 33.22% across runs. After
  compressing both sides with zlib level 9
  the ratio became **120.68%**. With double
  precision the corresponding ratios were
  388.58% and 705.30%. Count serialized
  policies including templates and the
  evidence needed for assignments. The
  learner still needs the full data once
  and access to the routines it may call.
* Audited assignment histories, exclusions,
  models, template translation, earlier
  controls and regraded submissions. The
  terminal detached during grading. The
  capped service finished with exit status
  zero and a complete record. Paired 95%
  intervals by generating source, averaged
  over orders and draws first. Training
  only at equal deployment caps. Registered
  in `e26bdf5f`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tt-plans.json`, `d28tt-names.json`,
`d28tt-models.json`, `d28tt-frozen.json`,
`d28tt-results.json`, `d28tt.log`,
`d28ttnames.log`, `d28ttbind.log`,
`d28ttgrid.log` and `d28ttscore.log`.
Under `launch/` see `d28ttplan.py`,
`d28ttnames.py`, `d28ttbind.py`,
`d28ttgrid.py` and `d28ttscore.py`.

## Before charging for the compact learner

* Repeat [the full job](learning-from-unreliable-callers.md#before-paying-for-discovery-through-deployment)
  from scratch with compiled loops on both
  sides. Include ungraded 100k practice on
  the training complement, creation of one
  masked lesson per submission with calls,
  function identification using the leads
  in forward batch order, library and policy
  training, deployment and grading. Keep
  the earlier complement-specific sampling
  and rotating seeds 941270 through 941272.
* Fit the compact policy independently
  of identification. These computations
  can overlap. Fit once, then give the
  deployment process just the signed-byte
  policy with templates and the assignments.
  Charge compilation against this process.
  Track the separate cost of a control that
  uses the same guesses to refit on all
  original lessons. Both learners pay the
  whole practice and export bill.
* Start with 100k attempts in deployment
  vs 650k fixed search without learning.
  If either learner exceeds that budget,
  increase the fixed limit by 100k up to
  1.05M and double thereafter until both
  median CPU and elapsed sums cover both
  learners. For each learner independently
  add 25k to deployment until its first
  overrun, doubling beyond 200k. Choose the
  last affordable cap from clocks alone.
  Also show the stricter decision requiring
  both clocks in every corresponding repeat.
  Freeze limits before reading any grades.
* Use fresh processes, warm builds and no
  simultaneous experiments. Independently
  reproduce the examples, assignments and
  policies and audit all grades outside the
  comparison. Pair by source after averaging
  repeats. Require half a point overall
  over longer fixed search, positive on
  long tasks, no more wrong and a positive
  lower 95% bound overall for a clear gain.
  Seek at most half a point behind refitting.
  Do not claim faster learning unless total
  costs fall on both clocks at the same cap.
  These are training exclusions again. No
  dev or test. Prefix `d28tv`, 2026-12-30
  Pacific.
