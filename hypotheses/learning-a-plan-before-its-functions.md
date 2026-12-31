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

## The frozen policy beats longer search on the full bill

![CPU, elapsed time and solve rates including practice](../reports/learning-value-20261221/the-cost-of-a-frozen-policy.png)

**Freeze the policy before assigning meanings
and keep just its byte weights, templates
and final assignments for deployment.**
At 125k it solved **75.03%** on excluded
training sources against 73.70% for fixed
650k, up 1.33 points [0.20, 2.46]. On
programs of at least four operations that was
60.49% vs 58.01%, up 2.48 [0.43, 4.57].
Wrong submissions fell from 20.12% to
18.18%, down 1.93 points [0.87, 3.03].
Median CPU fell 18.01% and elapsed 3.55%.

* Pay for fresh ungraded practice at 100k,
  masking, choosing the desired example,
  identifying functions, training prices,
  learning reusable expressions, running
  search and grading. The frozen learner
  fits a policy in parallel with identifying
  the functions. Both learners use the same
  practice and examples and pay in full.
  All searches used compiled loops on warm
  builds. Replaying extra limit choices,
  audits and the cost of developing this
  method are outside each standalone bill.
* Refitting on the entire archive once the
  guesses were in gave 75.06% at 125k. The
  frozen policy differed by −0.03 points
  [−0.28, 0.21] while using 0.64% less CPU
  and 3.37% less elapsed time. The small
  timing advantage includes overlap of
  learning with identification. It does
  not isolate the effect of compression.
* The median budget admitted 125k for both.
  At 150k elapsed time ran over by 0.62%
  for the frozen learner and 1.83% for the
  refit. Requiring both clocks to fit every
  repeat still admitted 125k for the frozen
  policy. The refit dropped to 100k and
  74.70%. Its worst 125k overrun was only
  0.56% elapsed. At a common 100k the frozen
  learner reached 74.65%, up 0.96 points
  [−0.18, 2.09] vs fixed 650k. The extra
  search matters to the conclusion.
* Chose limits from costs before inspecting
  scores. Audited clocks, training exclusions,
  ungraded lessons, guesses, prices and every
  submission. Paired 95% intervals by source
  after averaging observation draws. These
  describe task variation at the measured
  limits, excluding timing noise. Registered
  in `e3015958`, 2026-12-30 Pacific. Dev and
  test stayed out. Keep the verified learner
  for the ordinary named-program setting.

See `checkpoints/learning-value-20261221/`
for `d28tv-bills.json`, `d28tv-results.json`,
`d28tv.log` and `d28tvscore.log`. Under
`launch/` see `d28tvpractice.py`,
`d28tcteach.py`, `d28tvlearn.py`,
`d28tvgrid.py`, `d28tventry.py`,
`d28tvcell.sh` and `d28tvscore.py`.

## Before comparing compact policies with compact demonstrations

The archive compressed well. Can a small
policy retain useful preferences with less
storage than keeping the demonstrations?
This matters for a learner that has to
correct its earlier understanding of the
calls, after losing access to its original
experience.

* Use the same frozen policies on anonymous
  names, leads and final implementations as
  in [the first experiment](#better-functions-improve-a-frozen-search-policy).
  Force all inference to start from bytes
  actually decoded. Quantize each action's
  coefficients with its own symmetric scale,
  keeping the remaining parameters and
  templates unchanged. Pack signed values
  into 8, 4 or 3 bits. Drop rows rounded to
  zero. Repeat the 8-bit predictions as a
  check. Test both 10k and 100k, the latter
  primary.
* Beside nearest rounding try compensating for
  errors at 3 and 4 bits, inspired by
  [GPTQ](https://arxiv.org/abs/2210.17323).
  Work in the original feature order. At
  every rounding step adjust the unrounded
  coefficients to minimize the change of the
  predicted logits on just the anonymous
  training lessons, with a diagonal penalty of
  1% of the mean positive diagonal of their
  second moment. Use the same scales. No
  gradients from the solver or final grades.
* Check both archive encodings. First keep
  the earlier serialized records. Also
  encode signatures once per name, store
  only the referenced indices and output
  type in each step, and remove the repeated
  field names and singleton lists. Recover
  all original lessons and choices exactly.
  Compress both policies and archives with
  zlib level 9. Include cues for translating
  templates and the stored leads. Include
  the final choices with the archive too.
  Compare also to retaining just the compact
  lessons, without choices. Report state
  after learning, excluding transient memory,
  metadata for audits and the common engine.
* Look for at least 20% saving vs the
  compressed compact archive while losing at
  most 0.25 points vs double precision, no
  more than half a point at four or more
  steps and at most 2% more attempts at 100k.
  Check sign and size of effects at 10k.
  Prefer fewer bits, then nearest rounding
  if both pass at the same width. Attribute
  a benefit to compensation only with a
  positive lower paired 95% bound on solves
  or a clear improvement in price agreement,
  distinguishing these outcomes.
* Freeze before grading. Use the same
  observation draws, folds and orders, pair
  by source and independently replay all
  programs. No total time claim or dev
  comparison. Prefix `d28tw`, 2026-12-30
  Pacific.

## Three bits per weight save a third of the compressed archive

![Costs and solve rates after packing and compressing both sides](../reports/learning-value-20261221/three-bit-policies-and-compact-lessons.png)

**After adjusting for rounding errors, three
bits per weight worked.** A policy including
templates, names and leads occupied **66.83%**
of the compact archive, ranging from 65.51%
to 68.28%. On excluded training sources it
solved **74.73%** at 100k vs 74.81% at full
precision, down 0.08 points [−0.30, 0.13].
On longer tasks it reached 60.17% vs 60.11%.
It used 100.16% of the attempts and 100.13%
of the executions. At 10k it reached 68.69%
vs 68.91%, down 0.22 [−0.46, 0.01].

* At three bits, nearest rounding lost 0.80
  points on longer tasks [0.30, 1.32] at
  100k. Updating the remaining weights to
  compensate raised agreement on rounded
  prices from 74.58% to 88.34%, up 13.76
  points [13.38, 14.13]. It raised solves
  on longer tasks by 0.86 points [0.38,
  1.36]. Overall it gained 0.17 points
  [−0.13, 0.48] at 100k and lost 0.08
  [−0.39, 0.23] at 10k. The evidence for
  better solves is limited to longer tasks
  at the higher limit.
* **A simpler option** is four bits rounded
  to nearest. It used 77.09% of the archive,
  solved 74.79% [−0.23, 0.20 points vs full]
  and used 100.15% of the attempts. At four
  bits compensation improved price agreement
  by 5.14 points but changed solves by only
  0.04 [−0.17, 0.25] at 100k.
* Both sides use zlib level 9. Recovering
  each original demonstration and refit
  choice was exact. With choices omitted
  from the compact archive, the corrected
  three-bit ratio was 68.28%. Against the
  original compressed archive it was 60.27%.
  The byte representation took 133.39% of
  the compact archive. Its submissions and
  work reproduced the earlier byte policy
  throughout. The new packing also changed
  the byte serialization slightly.
* Rebuilt the evidence, decoded every
  policy before binding it, checked a sample
  of intermediate stationarity conditions
  during compensation and regraded all
  submissions. The paired 95% intervals
  resample sources after averaging orders
  and observation draws. The registered
  rule used point estimates. The interval
  for three bits still admits a loss over
  0.25 points overall. These are retained
  bytes, excluding runtime expansion and
  training costs. The policy cannot recover
  the original data. No claim about speed,
  dev or test. Registered in `448cc151`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tw-plans.json`, `d28tw-ledgers.json`,
`d28tw-frozen.json`, `d28tw-results.json`,
`d28tw.log` and `d28twscore.log`. Under
`launch/` see `d28twpack.py`, `d28twwhere.py`,
`d28twgrid.py` and `d28twscore.py`.

## Before asking for a few meanings on a new request

Imagine a solver with a familiar set of
operations and an archive of plans written
in a different language. It can ask a second
learner which operation it thinks a name
denotes. Can the solver learn **what to ask
for** from the plans alone?

* Give the solver the frozen double-precision
  policy, templates and input signatures from
  [the original comparison](#better-functions-improve-a-frozen-search-policy).
  On each new request hide all assignments.
  Allow a single round of questions on 12.5%
  of the names in the teaching data, rounding
  up, and repeat with 25%. Answers come from
  the final estimates of the learner with
  leads in forward order, including mistakes.
  No truth key. No sharing across requests.
* Use the predicted probabilities on this
  request. Rank a name by the sum of its
  own mass and the mass of each learned
  function using it, once per function.
  Compare the same rule on priors alone,
  request-dependent probabilities ignoring
  the learned functions, random names
  and an independent permutation of which
  request supplies the predictions. Freeze
  all questions before reading any replies.
  Break ties using the same seeded random
  order. Report the union over requests too.
* Assign meaning only to selected names.
  Divide remaining primitive mass equally
  among unassigned operations. All ordinary
  operations remain available. Only build
  templates whose dependencies are known.
  Renormalize over available actions. Check
  the unrestricted case against the earlier
  solver and include fixed search and zero
  replies. Track attempts and wrong answers.
* Primary comparison at 100k and 12.5%.
  Seek a point over prior, shuffled and
  random choices with positive lower paired
  95% bounds against prior and shuffle.
  Require at least half the advantage of
  full communication over fixed search,
  no decline on longer requests vs prior
  and at most 2% extra attempts vs prior.
  Require a separate positive bound against
  ignoring templates to credit them. Check
  10k and 25% for consistency. Pair by
  excluded training source, averaging the
  same observation draws first. Verify
  frozen answers independently. This tests
  access to assignments on a cold request.
  A long-lived cache could pay once for
  each name and change the tradeoff.
  No time claim, dev or test. Prefix
  `d28tx`, 2026-12-30 Pacific.

## Before sharing the implementation

The [planner](../experiments/traced_fragments/symbolic.py)
trains on anonymous postfix paths. The
[packing code](../experiments/compact_prices.py)
can be used independently with a linear
action policy. Check the public versions
against the research versions without
revising any comparison.

* Repeat fitting on the same masked
  training programs, using only call
  IDs, argument types, input references
  and one desired example per submission.
  Require identical templates and
  coefficients. Compare both public
  compact recipes, nearest four bits and
  compensated three bits, to the earlier
  decoded models. Check the public
  eight-bit version too.
* Start from these policies without the
  old demonstrations. For all orders
  and observation draws compare every
  final word and every rounded price on
  every excluded training request. Also
  compare the original and shuffled
  assignments in full precision. Replay
  the selections for the smaller round
  of questions in the current-request
  comparison. Check priority, active
  templates, words and prices.
* Require 100% agreement on executable
  inputs to claim reproduction. The
  results use the same unmodified solver,
  whose answers have already been graded.
  No new solver timing, dev or test.
  New Python serialization headers can
  change stored size. Report it separately.
  Prefix `d28ty`, 2026-12-30 Pacific.

## The public planner reproduces both complete and partial assignments

![Price matches per representation and solve rates from the reference](../reports/learning-value-20261221/public-planning-without-implementations.png)

**The [public planner](../docs/GUIDE.md#learn-a-planner-before-identifying-the-calls)
matched 100% of the executable functions
and rounded prices at each precision.**
The check covered all final assignments
and training exclusions, first and shuffled
guesses at full precision, and the smaller
request-specific selection with templates.
Priority scores matched to numerical precision
and selected names agreed exactly.

* Refit from masked paths and a desired
  example per path. Templates and decoded
  coefficients were identical. Verified
  assignments in a separate process without
  any teaching examples. Cached each version's
  deterministic feature computation during
  the check. The solver and grader did not
  change. The figure repeats the previously
  graded outcomes for these inputs.
* With the public Python representation,
  zlib-compressed three-bit policies including
  the leads use 67.44% of the compact archive,
  from 66.11% to 68.90%. Plain four bits use
  77.73%. These differ slightly from the
  earlier tuple encodings. No timing claim.
* The example in the guide and focused tests
  passed, including unassigned calls, aliases,
  repeated calls within templates and packing
  signed weights across byte boundaries.
  Implementation and registration in
  `a4d0640a`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28ty-policies.json`, `d28ty-results.json`,
`d28tyfit.log` and `d28tycheck.log`. Under
`launch/` see `d28tyfit.py` and `d28tycheck.py`.

## A plan can tell the learner which names to ask about

![Request-specific choices and controls at two levels of access](../reports/learning-value-20261221/choosing-which-meanings-to-request.png)

**Ask about the operations expected to be
useful either directly or inside a learned
function.** At a 12.5% allowance, the planner
asked about 12.53% of the names after rounding.
It solved **72.58%** at 100k vs 69.41% with
a fixed list. This gained 3.17 points [2.01,
4.31] and used 14.69% fewer attempts. On
longer tasks it gained 2.67 [0.64, 4.78].
Wrong answers were 18.96% vs 18.90%.

* Choosing only by predicted direct calls
  gave 70.68%. Accounting for learned
  functions gained 1.90 points [1.13, 2.68]
  and more than doubled the share that could
  be compiled from 18.64% to 37.04%. The
  prior made 59.03% available. Compiling
  the right functions mattered more than
  compiling many.
* A different request's priorities gave
  68.06%, a gap of 4.51 points [3.50, 5.55].
  Random names gave 64.54% and no answers
  gave 64.34%. With no answers the policy
  charges all ordinary operations equally.
  The ordinary fixed prices reached 69.80%.
  All replies gave 74.78%. The learner kept
  55.70% of that gain over fixed prices.
* At the 25% allowance, 74.14% solved kept
  86.97% of the gain. This cost 4.56% more
  attempts than asking for everything. At
  10k the smaller and larger allowances
  reached 66.28% and 68.19% vs 61.15% and
  64.54% with the prior. The smaller one
  still cost 11.48% more attempts than
  full communication at 100k.
* **The restriction resets on each request.**
  The union of the smaller sets reached
  64.21% of names, and the larger sets
  reached 83.70%. The sender already learned
  every assignment. This result concerns
  access to those guesses. Training them,
  caching replies and time to compile the
  smaller libraries are separate questions.
* Froze queries before opening replies.
  The initial run failed before producing
  a fold. With zero replies, NumPy returned
  an integer array for the empty weighted
  count, losing fractional probabilities.
  Retried from the identical frozen requests
  and replies with floating point counts.
  Verified queries, assignments, templates,
  parity with unrestricted search and
  regraded all submissions. Paired 95%
  intervals by excluded training source
  after averaging observation draws.
  Registered in `8e73c997`, 2026-12-30
  Pacific. No dev or test.

See `checkpoints/learning-value-20261221/`
for `d28tx-questions.json`, `d28tx-answers.json`,
`d28tx-frozen.json`, `d28tx-results.json`,
`d28tx.log`, `d28txfix.log` and
`d28txscore.log`. Under `launch/` see
`d28txask.py`, `d28txanswer.py`,
`d28txgrid.py`, `d28txfix.py` and
`d28txscore.py`.
