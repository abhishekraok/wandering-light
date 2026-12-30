# Can the learner rebuild useful operations after losing them?

## Before changing the initial language, 2026-12-26 Pacific

A hard test of a system that grows its own code is to
remove useful code supplied by its author. Can it
reinvent what it needs? [DreamCoder](https://arxiv.org/abs/2006.08381)
motivates learning new primitives. Here the solver starts
with an explicitly reduced language. Contrast the value
of invention with its value when the original actions are
available. An apparent benefit could come entirely from
relearning the missing operations.

### Choose operations using the machine alone

* Use the [reconstruction study](traced-learning-prices-without-requests.md)
  which asked the solver to express one operation using
  others. Its task-independent example problems let us
  choose potentially redundant actions without seeing
  demand. A preliminary scan of the original probes found
  apparent alternatives for 54.62% of the eligible targets.
  This includes familiar operations such as addition
  and minimum. Some alternatives may be coincidences.
* Rank verified reconstructions by number of actions
  including reads, then target name and action sequence.
  Limit them to eight actions. Require agreement on
  valid examples of the target from the four other
  exploration seeds, with independent concrete replay.
  Check actual expansion and types. Walk in order and
  remove the target unless it is already removed or
  needed for a chosen reconstruction, or any ingredient
  has been removed. Keep emitted operations unchanged.
  The solver can still use the same underlying VM.
  The missing shortcuts disappear as **choices**. The
  learner does not receive their definitions or the
  reconstructions.
* These tests do not prove equivalence. In particular
  valid examples need not expose differing domains.
  Measure agreement on the original and additional
  probes together for any recovered functions, requiring
  the original argument types. Count binary functions
  matching with arguments exchanged as well, recording
  that separately. Count candidate calls only when
  executing them as actual actions on correct paths.
  Use these diagnostics after freezing the learner.

### Learning and performance

* Compare the original and reduced languages on training
  only. Remove dependence on handcrafted prices, numeric
  features and inverse operations. Use equal starting
  prices, the [anonymous relation encoder](traced-relational-transfer.md),
  forward search, call caching and lazy evaluation.
  No external solutions, grades or solution metadata in
  practice. Keep request order, refresh points and seed
  fixed across languages. Vocabulary size for the
  schedule stays at the original size.
* Use one pass of 25k practice. Compare learning only
  prices with also learning functions, keeping them
  [unavailable until deployment](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  so the two versions see exactly the same programs.
  Rebuild and check every history and estimate. Deploy
  on tune at 100k, the usual first order. Check the
  wrong-answer rate and longer problems, then replay
  grades independently.
* Primary measure is how much the gain from invention
  increases on removing actions. Predict a wider gain,
  covering at least a quarter of the initial loss from
  removal. Advance to all orders and excluded training
  sources if the initial loss is at least a point, the
  change in gains is at least half a point and the
  reduced learner with inventions improves both overall
  and on 4+. Also advance if the reduced learner with
  functions matches the original with functions to
  half a point at 15% lower CPU and elapsed, or beats
  it by a point at covered cost with no 4+ regression.
  On transfer require a positive paired 95% lower
  bound for a larger gain. Check whether the advantage
  comes from recovering the particular missing actions
  or inventing different code.
* Include preparation, practice, deployment and grading.
  This is a test of whether a learner can compensate
  for its initial language, not a proposal to spend
  compute constructing a restricted language in service.
  Report construction separately. To credit a solve
  advantage give the cheaper baseline 10%, 25%, 50%,
  then twice as much search and keep doubling until
  both clocks cover. No dev or locked test. Evidence
  prefix `lost` in `checkpoints/learning-value-20261221/`.

## Rebuilding familiar operations leaves a large gap

The reduced learner rebuilt **23.81% of the missing
operations** on machine probes. Matches accounted
for 10.42% of its learned definitions but **34.04% of
learned calls** on correct tune solutions and appeared
in 22.99% of those solutions. This is substantial reuse
without evidence for a greater benefit from learning.
Stop here.

| Initial language | Prices only | Also learn functions | 4+ prices | 4+ both | Wrong with both |
|---|---:|---:|---:|---:|---:|
| Ordinary | 68.38% | 69.76% | 57.52% | 60.18% | 15.12% |
| Reduced | 63.57% | 64.26% | 56.64% | 54.87% | 15.46% |

* Same 25k practice and 100k deployment. Addition,
  multiplication, increment, square, absolute value,
  both binary extrema, map square and filter odd
  all had matching definitions used in correct
  solutions. No matches needed reversed arguments
  alone. Reports of recovery mean agreement on finite
  probes. The machine can still execute the same
  primitive code inside other operations.
* The missing choices appeared in 44.14% of original
  practice submissions. Practice answer coverage
  fell from 73.60% to 69.56%. On the reduced machine
  63.10% of correct deployment solutions called
  a learned function vs 43.35% on the original.
  Yet the gain from learning functions **shrank**
  from 1.37 to 0.69 points, with 4+ down 1.77
  points on the reduced machine. Even giving prices
  alone the first covering cap (110k ordinary, 100k
  reduced), both changes are the same.
* The reduced learner also cost more overall.
  At 400k, the first covering cap for the original,
  original prices solved 69.42% and original prices
  plus functions solved 71.13%. The deficit grew from
  5.84 to 6.87 points. The reduced learner with both
  used 11.14% less CPU and 10.65% less elapsed than
  its 400k control. This is one order on tune, with
  no joins and only anonymous relations.
* 50.77% of eligible targets had a reconstruction
  after extra probes. The ordering and dependency
  rule removed 20.59% of the whole vocabulary. For
  97.62% of those removals all four additional seeds
  supplied valid probes. The extra check and selection
  took 39.52 CPU and 40.37 elapsed seconds beyond
  the earlier reconstruction study, separate from
  all solver costs above.

Verified action availability, matched training
histories within each language, refitted prices,
reloaded definitions and replayed grading. See
`launch/{lostops.py,lostrun.py,lostverify.py,lostgrid.py,lostfind.py}`,
`lost-language.log`, `lost-ops.json`,
`lost-probe.json` and `lost-results.json` in the same
directory. 2026-12-26 Pacific.

## Before asking a departing machine to teach its successor

A working solution may depend on a call the next
machine lacks. If that call is used in many places,
can its behavior teach a substitute for all those
old solutions at once? This differs from [learning
the same operations by chance](#rebuilding-familiar-operations-leaves-a-large-gap)
and from [recoding answers with more choices](traced-recoding-solutions.md).
The old operations can be queried during migration.
Only the smaller machine runs after migration.

* Start with verified non-tune experience at 100k
  using equal prices. Drop the same 20.59% of
  actions as in the first comparison. These are
  known to have short approximate replacements.
  Pass only their identities to the learner. Keep
  the old answers and visible training examples.
  Do not pass along any replacement code, old
  probes, reference solutions or withheld pairs.
* For each missing action in a verified path,
  generate examples of its behavior using the
  earlier synthetic type panel. Ask a forward
  solver with the surviving operations to match
  up to eight random successful examples at
  100k attempts using equal prices and no joins.
  Check the returned implementation against all
  successes on that panel and independent inputs.
  Save the first matching program only when it
  passes both, with no retry or adaptation.
  No old bodies anywhere in the new executable
  menu except as constituents of surviving actions.
  Audit expansions and agreement on the archived
  examples. Report domain mismatches too. Neither
  a finite test nor equality on past calls proves
  the learned implementation correct.
* Retain old solutions that use only available
  calls. Compare to also restoring usable
  replacements as functions. Include a control
  learning from the same additional solutions
  by inlining the substitute code. Fit the same
  PCG policy and 96 new functions using the new
  vocabulary. Deploy each at 100k on tune,
  with equal fallback prices and no backward
  steps. Include starting over at 100k practice
  and retaining access to all the original calls.
  Charge for probes, search, checking migrated
  examples, fitting, deployment and grading. Treat
  old experience as already paid for and show
  total costs including it for a new learner.
* Predict recovering at least half the lost
  practice paths without searching on them. Try
  on excluded sources if recovering the calls
  also gains a point of tune solves over keeping
  just the surviving solutions, loses no 4+
  solves and remains cheaper than starting over.
  Before claiming broader transfer, test removals
  chosen without checking reconstructibility.
  No dev or locked test. Prefix `d28lj`.
  2026-12-29 Pacific.

## Rewriting old answers recovered most of a selected loss

![A departure lesson on tune](../reports/learning-value-20261221/teaching-a-new-machine-old-operations.png)

**Keep the old programs if they are already
available.** Removing 20.59% of operations
invalidated 47.69% of verified programs.
Learning a replacement per missing call and
inlining it in those programs recovered **76.03%**
of affected answers. On tune this gained 14.09
solve points over keeping only the intact answers,
paired 95% interval by source [+9.12, +19.22].
The replacements can help even if they never
enter the next solver as named operations.

| Practice after the change | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep intact | 56.70% | 52.21% | 18.90% | 16.21 | 3.23 |
| Start over | 65.98% | 57.52% | 17.18% | 97.95 | 14.74 |
| Restore as calls | 69.42% | 60.18% | 16.15% | 17.07 | 7.42 |
| Rewrite old answers | 70.79% | 61.95% | 16.49% | 16.26 | 7.35 |
| Keep original machine | 70.79% | 61.06% | 15.46% | 10.72 | 3.10 |

* Every missing call used by a solution
  had a match on its demonstration. Only
  88.24% passed the wider check. Of those,
  13.33% gave some result where the old call
  failed. Substitution covered 76.98% of lost
  paths before checking on old examples. All
  retained paths replayed successfully on the
  shown inputs, with independent regrading at
  deployment. Different domains and finite
  examples preclude an equivalence claim.
* Restoring calls gained 12.71 points
  [+7.69, +17.91] over intact only and
  3.44 [−1.03, +7.96] over starting over.
  Rewriting gained 4.81 [+0.70, +9.19] over
  starting over while saving 83.40% CPU and
  50.13% elapsed on migration, including all
  checks for transfer, fitting, deployment
  and grading. Charge the old practice too
  and rewriting costs **20.14% more CPU and
  43.55% more elapsed**. Timings are single
  measurements. Elapsed for both transfer
  deployments was unusually high. [Regrading](traced-composing-practice-questions.md#a-correct-but-expensive-answer-explains-most-of-the-extra-cpu)
  traced the delay to an expensive correct answer.
* These removals were selected for short
  reconstructions. Old practice used backward
  steps as well as forward search. Fresh practice
  and every deployment used forward search only.
  Next match practice as well, test unselected
  removals and check on excluded sources.
  Old and new machines share an underlying
  interpreter. The change is to available actions.
* Registration `3cbe1db9`. In
  `checkpoints/learning-value-20261221/` see
  `lost-ops.json`, `d28ld-uniform.rows.jsonl`,
  `d28lj-removed.json`, `d28lj-inline.npz`,
  `d28lj-results.json`, `d28lj.log`,
  `launch/d28ljmentor.py`, `launch/d28ljentry.py`,
  `launch/d28ljcell.sh` and `launch/d28ljgrid.py`.
  2026-12-29 Pacific.

## Before changing the available calls at random

Can a system preserve a useful skill when its
next machine is chosen without reference to the
answers it could recover? Test migration on
sources excluded from earlier and later practice.
The primary comparison rewrites old solutions,
because it requires no extra actions at deployment.

* Hold out whole program sources using the existing
  training folds. Keep tune and dev outside this
  comparison. Use the previous selected removals
  as a positive control. Separately sample 20.59%
  of the entire starting vocabulary uniformly
  without replacement, independently for Python
  random seeds 41213, 88069 and 651533. No
  retries or screening of machines.
* Match forward search in old practice, new
  practice and deployment at 100k attempts.
  Equal initial prices, type delays, lazy calls,
  selective practice verification, PCG and 96
  inventions as above. No backward steps anywhere.
  For constants only, supply varied dummy inputs
  because the solver needs a nonempty stack.
  Require an input-independent path and validate
  it on the empty stack. Keep every other
  substitution rule fixed from the first test.
* Compare keeping intact answers, restoring
  functions, rewriting, and starting over.
  Include a cheaper way to use damaged programs.
  Learn functions from intact programs and
  include surviving operation counts from
  damaged ones in the price fit. Compare to
  the intact machine too. Check transfer paths,
  function ingredients and all grades. Count
  calls which work outside the old domain.
* Report solve, wrong, 4+, recovery and time
  by machine. Sum clocks over folds, counting
  the old practice separately. One timing per
  fold and method. Average paired outcomes on
  the random machines before resampling sources
  and report variation across machines. Treat the
  source intervals as conditional on those draws.
  Keep the selected case separate.
* Expect rewriting to recover at least a third
  of the damaged solutions on average under random
  loss and beat keeping intact ones with a positive
  lower 95% solve bound and no loss on 4+.
  To justify migration over a fresh start require
  a lower bound above −1 point against starting
  over, at least 10% lower CPU and elapsed after
  the change and a solve gain over using partial
  programs. A claim at equal spending would need
  repeated timing and budget coverage.
  No dev or locked test. Prefix `d28ll`.
  2026-12-29 Pacific.

## Migration after random changes comes close to starting over

![Solutions restored and new solves after random removals](../reports/learning-value-20261221/changing-the-machine-at-random.png)

**Rewriting kept most of the value of experience.**
On sources excluded from practice, it gained
6.82 solve points [+5.89, +7.78] over keeping
only intact answers and 6.58 [+5.62, +7.55]
over learning from the surviving calls of damaged
ones too. It gained 6.27 points on 4+ over intact
[+4.86, +7.73]. The old and new machines both
used forward search only.

| Random changes | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep intact | 54.93% | 36.38% | 17.60% | 102.28 | 16.16 |
| Add partial counts | 55.17% | 36.66% | 17.62% | 99.44 | 16.19 |
| Start over | 61.97% | 42.74% | 16.72% | 239.40 | 35.73 |
| Restore calls | 62.30% | 43.02% | 15.70% | 89.21 | 16.39 |
| Rewrite | 61.75% | 42.65% | 15.94% | 87.87 | 16.30 |
| Original machine | 68.34% | 50.00% | 15.05% | 79.14 | 13.81 |

* **Missed the comparison with restarting.**
  Rewriting saved 63.30% CPU and 54.37%
  elapsed after the change. The solve difference
  was −0.23 points [−1.10, +0.66], just outside
  the one-point tolerance. It reduced wrong answers
  by 0.78 points. Keeping replacements callable
  instead gained 0.55 points over rewriting
  [+0.10, +1.03] and 0.32 over starting over
  [−0.58, +1.26]. This secondary comparison
  deserves a separate test. Including the old
  practice reduced the average savings of rewriting
  to 6.24% CPU and 0.62% elapsed. These are single
  timings summed over folds, then averaged over
  machines. No equal-spending claim.

| Change | Answers damaged | Used missing calls recovered | Damaged answers repaired | Rewrite solves | Restore calls | Start over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 42.07% | 46.74% | 67.03% | 63.71% | 64.00% | 64.30% |
| B | 35.54% | 53.33% | 76.02% | 65.27% | 66.05% | 62.06% |
| C | 46.96% | 63.29% | 38.80% | 56.26% | 56.84% | 59.57% |
| Selected control | 43.97% | 87.37% | 80.41% | 66.83% | 66.29% | 65.71% |

* The random removals follow the registered seed
  order. They damaged 41.52% of practice answers
  on average. The learner recovered 54.45% of
  missing operations that had been used. Of
  those, 7.21% returned some answer where the
  original operation refused. Replacements covered
  60.82% of damaged solutions before replay and
  60.62% survived. Recovery of operations alone
  predicts little about recovery of programs.
* Even on the selected control, the gain over
  starting over narrowed to 1.12 points
  [−0.15, +2.42]. With the same removals the
  examples drawn for a call can change between
  folds because practice changes which operations
  need to be taught. All learned function bodies
  expanded from the allowed calls. The restored
  calls themselves use only the surviving actions.
  Replayed transferred paths on visible pairs
  and independently checked all grades.
* Paired 95% intervals resample sources keeping
  their outcomes on all the machines together.
  They condition on the fitted models and these
  changes. A large spread across machines is a
  reason to avoid generalizing the pooled result.
  No tune, dev or locked test in this comparison.
* Registration `7bca6b20`. In
  `checkpoints/learning-value-20261221/` see
  `d28ll-results.json`, `d28ll.log`,
  `d28ll-41213-removed.json`, `d28ll-88069-removed.json`,
  `d28ll-651533-removed.json`, `d28ll0-old.rows.jsonl`,
  `launch/d28llgrid.py`, `launch/d28llentry.py`,
  `launch/d28llmentor.py` and `launch/d28llcell.sh`.
  2026-12-30 Pacific.

## Before explaining variation between the random machines

The partial runs suggest raw operation recovery
can disagree with program recovery. After all
folds have finished, count how often each missing
name appears in damaged answers and whether all
the names each answer needs were recovered.
Compare observed eligibility for replay with
the expected eligibility after randomly assigning
the same number of successful recoveries to used
missing names within a fold, both overall and
within signature. Use exact sampling probabilities.
Measure the share of still-lost programs blocked by
the most common failed name and check whether
its identity changes across folds. This describes
the measured variation. It cannot establish that
one extra operation would restore those programs.
No further search. Prefix `d28llfreq`.
2026-12-30 Pacific.

## Before losing the old machine without warning

Can the learner preserve experience after it has
already lost access to an operation? An old answer
ending in the missing operation may still show how
to use it. Run the arguments on the surviving
machine and use the archived final answer as the
result of that call. For example, if a successful
procedure ends in a missing reduction, the part
before it can still produce lists whose reductions
are known. Learn one substitute from those examples
and apply it inside other programs.

This uses the same principle as [learning from a
caller](traced-learning-from-callers.md) but needs
neither an internal trace nor search through a
caller. The teacher supplies whole answers from
ordinary practice. No access to it after the change.

* Use the same unselected random machines,
  source exclusions and practice as the previous
  comparison. Save a reduced archive before
  fitting. Include the shown pairs and identifiers
  for verified practice answers, and their action
  sequences. Exclude grading pairs, executable code
  from the old answers and intermediate values.
  Give the learner only the surviving menu and
  signatures of absent names. Call names are keys.
* Find every solution where the sole missing
  operation is the final action. Recompute its
  arguments from the archive. Group distinct
  input and output pairs by missing operation.
  Fit the same 100k replacement search using
  up to eight examples. Require agreement on
  all available examples. No adaptation or retry.
  Rewrite the archive, retaining only paths
  that replay on their shown examples. Fit the
  same PCG policy and 96 functions. Use only
  surviving operations and their compositions
  at 100k deployment.
* Contrast with keeping only repaired answers
  that supplied the examples. Measure how often
  substitutions recover programs that provided
  no demonstrations and the gain in new solves
  from their reuse. Check whether the fitted
  replacements also work on the old synthetic
  panels **after** locking training and inference.
  Regrade everything independently. No use of
  those diagnostics by the solver.
* Compare intact-only, partial counts, asking
  the old machine and starting over from the
  preceding experiment. Charge for making the
  reduced archive, migration and deployment,
  giving lifetime costs separately. Keep the
  matched forward search and pair sources across
  the same machine draws. One timing per cell.
  Expect recovering a quarter of damaged
  solutions overall and at least 10% of those
  offering no demonstration. Require a positive
  lower 95% solve bound over intact-only and
  no loss on 4+ to follow up. Attribute a solve
  advantage to reuse beyond demonstrations
  only if its lower bound is positive too.
  No dev or locked test. Prefix `d28ln`.
  2026-12-30 Pacific.

## Recovering more names can restore fewer solutions

![Where missing operations mattered](../reports/learning-value-20261221/which-missing-calls-block-recovery.png)

**The most important missing calls differ by
machine.** On change C the solver found the most
substitutes as a fraction of missing names, yet
covered the fewest affected programs. It missed
the length operation. That was the most common
blocker on every fold of C. Conversely, on B it
restored a much more useful set than a random
choice with the same argument signatures.

| Change | Eligible to replay | Random recovery | Random within signature | Leading blocker | Share of still-lost answers | Sole missing call |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 67.46% | 43.21% | 54.42% | Remainder | 23.53% | 22.88% |
| B | 76.02% | 49.33% | 40.27% | Zero | 37.23% | 32.98% |
| C | 39.00% | 58.65% | 56.25% | Length | 39.43% | 33.75% |
| Selected | 80.82% | 85.29% | 84.90% | Increment | 64.74% | 62.63% |

* Eligibility requires every missing operation
  in an old answer to have passed the panel.
  The random columns integrate over assignments
  without replacement of the observed number
  of successes, within each fold. The last two
  columns both use all answers still lost after
  replay as their denominator. A substitute
  can pass these checks and still change
  behavior. The leading blocker changed to
  powers of two on the last fold of A and to
  taking a prefix on the last selected fold.
* The initial answers for remainder and length
  failed broader checks. For zero, the proposed
  computation read an input supplied only because
  the interface requires a nonempty stack, so it
  was rejected. More informed demonstrations and
  binding free arguments are different remedies.
* Retrospective analysis registered in `4e751607`.
  See `checkpoints/learning-value-20261221/`
  for `d28llfreq-results.json`, `d28ll-results.json`,
  `launch/d28llfreq.py` and the models there, for
  example `d28ll-651533-0-inline.npz`.
  2026-12-30 Pacific.

## Before choosing which failures to teach again

**Can a learner prioritize repairs by the work
it could restore?** A missing operation may be
popular yet always appear beside another lost
one. Estimate the value of an attempt from the
current damage to whole solutions. Use
[counterexample-guided synthesis](https://people.csail.mit.edu/asolar/papers/Solar-LezamaTBSS06.pdf)
to correct a proposed substitute. The check here
is a finite panel, so even a pass can be wrong.

* Use the saved old forward practice on the
  existing source folds. Choose new random
  machines removing the same fraction uniformly
  without replacement, Python seeds 197647,
  80153, 223889, 577831, 389381 and 654379.
  No selection by recovery. Use identical initial
  demonstrations for each method. Keep the old
  success panels and the same fresh challenge
  panel from the earlier transfer. Reserve seed
  392999 for an additional check after freezing.
* First reproduce one search per used missing
  action with up to eight examples and 100k
  attempts. Include a control binding dummy
  reads to an available constant of the same
  type, testing the closed result on the empty
  stack. Use this binding throughout the rest.
  If a proposed action fails a known successful
  example, append the first counterexample and
  retry. Compare adding a random unused example
  instead. Stop at sixteen examples, a miss,
  or a cumulative 100k attempts for the action.
  Compare to drawing up to sixteen examples
  once. Check every retained replacement against
  all successful calls in the supplied panels.
* For a scarce budget of 10k attempts per used
  missing action **pooled** across losses,
  compare active teaching with a separate 10k
  allowance each and with the same pool
  distributed in random order or by frequency.
  The proposed priority is the sum, over old
  answers, of one divided by the number of
  distinct missing operations still needed in
  that answer. Drop answers already blocked by
  a final failure. Update after each operation.
  The frequency control counts old answers
  containing an operation once. Keep the same
  cumulative 100k ceiling per action. Break ties
  by the same seeded random order.
* Replay archived answers in full after
  substitution. Report the fraction of damaged
  programs recovered, 95% intervals resampling
  machines, the share of substitutes that pass
  the extra panel, attempts, CPU and elapsed.
  Average folds within a machine using damaged
  solutions as weights. Rotate timed fits and
  charge for generating the examples, search,
  checking and rewriting. This measures migration
  only. No deployment comparison yet.
* Take active feedback to deployment if it gains
  five recovery points over binding alone, wins
  over both random additions and a longer initial
  lesson on average and gives up at most two
  points on the extra check versus binding.
  Prefer adaptive priorities if they gain at least
  two points over frequency and five over random
  order while recovering at least 90% of the
  unrestricted active gain over no repairs.
  Otherwise retain the simplest competitive rule.
  No dev or locked test. Prefix `d28lo`.
  2026-12-30 Pacific.

## Final answers taught substitutions useful inside other programs

![Transfer after losing access to the old machine](../reports/learning-value-20261221/rebuilding-from-old-answers-alone.png)

**An incomplete replacement can preserve useful
experience.** On average the learner recovered
51.58% of damaged programs without access to the
old machine. It repaired 36.67% of damaged programs
that supplied no demonstrations. Reusing the
repairs on those programs raised solve rates on
new sources from 59.83% to **60.71%**, a gain of
0.88 points [+0.43, +1.33]. At 4+ the gain was
0.80 [+0.05, +1.54].

| What survives | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact answers | 54.93% | 36.38% | 17.60% | 102.28 | 16.16 |
| Also partial counts | 55.17% | 36.66% | 17.62% | 99.44 | 16.19 |
| Also repaired demonstrations | 59.83% | 40.40% | 16.59% | 96.04 | 17.06 |
| Intact and all repairs | 60.71% | 41.20% | 16.54% | 95.49 | 17.23 |
| Ask the old machine and rewrite | 61.75% | 42.65% | 15.94% | 87.87 | 16.30 |
| Start over | 61.97% | 42.74% | 16.72% | 239.40 | 35.73 |

* The archive exposed examples for 72.01%
  of missing calls used in old solutions.
  Implementations for 52.07% agreed on every
  available example. Of those, only **60.29%**
  passed all successful examples in an independent
  synthetic check. Some even worked where the
  originals refused (11.74%). Look for correctness
  in context before requiring exact substitution
  everywhere. Here a rewritten program had to
  pass its old visible examples. This gives no
  guarantee about inputs outside them.
* Averages mask important differences. On A,
  B and C, respectively, the archive recovered
  61.53%, 62.50% and 30.69% of damaged answers.
  The resulting models solved 63.03%, 63.91%
  and 55.19% on excluded sources. Keeping just
  the repaired demonstrations in addition to
  the intact answers solved 62.74%, 62.01%
  and 54.75%. The latter control computes all
  repairs too, but withholds repairs learned
  from other programs from its policy fit.
* Reuse gained 5.78 points [+4.93, +6.64]
  over intact answers and lost 1.04
  [−1.84, −0.29] versus asking before losing
  access. Against restarting it lost 1.27
  [−2.10, −0.42] while saving 60.11% CPU
  and 51.78% elapsed including archival,
  migration, deployment and grading. With old
  practice charged too it saved 3.06% CPU and
  spent 1.97% more elapsed. Single timings per
  cell, same controls as the preceding study.
  Paired 95% intervals by source conditional on
  these machines. Both follow-up criteria pass.
* The first audit compared Python tuples with
  JSON arrays. Verified that converting only
  the paths to lists resolved all mismatches.
  Recomputed demonstrations and substitutions
  agreed, every transferred answer replayed and
  independent grading passed. No rerun of the
  frozen fits, timing or searches.
* Registration `4e751607`. In
  `checkpoints/learning-value-20261221/` see
  `d28ln0-archive.npz`, `d28ln-41213-machine.json`,
  `d28ln-frozen.json`, `d28ln-results.json`,
  `d28ln.log`, `d28lnverify.log`,
  `launch/d28lnsnapshot.py`, `launch/d28lnentry.py`,
  `launch/d28lncell.sh`, `launch/d28lngrid.py`
  and `launch/d28lnverify.py`. 2026-12-30 Pacific.

## Teaching a counterexample helped more than prioritizing repairs

![Allocating a repair budget on new changes](../reports/learning-value-20261221/choosing-the-next-repair.png)

**Give the failed program a specific example it
missed.** On fresh changes of machine, retrying
with counterexamples repaired **82.07%** of
damaged programs. This gained 6.54 points
[+2.82, +10.05] over the control with bound
constants, 1.90 [+0.43, +3.70] over random
additions and 3.46 [+0.53, +7.14] over a
larger initial lesson. The same total attempt
ceiling applied per call. The active method
actually used 14.39% more attempts than the
binding control. Compare live solves next.

| How to learn a substitute | Repaired | Used missing calls learned | Budget used | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single lesson | 73.41% | 64.12% | 29.67% | 2.17 | 2.34 |
| Also bind dummy reads | 75.53% | 65.29% | 29.67% | 2.16 | 2.33 |
| Larger initial lesson | 78.61% | 68.32% | 31.57% | 2.69 | 2.90 |
| Add random examples | 80.17% | 69.18% | 33.53% | 2.43 | 2.62 |
| Add counterexamples | 82.07% | 72.14% | 33.92% | 2.36 | 2.53 |

| Active teacher at 10% of that allowance | Repaired | Used missing calls learned | Budget used | CPU seconds | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate allowances | 68.05% | 58.64% | 53.24% | 1.61 | 1.75 |
| Pooled in random order | 26.64% | 25.68% | 100.00% | 1.44 | 1.59 |
| Pooled by frequency | 66.23% | 35.07% | 100.00% | 1.55 | 1.68 |
| Pooled by remaining dependencies | 66.52% | 35.05% | 100.00% | 1.54 | 1.68 |

* **Keep separate allowances at low budgets.**
  Updating priorities was better than random
  order by 39.88 points [+26.14, +52.35].
  It gained only 0.29 [−0.84, +1.80] over
  frequency, retained 81.06% of full active
  recovery and lost 1.53 points to separate
  allowances [−8.43, +4.42]. The latter spend
  fewer attempts because a quick success cannot
  fund another call. They still took slightly
  longer on both clocks.
* Across changes, full active recovery ranged
  from 66.78% to 94.54%. Intervals resample
  machines at 95%. Pooled damaged answers over
  folds within a machine, then averaged over
  machines. Times sum over folds before averaging.
  They include demonstration generation, synthesis,
  checking and rewriting. No new policy or
  deployment included.
* **Weak extra check.** For every method 100%
  passed where the extra panel supplied a check,
  but coverage for the active method was 80.87%
  versus 80.78% for binding. Varying the seed
  changed lists and pairings yet repeated the
  scalar pool. Constants have only their
  original empty input. The registered screen
  passes on available checks. Do a better one.
  Independently replayed transferred programs
  and matched the earlier single-lesson rule.
  The first report passed a filename to a reader
  expecting a path object. Fixed the reader call
  and checked the frozen results without refitting.
* Registration `ef69939e`. In
  `checkpoints/learning-value-20261221/` see
  `d28lo-frozen.json`, `d28lo-results.json`,
  `d28lo.log`, `d28loreport.log`, `d28loreplay.log`,
  `launch/d28lofit.py`, `launch/d28locost.py`,
  `launch/d28loreport.py` and
  `launch/d28loreplay.py`. 2026-12-30 Pacific.

## Before asking whether better repairs buy new solutions

A replacement can be valuable in one program
even when it fails elsewhere. Do broader checks
reveal such failures? Does learning from them
carry through to the next policy?

* Keep all machines, seeds, folds and replacements
  fixed from the preceding study. Before fitting
  a new policy, compare learned operations against
  the old ones on independent values. Add signed
  integers of magnitude up to 24, varied lengths
  up to 12, repeated values, nested lists, and
  unequal and equal argument pairs. Remove any
  already supplied input. Keep the generated
  examples separate from policy fitting. For
  constants report the ordinary empty-stack check
  separately. Report both agreement on successful
  calls and newly accepted inputs. The deployment
  uses the same already frozen rules regardless
  of this check.
* Use the surviving operations and inlined
  answers of the binding, random-addition,
  full active and equal-share active policies.
  Keep identical prices at initialization, PCG
  with 96 learned functions, and forward-only
  deployment at 100k on excluded training sources.
  Also keep full active substitutes as named
  calls. Compare with restarting practice at
  100k on the smaller machine. Include the cost
  of making the archive, generating examples,
  migration, training, deployment and grading,
  separately with and without the original
  search. Regrade independently. Sum clocks over
  folds, then average over machines. One timing
  per cell. No individual timing establishes
  equal spending.
* Predict full active rewriting improves solve
  rate relative to binding, without giving up
  4+ or losing more than two points on the wider
  check. Report its contrast to random additions.
  Report 95% paired intervals over sources with
  machines held fixed, and over machines with
  sources fixed. Claim a general advantage only
  with positive lower solve bounds in both.
  If either full active version matches starting
  over to within one point on both lower bounds
  while saving at least 10% of each clock after
  the change, test reinvestment with repeated
  timings. No dev or locked test. Prefix
  `d28lq`. 2026-12-30 Pacific.

## The most useful repairs remain callable

![Repaired programs and new solves](../reports/learning-value-20261221/does-better-repair-help-search.png)

**New tasks benefit from the new operations.**
On excluded training sources, starting from
scratch after the change solved 63.41%.
Teaching with counterexamples and rewriting
old solutions solved 65.53%. Keeping the same
repairs as callable operations raised that to
**66.76%**. The solver still has to implement
every call with surviving operations.

| After losing operations | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Single lesson with binding | 64.82% | 45.95% | 15.43% | 92.55 | 18.23 |
| Add random examples | 65.38% | 46.72% | 15.25% | 93.29 | 18.62 |
| Add counterexamples | 65.53% | 47.00% | 15.17% | 93.28 | 18.55 |
| Use 10% of the allowance | 64.45% | 45.25% | 15.42% | 94.11 | 17.88 |
| Keep active repairs callable | 66.76% | 48.41% | 15.16% | 89.50 | 18.03 |
| Start over | 63.41% | 44.80% | 15.90% | 251.77 | 37.63 |

The first lines expand replacements inside
old solutions before relearning functions and
prices. The callable version can also use the
replacements directly on new requests.

| Solve difference in points | Estimate | 95% by source | 95% by machine |
|---|---:|---:|---:|
| Active rewrite vs binding | +0.71 | [+0.48, +0.96] | [+0.20, +1.41] |
| Active rewrite vs random additions | +0.15 | [+0.04, +0.27] | [+0.07, +0.24] |
| Active rewrite vs restart | +2.12 | [+1.47, +2.77] | [+1.31, +2.74] |
| Callable vs active rewrite | +1.23 | [+0.77, +1.69] | [+0.70, +1.78] |
| Callable vs restart | +3.34 | [+2.60, +4.11] | [+2.27, +4.42] |

* At 4+ active rewriting gained 1.05 points
  over binding [+0.64, +1.49] by source and
  [+0.42, +1.73] by machine. The callable
  approach beat restarting on each change
  overall and gained 3.60 points on average at
  4+ [+2.17, +5.06] by source and [+1.83, +5.15]
  by machine. Paired intervals hold the other
  dimension fixed. Differences use unrounded
  rates. The machine interval only reflects the
  changes sampled here.
* Timings include the archive, examples,
  repairs, verification, training, deployment
  and grading. Active rewriting saved 62.95%
  CPU and 50.70% elapsed over starting over.
  Callable replacements saved 64.45% CPU
  and 52.10% elapsed. Charge the earlier
  search too and the savings for callable
  replacements shrink to 10.20% and 1.08%.
  Rewriting saved 8.70% CPU and used 0.33%
  more elapsed with that charge. Both clear
  the follow-up threshold after the change.
  Test the callable version on fresh changes.
* On a separate synthetic panel, 98.81% of
  nonconstant active replacements agreed on
  every new successful input. The share was
  100.00% for binding and random additions
  and 98.33% with the smaller active budget.
  Full active agreed on 99.991% of individual
  successful calls. A learned version of
  `filter-ne` disagreed on some fresh inputs.
  Coverage was 100.00%. Constants matched on
  100.00% of their empty inputs. Newly accepted
  inputs were 0.00%. No corrections or
  selection based on these checks.
* Machine changes remove 20.59% of available
  actions at random. All use the same underlying
  interpreter. Practice and search were forward
  only at 100k with equal initial prices.
  Excluded whole training sources in each fold.
  No tune, dev or locked test. Verified rewrites,
  new function bodies, training coverage and
  submitted grades independently. Single timings
  per cell, summed over folds then averaged
  over changes. Regrading excluded.
* Registration `e1007b76`. In
  `checkpoints/learning-value-20261221/` see
  `d28lq-check.json`, `d28lq-results.json`,
  `d28lo-frozen.json`, `d28ln0-archive.npz`,
  `d28lqcheck.log`, `d28lq.log`,
  `d28lq-cells.log`, `launch/d28lqcheck.py`,
  `launch/d28lqfit.py`, `launch/d28lqgrid.py`,
  `launch/d28llentry.py`, `launch/d28lofit.py`.
  2026-12-30 Pacific.

## Before spending the savings on new tasks

**Does a portable skill buy more correct
answers at the same cost after a change?**
Test fresh machines drawn without inspecting
what they remove. Use the full active
teacher and keep successful replacements as
calls, with 100k attempts allowed per
missing operation. Compare from the same
instant of change on the same history. Charge
creating the archive, asking the old machine
for examples, verifying rewrites, fitting,
searching and grading. Also report the cost
of collecting the original history separately.

* Draw new losses of 20.59% for seeds 2017,
  179281, 432433, 725171, 83059 and 642487
  using the previous procedure. No selection.
  Same excluded training sources, 96 inventions,
  equal starting prices, PCG, forward search
  only. New requests have no access to
  demonstrations or hidden answers. Deploy
  the migrated policy at 200k. Restart
  practice on the smaller machine at 100k
  and deploy at 100k. Also try cheaper 25k
  practice followed by deployment at 200k.
  This tests if a short fresh experience
  can buy as much additional search.
* To distinguish the learned operations
  from reuse of the old solutions, also
  pay for the same repairs and take only
  their implementation into new practice
  at 25k on the restored menu. Repeat the
  200k deployment. Compare to both reuse
  and short practice without repairs.
  Reusing solutions has a separate benefit
  only if it beats short practice on that
  same menu. Choosing which operations to
  teach already uses the old solutions.
* Repeat the whole change with rotated order.
  Sum over folds then average over machines
  within a repeat. Compare median CPU and
  elapsed times, also each paired repeat.
  Require both medians to fit. No adapting
  limits after comparison. Independent regrade
  outside timing. Verify repeat decisions,
  exclusions, new implementations, archived
  examples and learned parameters.
* Predict at least a one-point solve gain
  over ordinary restarting, positive at 4+
  and under two points extra wrong. Report
  95% intervals paired by source holding
  machines fixed and by machine holding
  sources fixed. Require positive lower
  bounds on both for a solve gain. Test the
  same comparisons with both short practice
  controls.
  No dev or locked test. Prefix `d28lr`.
  2026-12-30 Pacific.

## Before making the transfer learner reusable

Can the procedure be run from the repository
without the experiment harness? Give the new
machine only the surviving actions and example
lessons. Require learned replacements to use
these actions alone. Keep prior solutions only
where the new calls work in context. Test the
published method of keeping replacements
callable, including how it treats constants.

* Compare against the frozen active teacher
  under the changes used for the [first live
  test](#the-most-useful-repairs-remain-callable).
  Check challenge responses, attempt counts,
  substitutions, retained solutions, learned
  functions and price parameters. Verify the
  archived training requests independently.
  Require exact deployment policies. No new
  timing or solver accuracy claim.
* Include examples of counterexamples, invalid
  inputs, repeated calls, lost solutions, empty
  argument lists and preservation of the
  original vocabulary when nothing is missing.
  Keep the older teaching procedure and default
  type probes unchanged. No dev or locked test.
  Prefix `d28lu`. 2026-12-30 Pacific.

## Rebuilding calls with the repository code

![An example of transferring increment](../reports/learning-value-20261221/teaching-a-lost-operation.png)

**The [reusable learner](../docs/GUIDE.md#keep-learned-calls-when-operations-disappear)
kept exactly the same programs and policies.**
On the frozen machine changes every accepted
repair, action sequence, retained old solution,
learned function and price parameter matched.
Reconstructed each archive from the verified
practice records. Both synthetic panels and
the default type predictions matched.

* The public learner stops as soon as a full
  replay fails on an example already shown to
  search. That saved 0.19% of repair attempts.
  For a learned version of `filter-ge?`, the
  old teacher first requested another example
  and found the same failing program. This
  explains every difference in attempts.
  No solve or timing comparison here.
* The individual parts of this program passed
  during search. The assembled program gave
  the right values in independent ordinary
  grading on the disputed examples, but needed
  more than the fast probe's 2,048 fuel.
  A rejected repair can be an expensive valid
  program. Both implementations reject it.
* The first check assumed identical attempts
  on failures. Checked the disputed calls with
  both interpreters, then verified each early
  refusal and the original attempt sequence.
  An additional comparison with saved checks
  treated tuples of example indices as different
  from JSON arrays. Comparing serialized indices
  resolved that difference. The first unit tests
  assumed input reads spent attempts and wrote
  a list without parentheses. Corrected those
  fixtures and a lint issue. The guide example,
  lint, traced tests and price fit tests passed
  apart from the optional Hub payload check,
  which skipped in the worktree.
* Registration `d36a80b7`. See
  [transfer](../experiments/traced_fragments/migrate.py)
  and [tests](../tests/test_traced_migrate.py).
  Under `checkpoints/learning-value-20261221/`
  see `d28lu-results.json`, `d28lu-final-results.json`,
  `d28lu-failure.json`, `d28luparity.log`,
  `d28lufail.log`, `d28luchecked.log`,
  `d28lufinal.log`, `d28luconfirm.log`,
  `d28lu-tests.log`, `launch/d28luparity.py`,
  `launch/d28lufail.py`, `launch/d28luchecked.py`,
  `launch/d28lufinal.py` and
  `launch/d28luconfirm.py`. 2026-12-30 Pacific.

## Before discarding the practice archive

What must an agent keep if the implementation
of its language might disappear? A deployed
policy already knows **how to compose calls and
when to use them**. Add examples of what each
call did. Once the original machine disappears,
can the policy keep working on a smaller machine
without any old request, solution trace or refit?

[FormCraft](https://arxiv.org/abs/2610.19414)
studies persistence by keeping acquired
operations callable. Here even a component
of a learned function may go missing.
Use the [public learner](../experiments/traced_fragments/migrate.py)
on a portable description made **before**
knowing which calls will disappear.

* Take the original 100k forward practice
  policies on the same training folds, fit
  with PCG and 96 inventions. Store price
  parameters and definitions as trees of
  references. Omit all executable bodies.
  A smoothed prior above its floor reveals
  a call used in a lesson. Include any
  operations inside such calls. Store outputs
  of the synthetic tests on this set, including
  the reserved panel. Verify the recovered
  set against the lessons only in the audit.
  This construction needs a never-used label
  or a known smoothing floor.
* Give the learner that description and the
  surviving menu. Keep call identities stable.
  Ask for the same initial demonstrations and
  add counterexamples from the stored tests
  up to the previous limit of 100k attempts
  per missing call. Rebuild every invention
  whose dependencies now exist. Keep its
  original price parameters. Normalize prices
  over available calls. Test at 200k on the
  same excluded sources and machine changes
  registered for `d28lr`. No backward steps.
* Compare dropping broken calls without repair,
  retaining only the repaired base vocabulary
  with the corresponding old price parameters,
  keeping the whole restored vocabulary but
  using global frequencies, and the earlier
  archive transfer with retraining. Report
  4+, wrong answers, a paired 95% interval
  by source and another by machine. Check
  dependencies by re-expansion and all grades
  independently. Compare compressed bytes
  for additional tests versus keeping an
  archive of verified training programs and
  shown pairs. Report total storage with the
  policy as well. This measures representation
  size, with no privacy guarantee.
* Expect at least one point over dropping
  calls, both lower bounds positive, and
  within a point of using the archive with
  at most one point extra wrong. Require
  the tests to use less space than that
  archive. Charge packaging, adaptation,
  execution and grading. Also show cost
  with earlier practice and training included.
  Single timings for screening. A survivor
  needs a repeated comparison at covered cost.
  Register before seeing the `d28lr` score.
  No dev or locked test. Prefix `d28lw`.
  2026-12-30 Pacific.

## Before separating reuse from new compositions

A gain after a change might be entirely
due to remembering how to solve familiar
problems. **Does it persist if we give
no credit for any gain that looks like
a previous computation?**

* Use only the frozen `d28lr` decisions
  and the verified practice histories.
  Expand the functions learned for each
  solver while keeping a recovered base
  operation under its original name. Check
  every complete path. Ignore input numbering
  while preserving repeated uses of the same
  input and operand order. Call a pattern
  familiar if it occurs anywhere as a subtree
  of any earlier solution in the original
  practice fold. This includes proper parts.
  Equivalent programs can have different trees.
* For every comparison, credit an additional
  solve only if the new answer is unfamiliar.
  Still debit **all** solves lost, including
  losses on familiar programs. Keep the
  denominator and pairing fixed. Compare
  to each restart, including short practice
  with the restored calls. Record which wins
  call a recovered operation, either directly
  or inside a learned function. A program
  containing a call need not depend on it.
* Predict a positive conservative difference
  against the two restarts without repairs.
  As a sensitivity check, resample machines
  and generating sources independently in
  the same draw. Require positive lower 95%
  bounds for this claim. Otherwise keep
  any conclusion about new compositions
  descriptive. Report the same sensitivity
  for the ordinary difference.
* From the already recorded times, describe
  when sharing the earlier investment across
  independent copies of the machine covers
  both clocks. The full charge exceeded the
  budget. The score is still pending. No new
  timing, dev or locked test. Prefix `d28ly`.
  2026-12-30 Pacific.

## Fresh practice with rebuilt operations solves the most

![Solves and costs after the change](../reports/learning-value-20261221/practicing-again-after-losing-operations.png)

**Keep the operations. With enough time,
practice again.** Learning to replace missing
calls and using them in fresh practice solved
**65.20%**. A full restart solved **60.29%**.
From the change through grading, rebuilding
then practicing saved 16.56% CPU and 5.62%
elapsed. Both clocks fit in every repeat.
Keeping the old solutions instead cost much
less and solved 63.41%.

| Practice | Deployment | Solved | 4+ solved | Wrong | 4+ wrong | CPU seconds | Elapsed seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| Restart at 100k | 100k | 60.29% | 41.22% | 16.41% | 19.76% | 272.51 | 40.08 |
| Restart at 25k | 200k | 60.12% | 42.42% | 17.88% | 21.47% | 246.54 | 36.83 |
| Rebuild and restart at 25k | 200k | 65.20% | 46.77% | 16.32% | 21.16% | 227.39 | 37.83 |
| Rebuild and reuse solutions | 200k | 63.41% | 44.69% | 17.08% | 21.89% | 146.93 | 25.99 |

* The rebuilt menu with fresh practice beat
  ordinary 100k on each change. It gained
  4.90 points [+4.21, +5.62] by source
  and [+3.11, +7.50] by machine. At 4+
  the gains were 5.55 points [+4.34, +6.79]
  and [+3.18, +8.73]. Wrong changed by
  −0.09 points overall.
* At matching 25k practice and 200k deployment,
  restoring calls gained 5.07 points
  [+4.40, +5.76] and [+2.97, +8.43], with
  1.57 points fewer wrong. CPU fell 7.77%
  but elapsed rose 2.71%. The gain here
  is at matched attempt limits. This misses
  the shorter restart's time budget.
* The strongest result came from a registered
  control. Which calls to rebuild was chosen
  from the old solutions. With their original
  search charged in full, rebuilding and
  restarting costs **33.56% more CPU and
  42.29% more elapsed** than ordinary 100k.
  It could cover 11.73% of that earlier
  search on both clocks. Test whether the
  old practice is needed at all.

### Reusing solutions is cheaper and less reliable

| Reuse relative to | Solve difference in points | 95% by source | 95% by machine | 95% varying both |
|---|---:|---:|---:|---:|
| Restart at 100k | +3.12 | [+2.35, +3.91] | [−0.19, +6.69] | [−0.27, +6.85] |
| Restart at 25k | +3.29 | [+2.52, +4.06] | [−0.13, +7.58] | [−0.30, +7.68] |
| Rebuild and restart at 25k | −1.79 | [−2.35, −1.22] | [−3.43, −0.28] | [−3.58, −0.13] |

The prediction for reusing old solutions
failed. The mean gains versus both ordinary
restarts were positive and the overall wrong
rate stayed within the margin. But varying
the changes of machine puts zero inside
both intervals. At 4+ the gain versus 100k
was 3.46 points [+2.19, +4.80] by source,
[−0.80, +7.89] by machine, with 2.13 points
more wrong. Against fresh practice with the
same replacements, reuse lost 1.79 points
overall and 2.08 at 4+, while saving 35.38%
CPU and 31.29% elapsed.

![Gains on new compositions after all losses](../reports/learning-value-20261221/can-reuse-help-with-new-compositions.png)

| Reuse relative to | Wins | Losses | New among wins | Rebuilt call among wins | New wins less all losses in points | 95% varying both |
|---|---:|---:|---:|---:|---:|---:|
| Restart at 100k | 6.73% | 3.61% | 79.37% | 85.77% | +1.73 | [−0.99, +4.46] |
| Restart at 25k | 7.08% | 3.79% | 77.52% | 89.56% | +1.70 | [−1.16, +4.95] |
| Rebuild and restart at 25k | 1.80% | 3.59% | 85.14% | 61.71% | −2.05 | [−3.80, −0.47] |

Most additional solves used unfamiliar
combinations. Even after subtracting all
losses the mean difference versus a plain
restart stays positive. **The interval still
includes a loss.** Against 100k, 72.38% of
the wins used a rebuilt call directly and
66.71% both had a new tree and used a
rebuilt call somewhere. Usage alone cannot
establish that the call was necessary.

Expanded the learned functions, kept restored
calls under the names of the operations they
replace and checked each tree independently.
A new tree occurred nowhere in a successful
earlier practice solution, even as a subtree.
Matching keeps operand order and repeated
inputs while allowing different input names.
Different trees can express the same function.
The first two intervals vary one dimension
holding the other fixed. The last resamples
machines and sources independently in each
paired draw. Machine intervals reflect the
particular changes sampled here.

### What the cheaper reuse strategy can pay for

Reuse saved 46.08% CPU and 35.15% elapsed
against the full restart. Against 25k it
saved 40.40% and 29.43%. The savings cover a substantial part of the
old search as well. Versus restarting at
100k they cover 91.94% of its CPU and
73.38% of its elapsed time. Versus 25k they
cover 72.93% and 56.45%. For example, split
the original search equally across independent
changes. The cost per change becomes 215.22
CPU seconds and 35.59 elapsed. That saves
12.70% and 3.36% against the 25k restart.
Both clocks fit in every paired repeat.
This is arithmetic on the measured costs.

**For a single use starting from zero, the
full comparison fails.** Charge the entire
old search to one migration and the cost
rises to 283.52 CPU seconds and 45.19 elapsed.
That exceeds 100k practice by 4.04% and
12.76%, and 25k by 15.00% and 22.71%.
Rebuilding calls before short practice also
uses the history to choose what to teach.

### Checks and limits

* Fresh random changes remove 20.59% of the
  actions. The interpreter stays the same.
  The old machine supplies examples of
  missing calls. Each candidate must be
  expressed in surviving operations.
  The tests do not prove equivalence.
  The original practice used equal prices,
  forward search and 100k attempts per
  request. The learner fits conditional
  prices by PCG and invents up to 96 functions.
  The folds exclude entire training sources.
  No tuning, dev or locked test here.
* Timed fresh processes through grading.
  For each order sum folds and average over
  changes, then take medians. Charge storing
  the archive, obtaining demonstrations,
  proposing and checking repairs, learning,
  search and grading. Rotated order under
  the same core limits. Some other work ran
  on separate cores. No independent replay
  in the timed costs. Verified the archives,
  implementations, grades, fitted parameters
  and repeated decisions.
* The original short restart fit inherited
  a stale 100k practice label from
  `d28llentry.py`. Its command, search
  configuration and hashes of the lessons
  used in fitting establish 25k. Verified
  every limit through deployment, recorded
  the correction separately and preserved the
  raw metadata.
* Registrations `6e5af383` and `a9373f40`.
  Under `checkpoints/learning-value-20261221/`
  see `d28lr-bills.json`, `d28lr-caps.json`,
  `d28lr-results.json`, `d28ly-results.json`,
  `d28lr.log`, `d28lr-cells.log`, `d28ly.log`,
  `launch/d28lrgrid.py`, `launch/d28lrentry.py`,
  `launch/d28lrcaps.py`, `launch/d28lygrid.py`,
  `launch/d28llentry.py`, `launch/d28lofit.py`
  and `launch/d28lqfit.py`. 2026-12-30 Pacific.

## Before checking new compositions after fresh practice

The short restart on the repaired menu had
the best mean. This suggests retaining callable
operations and **learning how to use them
again**. The head-to-head solve rates are known.
This follow-up on the same decisions is
exploratory.

* Apply the same conservative comparison
  as `d28ly` to the restart after rebuilding
  calls. Compare to both plain restarts and
  reusing solutions. Additionally discount
  wins familiar from the new 25k practice.
  Credit a win only if the tree is new against
  **both** histories. Debit every loss.
  Use the same paired resampling of changes
  and sources together. Report what share
  of the wins calls a rebuilt operation.
* Predict positive lower bounds against
  both plain restarts on the stricter test.
  Otherwise describe the fraction of wins
  with unfamiliar trees only. Verify the
  previous analysis as a check. Frozen
  decisions, no new search, dev or locked
  test. Prefix `d28ma`. 2026-12-30 Pacific.

## Before learning a small set of tests by rehearsal

Could an agent choose which examples to
remember by **trying to relearn a skill
while it still has it**? A mistake now might
be the same one a different learner would
make later. Keeping an extra example that
exposes it costs very little space.

* Use the operations selected from the old
  policies for `d28lw`. Before any change,
  hide just the operation being taught. Give
  the [public learner](../experiments/traced_fragments/migrate.py)
  a small random lesson of up to four
  successful examples, the full panel to
  check against and a 100k allowance. Keep
  only those examples it asked to see,
  including the initial ones. Constants
  receive their empty input. The search menu
  omits the operation under study. Surviving
  calls may still share lower-level code.
* Keep a bit per input to identify valid tests
  and a single digest of all their answers.
  This permits rejecting a reconstruction on
  the original tests even if the agent forgot
  the right answers. The digest cannot provide
  a correction. Try both accepting the first
  fit on the retained examples and requiring
  that final check. Report agreement on fresh
  inputs separately. Ignore undefined cases
  for acceptance as before.
* For each earlier policy, use the loss rule
  from `d28lr` at fresh seeds 384029, 194293,
  907811, 477077, 193931 and 584041. Relearn
  on the surviving menu. First show the initial
  examples. Use the remaining ones for
  counterexamples. Compare keeping everything,
  only the initial examples, random additions
  with exactly as much space in examples as
  rehearsal for **each** operation, and showing
  the entire rehearsed lesson up front. Try
  a fixed random lesson twice the initial size.
  Keep missing calls and initial choices paired.
  No access to new requests when selecting
  examples. Charge rehearsal separately.
* Average recovery of missing calls over
  changes and folds. Check what fraction of
  earlier solutions with a missing call can
  run successfully on all their shown pairs.
  Predict rehearsal beats size-matched random
  additions by at least three points on this
  measure, comes within two points of the full
  tests and uses at most 25% of their compressed
  space. Report paired 95% intervals by machine,
  fresh successes, extra acceptances and
  collection cost. If it passes, test this
  smaller memory on new problems and compare
  with retaining the alternative implementations
  found during rehearsal. No dev or locked test.
  Prefix `d28lz`. 2026-12-30 Pacific.

## New combinations after rebuilding and practicing again

![Solve differences counting only new assemblies](../reports/learning-value-20261221/fresh-practice-produces-new-combinations.png)

**The advantage over both plain restarts
survives excluding every familiar win.**
Compared with a full restart, 80.02% of
additional solves used a computation absent
from both the original practice solutions and
the fresh practice on rebuilt calls. Subtract
all losses, including ones with familiar
answers. The remaining gain is **3.56 points**
[+2.12, +5.30] across all requests.

| Rebuild and practice versus | All gains less losses | New to old practice | New to both histories | 95% for last difference |
|---|---:|---:|---:|---:|
| Restart at 100k | +4.90 | +3.65 | +3.56 | [+2.12, +5.30] |
| Restart at 25k | +5.07 | +3.65 | +3.52 | [+1.83, +5.82] |
| Reuse solutions after repair | +1.79 | +1.57 | +1.19 | [−0.21, +2.68] |

* Differences in percentage points. Paired
  resampling varies sources and machine changes
  in the same draw. The stricter comparison
  with reuse is uncertain. The shorter plain
  restart took less elapsed time.
* Versus restarting at 100k, 80.75% of the
  wins used a rebuilt operation directly or
  inside a learned function and 62.59% were
  both unfamiliar and used such a call.
  Versus reusing old solutions, only 27.60%
  of the wins used a rebuilt operation.
  The two strategies had the same repairs.
* Exploratory comparison chosen after learning
  which strategy won. Same earlier training
  exclusions, exact ordered subtree test and
  caveats. Verified the new practice paths by
  re-expansion and recovered every earlier
  estimate and interval on reuse. No search,
  timing, dev or locked test in this analysis.
* Registration `ef62446e`. See
  `checkpoints/learning-value-20261221/`
  for `d28ma-results.json`, `d28ma.log`,
  `launch/d28magrid.py`, `d28lr-results.json`
  and `d28ly-results.json`. 2026-12-30 Pacific.

## Before paying for a teacher with no practice history

**Can the pupil get the best result without
ever gathering the original experience?**
Give it examples of *all* the old operations.
The teacher knows neither which calls are
useful nor which ones will disappear.
This is a transfer test on a restricted
language with access to a source of lessons.

* Use the same random loss of 20.59% of
  available actions with fresh seeds 521317,
  396833, 809707, 152251, 229393, 694349,
  770303 and 990683. Same name correspondence
  and argument types. Before each change
  charge preparing and storing the full set
  of synthetic demonstrations using
  [the transfer learner](../experiments/traced_fragments/migrate.py).
  No task solutions, expert prices, learned
  parameters or backward rules. Reconstruct
  each missing operation at up to 100k attempts.
  The pupil can use only surviving operations
  in the replacements.
* Using the resulting menu, practice at 25k
  and deploy at **150k**. Fit PCG and up to
  96 inventions as before. Compare with the
  reduced language at 25k practice and 200k
  deployment and at 100k for both. Charge
  teaching each time as though none of it
  could be shared across jobs. Use the same
  training exclusions. Compare also to using
  the rebuilt menu without learning from any
  practice tasks. Use 150k, 200k and 250k for
  that control. Select the longest that fits
  the ordinary 25k restart on both clocks
  before inspecting grades. If none fits,
  report the shortest as over budget.
* Repeat in rotated order. Sum CPU and elapsed
  over folds, average over machines and take
  the median over orders. Require both clocks
  to fit both plain restarts. Report each
  paired order. Freeze costs before looking
  at scores. Regrade independently, verify
  replacements against the original tests,
  check repeated choices and verify the fits.
* Predict at least two points more solved and
  positive 4+ against each plain restart,
  with less than one extra point wrong and
  positive 95% lower bounds for overall solving
  resampling changes and generating sources
  together. Claim a separate gain from practice
  only if it beats the chosen no-practice
  control with the same lower bound and
  within the same 25k restart budget. Otherwise
  keep the simpler method for that comparison.
  No dev or locked test. Prefix `d28mb`.
  2026-12-30 Pacific.

## The policy and tests work without the practice archive

![Costs of retaining the policy and tests](../reports/learning-value-20261221/transfer-without-keeping-the-training-problems.png)

**A policy can move with a description of its
calls.** Keep prices, function trees and
synthetic unit tests. Discard the old requests,
solutions and executable bodies. After losing
20.59% of the available actions, the solver
recovered **63.53%** solved against **55.61%**
for dropping unusable calls. Relearning from
the archive reached **63.41%**. Practicing
again on the rebuilt menu still led at 65.20%.

| What is available to search at 200k | Solved | 4+ solved | Wrong | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Drop unusable calls | 55.61% | 37.99% | 18.52% | 183.67 | 28.03 |
| Rebuild, keep global frequencies | 61.26% | 42.18% | 15.47% | 137.94 | 23.16 |
| Rebuild, omit learned functions | 62.18% | 42.74% | 17.97% | 162.77 | 26.75 |
| Rebuild and keep the policy | 63.53% | 44.62% | 17.00% | 151.52 | 25.28 |

* Rebuild with the policy gained 7.92 points
  [+7.11, +8.76] by source and [+5.12, +11.65]
  by machine over dropping calls. The 4+
  gain was 6.62 points [+5.34, +8.00] and
  [+2.95, +11.14]. The wrong rate fell
  1.52 points.
* Keeping invented calls contributed 1.36
  points [+0.61, +2.13] and [+1.13, +1.63].
  Keeping conditional prices contributed 2.27
  [+1.43, +3.13] and [+2.01, +2.54], at 1.53
  points more wrong than global frequencies.
  Against relearning prices and functions
  from the archive, the difference was +0.12
  [−0.14, +0.39] and [−0.20, +0.40]. Paired
  95% intervals vary one dimension at a time.
  Differences use unrounded rates.
* The old prior and function definitions
  identified every base call used in practice,
  64.05% of the original menu on average.
  Stored synthetic tests only for these.
  Recovered 66.56% of the missing calls
  with tests. This made 86.76% of the learned
  functions available versus 59.84% without
  repairs. The learner kept the old parameters
  and normalized over the available actions.
  Stable names and compatible implementations
  for surviving calls are assumed.
* The extra tests required **68.26%** of
  the compressed size of the archived examples
  and programs. But the weights take most of
  the space. With a policy in both packages,
  the smaller one still took **96.66%** as
  much space. This measures compressed contents,
  excluding provenance and container overhead.
  It makes no privacy claim.
* Single timings include packaging, recovery,
  adapting the policy, solving and grading.
  Rebuilding saved 17.51% CPU and 9.83%
  elapsed over dropping calls. Adding the
  original practice and fit to both saved
  9.96% and 5.52%, costing 290.61 CPU seconds
  and 47.17 elapsed. This exceeded a fresh
  100k restart by 6.64% and 17.70% including
  history. The latter comparison uses earlier
  medians. Some checks and other work ran
  on separate cores. Repeat before making
  a cost claim.

### A verified difference between the learners

The first audit expected identical accepted
repairs from the repository code and the old
teacher. For `filter-divides?` they differed.
The learner found a program that located
indices and gathered elements. A full replay
of it exceeded the fast probe's fuel limit
of 2,048 on already shown examples. Those
examples passed ordinary replay using 2,202
or 2,417 fuel. The public learner stopped.
The older teacher first found an additional
unseen counterexample and succeeded after
trying another program.

Independently repeated recovery from the saved
tests and checked both paths in this disagreement.
Kept the public learner's original refusals,
all measured bills and programs. This difference
limits the archive comparison. Verified all
available function bodies by expansion, model
columns, data sources, fold coverage and grades.
No dev or locked test.

Registration `5d673397`. Under
`checkpoints/learning-value-20261221/` see
`d28lw-frozen.json`, `d28lw-results.json`,
`d28lw.log`, `d28lwchecked.log`,
`launch/d28lwpack.py`, `launch/d28lwport.py`,
`launch/d28lwentry.py`, `launch/d28lwgrid.py`
and `launch/d28lwchecked.py`.
2026-12-30 Pacific.

## Before moving the policy using the public learner

Make the compact description usable without
any of the archived jobs. Keep the learner's
existing stopping rule. Separate the **saved
policy** (which includes no implementations)
from the **new menu** of executable operations.

* Implement export of conditional price
  parameters, dependencies and demonstrations
  before knowing which operations will vanish.
  Assume a single layer of learned functions
  with stable references to the original menu.
  Implement loading on a subset with and
  without rebuilding. Verify that repricing
  excludes missing calls, and that body
  expansion uses only the supplied menu.
* On the frozen `d28lw` changes require exact
  agreement on stored test answers, resulting
  menus, functions, price arrays and prices on
  the excluded training requests. Test round
  trips, no available replacement, a learned
  call whose dependency disappears and a
  working repair. If this fails explain the
  discrepancy before using it for a repeated
  cost comparison. No new solves, dev or
  locked test. Prefix `d28me`.
  2026-12-30 Pacific.

## Rehearsing a loss teaches which examples to keep

![Choosing examples by rehearsal](../reports/learning-value-20261221/remembering-the-examples-that-correct-a-mistake.png)

**Keep mistakes from a rehearsal.** Temporarily
hide an operation, try to rebuild it, and keep
the examples that correct the learner. When
a different combination of operations was
later removed, this recovered **69.97%** of
affected programs against **62.24%** for the
same number of examples selected at random
per operation. The gain was 7.73 points
[+1.71, +15.50] across machine changes.
Keeping all examples recovered 70.04%.

| Lesson | Test space | Missing calls recovered | Affected programs working | Perfect on fresh tests |
|---|---:|---:|---:|---:|
| All examples | 100.00% | 59.37% | 70.04% | 100.00% |
| Initial random | 37.73% | 46.04% | 59.91% | 100.00% |
| Double the initial random | 49.77% | 53.89% | 64.26% | 100.00% |
| Random at matched size | 39.21% | 50.26% | 62.24% | 100.00% |
| Rehearsed, correcting mistakes | 38.77% | 58.98% | 69.97% | 100.00% |
| Same examples shown immediately | 39.00% | 59.48% | 70.44% | 99.17% |

* Corrective examples were needed for
  27.04% of the calls during rehearsal.
  Rehearsal beat doubling the random lesson
  by 5.71 points [+0.67, +12.49] on affected
  programs and trailed the complete set by
  0.07 [−0.20, 0.00]. Paired 95% intervals
  resample changes after averaging folds.
  The same solver learns before and after.
  Missing calls are those in use with tests.
  A program must replay successfully on all
  shown examples. No new task solves measured.
* **Missed the 25% storage goal.** The
  rehearsed examples alone took 14.46% of
  the compressed space. With the validity
  mask and answer digest they took 38.77%.
  Space is relative to the original packed
  examples, excluding weights and provenance.
  The full set needs neither check stored.
  The extra checks were also included in the
  timing implementation for the full set.
* The final check rejected 11.59% of
  proposed repairs from rehearsal. Without
  it 74.75% of affected programs replayed
  but perfect agreement on fresh inputs fell
  to 86.03% of nonconstant repairs. Even
  after checking, repaired calls succeeded on
  0.07% of new inputs where the original
  failed. A finite test set specifies only
  some successful calls.
* Rehearsing on the saved panels took 8.66
  CPU seconds and 9.20 elapsed across folds.
  Average rebuilding time summed over folds
  was 2.31 CPU and 2.49 elapsed versus 2.52
  and 2.72 for the full set. These are single
  timings without the original demonstration
  generation, packing, replay or deployment.
  Independently expanded the solutions and
  replayed retained and full tests. Used a
  disjoint panel for fresh checks. No dev
  or locked test.
* Registration `ef62446e`. In
  `checkpoints/learning-value-20261221/` see
  `d28lz-frozen.json`, `d28lz-results.json`,
  `d28lz.log`, `launch/d28lzgrid.py`,
  `launch/d28lzmem.py`, `launch/d28lzsolve.py`
  and `launch/d28lqcheck.py`. 2026-12-30 Pacific.

## The public transfer procedure reproduces the saved policy

![Replaying portable prices after changes to the machine](../reports/learning-value-20261221/replaying-the-portable-policy.png)

**The learner can carry its prices and
functions without the practice archive.**
[Export and restore](../docs/GUIDE.md#keep-learned-prices-without-keeping-practice-tasks)
matched **100%** of the prototype's prices
on the excluded requests, both rebuilding
missing calls and skipping repairs. Repair
recovered 66.56% of missing operations that
had tests, ranging from 58.04% to 73.20%
over the frozen changes.

* Checked the answers on each synthetic
  panel, reconstructed programs, attempts,
  failed repairs, function definitions,
  menu order, parameters, unrounded prices
  and final integer costs. Prices normalize
  over available operations only. Retiring
  a function does not renumber other calls.
  The default omits tests for unused calls
  assuming an unused operation at the
  minimum prior. Use all tests if unsure.
* This checks reproduction of the earlier
  method, including the fast probe's
  refusals. No new solves, dev, locked test
  or timing claim. The menu must preserve
  names, signatures and behavior of surviving
  calls. A learned repair can disagree on
  new inputs.
* Lint, traced tests, price fitting tests
  and the guide example with a fitted model
  passed. The optional fetched-corpus test
  skipped in the clean worktree. The initial
  test fixture omitted zero counts and failed
  before fitting. Fixed the fixture to use
  the same counter as the learner.
* Registration `5b3646a3`, [implementation](../experiments/traced_fragments/portable.py)
  `ec18f825` and [tests](../tests/test_traced_portable.py).
  Under `checkpoints/learning-value-20261221/`
  see `d28me-results.json`, `d28me.log`,
  `d28lw-frozen.json`, `launch/d28megrid.py`
  and `launch/d28lwport.py`. 2026-12-30 Pacific.

### Incomplete grading during the first timing order

The shorter plain restart submitted a program
for `kodcode-Taco_42306_C@5` on change seed
809707. Ordinary grading hit its safety timeout
and left it unscored. The first timing pass
stopped before selecting the control. Keep
the incomplete files under
`checkpoints/learning-value-20261221/` with
prefix `d28mb-0-809707-1-short-out`.

Leave that request out of deployment for **all**
changes, arms and orders in this comparison.
Repeat the affected fold with the same budgets
and charge the new timings. Keep practice
unchanged, including exclusions in every fold.
Report the paired coverage and identify any
further incomplete work before selecting results.
No training or evaluation carve in the repository
changes. Registration `68db4b21`. 2026-12-30 Pacific.

## A teacher without task history improves the whole job

![Solves and whole job costs after a random loss of operations](../reports/learning-value-20261221/teaching-before-the-first-task.png)

**Teach the operations before new practice.**
After removing 20.59% of the menu at random,
the pupil reconstructed **58.33%** of the
missing operations to the standard of the
teacher's tests. It then solved **65.69%**
of new requests. Starting over at the same
practice depth with more deployment search
solved **63.41%**. Charging demonstration,
reconstruction, practice, fitting, search
and grading saved **14.97% CPU** and
**2.87% elapsed** against that restart.

| Procedure | Practice | Deployment | Solved | Solved on 4+ | Wrong | CPU seconds | Elapsed seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Restart | 100k | 100k | 62.73% | 43.52% | 16.09% | 253.74 | 37.93 |
| Restart | 25k | 200k | 63.41% | 45.12% | 16.95% | 223.12 | 35.18 |
| Rebuild only | — | 150k | 53.18% | 34.43% | 14.16% | 121.48 | 21.77 |
| Rebuild only | — | 200k | 55.36% | 36.66% | 15.03% | 156.48 | 26.57 |
| Rebuild only | — | 250k | 56.57% | 37.36% | 15.82% | 190.74 | 31.19 |
| Rebuild and learn | 25k | 150k | 65.69% | 46.61% | 15.73% | 189.71 | 34.17 |

| Rebuild and learn relative to | Solved, points | Paired 95% interval | 4+ change, points | Wrong change, points |
|---|---:|---:|---:|---:|
| Restart 25k | +2.28 | [+1.24, +3.44] | +1.49 | −1.21 |
| Restart 100k | +2.97 | [+1.92, +4.05] | +3.09 | −0.35 |
| Rebuild only at 250k | +9.12 | [+7.60, +10.65] | +9.25 | −0.09 |

* Intervals resample machine changes and
  generating sources together. The 250k
  comparison was the longest registered
  no-practice search that fit the short
  restart on both clocks. Both fit that
  budget. Relative to this no-practice
  search, practicing took 9.54% longer
  and used 0.54% less CPU. More search
  without practice beyond 250k was untested.
* Costs sum across folds, average across
  changes, then take the median across
  orders. The full lesson and repair charge
  was 4.91 CPU seconds and 5.28 elapsed.
  Recorded on the same host with other
  activity on separate cores. The order
  comparisons below use paired times within
  each rotation. The final column compares
  medians.

| Change in whole job cost | First | Second | Third | Overall |
|---|---:|---:|---:|---:|
| CPU vs 25k | −15.01% | −14.90% | −14.19% | −14.97% |
| Elapsed vs 25k | −3.05% | −2.46% | −2.13% | −2.87% |
| CPU vs 100k | −24.81% | −25.23% | −24.16% | −25.23% |
| Elapsed vs 100k | −9.46% | −9.92% | −9.24% | −9.92% |
| CPU vs no practice | −0.58% | +0.16% | −0.61% | −0.54% |
| Elapsed vs no practice | +9.34% | +10.05% | +9.14% | +9.54% |

* The source could run the original operations
  and supplied names, argument types and
  successful examples. The pupil had to
  reconstruct code using surviving operations.
  A pass on synthetic examples does not prove
  equivalence. The result applies to forward
  search on these restricted machines, with
  uniform initial costs and training sources
  excluded from scoring. No ordinary dev or
  locked test comparison.
* A safety timeout during grading left the
  [initial order incomplete](#incomplete-grading-during-the-first-timing-order).
  Repeated affected deployments and paired
  all arms on 99.95% coverage. Kept practice
  exclusions. Verified repeated lessons,
  replacement expansions, teacher tests,
  model parameters, inventions and answer
  records. Regraded all complete cells.
* Registered in `68db4b21`, amended in
  `f95688e7`. See `checkpoints/learning-value-20261221/`
  for `d28mb.log`, `d28mbpaired.log`,
  `d28mb-frozen.json`, `d28mb-results.json`,
  `launch/d28mbgrid.py`, `launch/d28mbpaired.py`,
  `launch/d28mbteach.py`, `launch/d28mbentry.py`,
  `launch/d28mbcell.sh` and `launch/d28lygrid.py`.
  2026-12-30 Pacific.

## Before removing the teacher's shortcuts at different stages

The replacements are programs over surviving
operations. They change the cost of expressing
solutions. They can also change what practice
teaches. Which route helps on new tasks?

* Use the [task-free teacher comparison](#a-teacher-without-task-history-improves-the-whole-job)
  on the same paired scoring population and
  machine changes. Fix 25k practice and 150k
  deployment attempts throughout. Use new
  practice with and without the rebuilt calls
  from the completed comparison. Recheck
  prices, programs, exclusions and grades.
* Compare four settings. Leave the rebuilt
  calls out entirely, add them only at
  deployment with the ordinary fallback
  price, have them throughout, or remove
  them at deployment. In the last case,
  first allow a call to survive inside
  an invented function as fully expanded code.
  Also test removing those inventions. Preserve
  fitted prices for every common operation.
  A secondary control for adding calls late
  fits their prices as unseen operations in
  a larger vocabulary. This tests sensitivity
  to the initial price assigned to them.
* Estimate the value of adding the calls
  early or late and the remaining gain after
  removal. Report solves, 4+, wrong and VM
  executions, checking which wins used the
  added calls. Use 95% intervals paired over
  generating sources and changes of machine
  together. Predict over half the joint gain
  disappears after removing all new calls at
  deployment, while having them during practice
  adds at least one point vs adding them late.
  Call an effect convincing only with a positive
  lower bound. Attempt limits only. No cost
  claim, dev or locked test. Prefix `d28nd`.
  2026-12-30 Pacific.

## The pupil relies on the shortcuts it practised with

![Availability of rebuilt calls at practice and deployment](../reports/learning-value-20261221/keep-the-shortcuts-used-in-practice.png)

**Keep the rebuilt calls.** Adding them
only when solving new requests bought
1.82 points over doing without. Practising
with them first added 1.06 more. Removing
them after practice left the pupil 1.72
points behind the one that had never had
them. Both predictions passed.

| Availability of rebuilt calls | Solved | 4+ solved | Wrong | VM call change | Solved vs absent, points [95%] |
|---|---:|---:|---:|---:|---:|
| Absent | 62.82% | 44.40% | 16.61% | 0.00% | — |
| Late, fallback price | 64.63% | 45.66% | 15.97% | −6.78% | +1.82 [+0.90, +2.79] |
| Late, fitted as unseen | 63.87% | 45.35% | 16.47% | −3.07% | +1.05 [+0.55, +1.65] |
| Throughout | 65.69% | 46.61% | 15.73% | −9.57% | +2.88 [+1.81, +4.04] |
| Retained only inside learned functions | 62.31% | 44.28% | 16.84% | +0.11% | −0.51 [−1.41, +0.37] |
| Removed after practice, including dependent functions | 61.10% | 42.85% | 17.08% | +6.09% | −1.72 [−2.99, −0.70] |

* Keeping direct calls after practice was
  worth 3.39 points [+2.18, +4.79] over
  leaving them only inside invented functions.
  These functions in turn were worth 1.21
  [+0.46, +2.11] over complete removal.
  The replacements themselves use surviving
  operations. Losing the short spelling
  makes finding these computations harder.
* Earlier access gained 1.06 [+0.49, +1.64]
  over late access at fallback prices and
  1.82 [+1.06, +2.66] over fitting the added
  calls with zero examples. Of wins over
  late access at fallback prices, 60.71%
  used a rebuilt call directly or through
  a learned function. Against absent, this
  share was 85.22%. Practice also changes
  other prices and definitions.
* Same [practice and exclusions](#a-teacher-without-task-history-improves-the-whole-job)
  at 25k practice and 150k deployment attempts.
  Matched coverage of 99.95% on training
  sources held out in turn. Checked inventories,
  bodies, fitted prices, common action costs
  across removals, exclusions and grades.
  VM calls are deployment executions relative
  to absent. Intervals pair generating sources
  and changes of machine together. Differences
  use unrounded rates. No timing, ordinary
  dev or locked test claim.
* Registered in `6bac76ec`. See
  `checkpoints/learning-value-20261221/`
  for `d28nd-results.json`, `d28nd.log`,
  `d28mb-frozen.json`, `launch/d28ndgrid.py`,
  `launch/d28ndcell.sh`, `launch/d28mbentry.py`,
  `launch/d28mbpaired.py` and `launch/d28lygrid.py`.
  2026-12-30 Pacific.
