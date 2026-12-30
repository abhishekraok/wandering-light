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
  deployments was unusually high.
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
