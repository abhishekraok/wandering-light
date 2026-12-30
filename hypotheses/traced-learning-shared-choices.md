# Can final answers teach a shared function to every caller?

## Before passing constraints between programs

[Independent choices](traced-learning-coupled-choices.md)
share a prior. A codebase shares actual
functions. If several callers use an
unknown function, each rules out some
implementations for the others. See
[learning from callers](traced-learning-from-callers.md)
for a case with one missing function.
Here **every operation is unknown at once**.

* Reuse the fixed verified training programs,
  one seeded external example per program
  and the completed graphs from the
  [tree experiment](traced-learning-coupled-choices.md#most-of-the-prediction-gain-survives-hiding-every-intermediate-value).
  Introduce an opaque identifier at each
  call, consistent across uses of the same
  operation. The teacher randomly permutes
  the names. No student access to the key.
  This is extra supervision. No assumption
  that different identifiers have different
  implementations. Keep the input reads,
  types and wiring. Include constants.
* Train outside each generating group as
  before. Withhold every one-operation
  demonstration in the primary comparison.
  For each site collect the operations used
  in at least one accepted derivation. First
  keep just the sites that have a unique
  answer. Then intersect the sets across
  callers, then revisit each caller using
  the reduced menus until stable. Prune
  a value when no surviving derivation
  produces it or no surviving parent needs
  it. This adapts [constraint propagation](https://artint.info/3e/html/ArtInt3e.Ch4.S3.html).
  Repeated occurrences within a program
  share a menu. They need not agree in
  every retained path. Narrowing is sound
  but can leave impossible assignments.
* Freeze the dictionary before revealing
  the calls in excluded programs. Score
  the share of those calls with a unique
  implementation, and of complete programs
  that therefore require no further search.
  Require exact reconstruction of the
  original names, with zero false claims.
  Score all verified excluded programs
  including questions whose own inference
  did not finish. Check the original
  assignments survive. Show coverage of
  identifiers separately. This measures
  recovery from a known call graph, not
  solves from scratch.
* Repeat including simple programs and
  keeping only multi-operation questions
  where **no** site has a unique answer
  on its own. Attribute improvements to
  revisiting old calls only for a gain of
  two points over intersection alone in
  any setting. Predict at least 75% of
  calls and 50% of whole programs recovered
  on the primary comparison, plus a gain
  over using only unique sites. If most
  programs become executable directly,
  try learning online, charging for inference
  and updates. No dev or locked test.
  Seed 894191, prefix `d28ii` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Ambiguous calls together recover whole programs

![Reusing implementations learned only from final answers](../reports/learning-value-20261221/learning-functions-from-ambiguous-calls.png)

**Even when every site was ambiguous in
isolation, we recovered 71.95% of whole
programs from new sources.** The main
comparison using all multi-call lessons
recovered 87.16%. Every claimed name was
correct. The learner gets an important
clue here. It knows when callers share a
function. This test supplies the call graph
and stable identifiers on new programs.

| How to narrow each menu | All ambiguous | Multiple calls | All lessons |
|---|---:|---:|---:|
| Use individually decisive sites | 0.00% | 61.69% | 68.67% |
| Intersect across callers | 52.69% | 81.44% | 85.55% |
| Revisit affected calls | 71.95% | 87.16% | 88.49% |

* Entries are exact whole-program recovery
  across **all** verified excluded programs.
  For example, if the first caller permits
  either A followed by B or C followed by D,
  a second caller ruling out A also rules
  out B. The second inference requires
  revisiting the first call. On multi-call
  training this added 5.72 points over
  intersection. With only ambiguous clues
  it added 19.26.
* The primary learner covered 74.37% of
  distinct identifiers in the new programs,
  94.16% of call sites and 86.76% of longer
  programs with at least three calls. Using
  only ambiguous clues these were 62.97%,
  86.66% and 64.52%. Frequent calls contribute
  more to coverage. Repeated uses of an ID
  share a menu, with no rule forcing different
  IDs to refer to different implementations.
* Froze the dictionaries in a separate
  process before checking the key. Verified
  the source exclusions, original paths and
  preservation of every true choice. Checked
  support by enumeration on small cases.
  The learner used previously computed graphs
  of feasible assignments, so no speed claim.
* Registration `86a74c81`. See `d28ii-teacher.json`,
  `d28ii-frozen.json`, `d28ii-results.json`,
  `launch/d28iigrid.py`, `launch/d28iiteach.py`,
  `launch/d28iimenu.py` and `launch/d28iiscore.py`.
  2026-12-29 Pacific.

## Before using earlier calls to make search cheaper

Narrow the choices **before** trying them on
the next program. The more code the system
has resolved, the less execution it should
need to interpret new feedback.

* Use the same training complements, opaque
  identifiers and one-example demonstrations.
  Take all multi-call programs, including
  earlier budget failures. Keep the 100k
  application cap per program and skip
  unfinished examples without using partial
  information. Shuffle the order within each
  group with seed 894191 and the group index.
* First reproduce the batch learner by
  building every graph independently and
  then revisiting. Compare passing the
  intersection to each new problem, with
  and without revisiting earlier callers
  after changes. Use the same native evaluator
  with a mask for each choice. Count work
  even on exhausted programs and run every
  demonstration, including ones with all
  choices already fixed.
* Charge graph construction, menu updates
  and revisits on one worker. Start with
  the anonymous observations in memory and
  end with the dictionary. Keep key generation,
  common earlier practice and independent
  scoring outside this inference comparison.
  Fresh processes and warm builds. Repeat
  the online methods with new orders if
  promising. Check original paths and masks
  after the dictionaries freeze. Reproduce
  the earlier recovery for the batch arm.
* Seek at least 50% savings in executions,
  CPU and elapsed, without loss in recovery.
  Show exact whole-program coverage before
  looking at each new answer and on excluded
  programs, plus the share of completed
  demonstrations. Report when just retaining
  the current menus suffices. No dev or test.
  Prefix `d28ij`. 2026-12-29 Pacific.

## Earlier calls remove nearly all of the matching work

![Cost and coverage with earlier shared choices](../reports/learning-value-20261221/using-functions-while-learning.png)

**Keep the current set of possible implementations
for each unknown function.** Using those sets
on the next program saved 98.45% CPU and 98.15%
elapsed compared with collecting all the evidence
independently before combining it. Both online
methods recovered a median 87.58% of whole
programs from excluded sources.

| What carries forward | Matched | Already known | New programs | Executions saved | CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|---:|---:|
| Nothing until the end | 95.95% | 0.00% | 87.16% | 0.00% | 0.00% | 0.00% |
| Sets of choices | 99.96% | 73.15% | 87.58% | 98.30% | 98.45% | 98.15% |
| Sets and callers | 99.96% | 74.01% | 87.58% | 98.46% | 98.41% | 98.12% |

* Matched is the share of multi-call
  demonstrations completed within the cap.
  Already known means every operation was
  settled before seeing that answer. With
  callers this rose from 61.17% in the first
  half to 86.74% in the second. Execution
  still checked each demonstration.
* Online numbers are medians over shuffled
  orders. Keeping the callers recovered
  87.58% every time. Dropping them reached
  87.37% in the weakest order. The independent
  matcher ran once. Across orders, CPU savings
  with callers ranged from 98.40% to 98.57%.
  The gap between the two online times is
  small. A descriptive check found 75.51%
  of stored edges belonged to programs whose
  choices were all fixed by the end.
* The baseline also revisits callers, but
  **only after** independent matching.
  Its final menus reproduced the earlier
  result. For every overlap we applied the
  current menus to the independently computed
  graph and checked exact agreement with the
  online inference. Original choices always
  survived. No previously completed inference
  was lost. This comparison starts with a
  supplied call graph and one example. It
  excludes practice, recording and downstream
  synthesis.
* Registration `418d1b94`. See `d28ij-frozen.json`,
  `d28ij-results.json`, `launch/d28ijgrid.py`,
  `launch/d28ijteach.py`, `launch/d28ijmasked.cpp`,
  `launch/d28ijcell.py`, `launch/d28ijpass.py`
  and `launch/d28ijscore.py`. 2026-12-29 Pacific.

## Before forgetting uninformative callers

Can the system recognize when it is safe
to forget a caller, even if some of its
choices remain unresolved? Count the
assignments its graph accepts under the
current menus. Compare with the product
of the menu sizes, counting each occurrence
separately. If they agree, even independent
choices are all admissible. Future restrictions
cannot make this caller informative again.
This requires deterministic evaluation and
one derivation per assignment.

* Keep the online method and compare keeping
  all callers, keeping none and discarding
  callers that admit every remaining combination.
  Add a simpler control that drops only
  completely fixed callers. Test **each
  prefix** for exact menu equality to full
  propagation, including the ambiguous-only
  training condition. For that stress test
  filter to the same previously completed
  ambiguous lessons as before. Do not count
  the cost of identifying this subset or
  claim a speedup from selection.
* Repeat the previous orders. Check the
  unrestricted training curves against
  the frozen results. Include excluded
  recovery and early coverage on ambiguous
  lessons. Expect the simple online
  intersection to trail revisiting by at
  least two points on whole programs there.
* Measure peak and final live derivation
  edges, excluding the graph currently
  being built. Also compare retained
  caller records, CPU and elapsed including
  propagation. Seek 50% lower peak edge
  storage than keeping all, with no
  change to menus or executions. This
  is a structural measure, not resident
  bytes. Prefer the simplest method that
  achieves the gain. No dev or locked test.
  Seed 894191, prefix `d28ik`.
  2026-12-29 Pacific.

## Forget callers that admit all remaining choices

![Peak stored alternatives and exact transfer](../reports/learning-value-20261221/forgetting-uninformative-callers.png)

**Counting the remaining combinations cut
peak stored edges by 76.42% on multi-call
demonstrations and 61.01% on individually
ambiguous demonstrations.** Every prefix had
exactly the same menus and search executions
as retaining every caller. Just dropping
resolved programs fell short of the 50%
storage target in the ambiguous condition.

| Discard rule | Demonstrations | Peak edges saved | Final edges saved | Peak caller records saved |
|---|---|---:|---:|---:|
| All choices resolved | Multi-call | 66.62% | 75.51% | 90.90% |
| Every combination accepted | Multi-call | 76.42% | 99.08% | 99.01% |
| All choices resolved | Ambiguous | 45.45% | 81.02% | 85.30% |
| Every combination accepted | Ambiguous | 61.01% | 99.14% | 97.25% |

* In a tree, each deterministic assignment
  produces at most one path. Sum the products
  of child counts over alternative operations.
  If the root count equals the product of
  current menu sizes, no remaining assignment
  can fail. Future menus only shrink. There
  is no need to store this graph, even if
  every individual choice is still open.
  This reasoning treats repeated names as
  separate occurrences. It is sufficient
  even when their actual choices must agree.
* On ambiguous lessons the median share of
  programs already known before the answer
  rose from 58.66% without keeping any caller
  to 62.62% with propagation. Exact recovery
  on excluded programs rose from 70.90%
  to 71.95%, short of the predicted two
  points. On multi-call lessons both medians
  were 87.58%. All original choices survived.
* Savings are median paired percentages,
  using the sum of each group's peak after
  updates. These measure stored alternatives
  and records, excluding the current problem
  and audit log. They do not estimate resident
  memory. Counting versus retaining everything
  changed CPU and elapsed by +0.93% and +0.65%
  on multi-call, −0.49% and −1.10% on ambiguous.
  No speed claim. Selecting the stress test
  used the earlier independent graphs and
  is outside those costs.
* Registration `16c8992f`. See `d28ik-frozen.json`,
  `d28ik-results.json`, `launch/d28ikgrid.py`,
  `launch/d28ikteach.py`, `launch/d28ikcell.py`,
  `launch/d28ikretain.py` and `launch/d28ikscore.py`.
  2026-12-29 Pacific.

## Before extracting a reusable learner

Offer a small Python learner for deterministic
functions with finite menus. Give it a tree
of calls and a final answer. Group alternatives
with identical results, propagate constraints
across earlier calls and forget callers that
accept every remaining combination. Expose
the surviving choices and the resolved
functions so a caller can run them directly.
Document where propagation can leave impossible
choices unresolved. Do not require stack types
or a learned model.

* Test nested and branching calls, nonnumeric
  inputs, ambiguous observations, repeated
  names, inconsistent answers, bounded work
  and safe forgetting. Check against exhaustive
  assignments on small problems. An observation
  that fails or exhausts its budget must leave
  previous evidence intact.
* Feed the frozen native matcher's alternatives
  to the same propagation code across both
  prior conditions, every exclusion and order.
  Require the same menus on every prefix and
  the same retained caller counts. Check the
  ordinary Python front end separately against
  the original stack semantics on bounded
  examples. This is a functional replay.
  No timing or new solve claim, dev or
  locked test. Prefix `d28il`.
  2026-12-29 Pacific.

## Reusable Python learner

![The two ambiguous answers from the runnable example](../reports/learning-value-20261221/shared-choice-example.png)

[Run the example](../docs/GUIDE.md#learn-shared-functions-from-final-answers)
or see [the learner](../experiments/shared_choices.py)
and [tests](../tests/test_shared_choices.py).
Give a name to each shared function and supply
its candidate implementations. A caller supplies
the inputs and expected final result. The learner
updates the menus, keeps the constraints that
could still matter, and returns resolved functions
for ordinary direct use.

* The public propagation code reproduced 100%
  of menu updates, resolved choices, retained
  callers and stored edge totals at every prefix
  in both conditions. Recomputed the native
  graphs using the public learner's menus.
  Every graph and work counter matched.
* Separately checked the Python front end
  on the 59.73% of single-example questions
  originally taking at most 1k applications.
  With the same bounded operations it rebuilt
  100% of graphs and application counts.
  Unit tests include rejection, contradictions
  in earlier callers, multiple arguments,
  repeated names, exponential alternatives
  and comparison to exhaustive assignments.
* The original Python interpreter and native
  search differ. A prime filter used 7,123 fuel,
  past the native per-operation limit of 2,048.
  A follow-up with the higher interpreter limit
  timed out and remains incomplete. Enforcing
  the native fuel limit up front in Python gave
  99.65% identical graphs and 97.20% identical
  application counts. Excluding out-of-range
  integer results from factorial and powers
  reconciled all remaining **graph** disagreements
  in a targeted check. This does not establish
  general interpreter equivalence. No change to
  either search or grading.
* Code `86249309`, registration `fc8683e1`.
  See `d28il-results.json`, `d28il-bounded.json`,
  `d28il-probe.json`, `d28il.log`, `d28ilpython.log`,
  `launch/d28ilreplay.py`, `launch/d28ildiag.py`,
  `launch/d28ilpython.py`, `launch/d28ilbounded.py`,
  `launch/d28ilprobe.py` and `launch/d28ilconfirm.py`.
  2026-12-29 Pacific.

## Before teaching a solver with the shared functions

How much of a search strategy can the
system transfer after resolving anonymous
functions? Stable identifiers are extra
information during practice. **At deployment
the system must write a program from scratch.**
Look for a cheaper alternative to the
[anonymous teacher with a full panel](traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation).

* Reuse the same source exclusions and
  verified 100k practice. Supply the original
  question for price features, but just the
  first seeded example to constrain the
  operations. Keep types, wiring and stable
  opaque IDs. Use the same permutation of
  examples as that full-panel comparison.
  Allow only 1k matching attempts per program.
  Use all program lengths. Ignore incomplete
  matches. Restrict each new search by
  the current menus. Revisit callers using
  the public propagation code. Discard
  uninformative constraints.
* At the end, recover programs with a
  unique implementation at every site.
  Even an initially incomplete demonstration
  can be read if later evidence resolves
  every call. Fit ordinary primitive prices
  on those complete programs. Compare the
  same procedure using only the current
  menus and one that does not share
  identities, giving joint frequency credit
  to independently completed graphs. Also
  induce the ordinary library of up to
  96 functions from the recovered programs.
  Include fixed prices, named prices and
  a library learned from known names.
* Freeze before checking labels. Verify
  the reconstruction of each resolved
  program and perform fresh synthesis
  at 10k and 100k on excluded groups.
  Reproduce earlier controls, audit
  submissions, pair differences by
  generating source, and include wrong
  submissions and 4+ separately. Include
  practice, teaching, matching, fitting,
  deployment and ordinary grading.
* At 100k expect the shared teacher to
  keep at least 85% of the solve gain
  from known names, improve by at least
  a point over independent matching and
  use at least 10% less CPU and elapsed
  than learning from full panels. Ask
  whether a library keeps 80% of the
  extra gain of the original library.
  Charge shared work once per arm.
  These are single timing screens. Require
  repetition and a longer search covering
  both clocks for an equal-compute claim.
  Prefix `d28im`, seed 894191. No dev or
  locked test. 2026-12-29 Pacific.

## Recovered functions can teach a solver without hints at deployment

![Solve rates and costs after sparse anonymous teaching](../reports/learning-value-20261221/synthesis-after-identifying-functions.png)

**Sharing the anonymous IDs raised solves
from 70.34% to 72.77% at 100k.** A library
of reusable functions induced from complete
reconstructions reached 73.79%. Knowing
the actual names still won at similar cost.
Every solver had to find a program from
the ordinary request.

| Teacher and policy | Solved 10k | Solved 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Fixed prices | 60.20% | 69.80% | 51.83% | 18.36% |
| Independent matching | 63.86% | 70.34% | 51.54% | 20.75% |
| Carry the current menus | 68.87% | 72.77% | 55.76% | 19.53% |
| Revisit callers too | 68.87% | 72.77% | 55.76% | 19.53% |
| Names | 70.24% | 74.18% | 58.57% | 18.85% |
| Library from recovered programs | 69.07% | 73.79% | 58.71% | 18.56% |
| Library from names | 70.87% | 75.74% | 61.52% | 17.29% |

* At 100k the gain from sharing over
  independent matching was 2.44 points
  [1.24, 3.64]. Both sharing methods
  resolved 96.20% of the calls and 91.59%
  of the programs, but kept just 67.78%
  of the solve gain from names. They both
  completed 99.37% of matching attempts,
  versus 59.53% without sharing. A completed
  graph can still be ambiguous.
* The recovered library added 1.02 points
  [0.05, 1.98] overall and 2.95 [1.01,
  4.87] at 4+. That kept 65.63% of the
  original library's incremental solve gain
  overall. Both recovery predictions missed.
* Including practice through grading at
  100k, sharing with revisits took 15.20%
  less CPU and 12.27% less elapsed than
  independent matching. Compared with the
  earlier full-panel teacher it saved 29.88%
  CPU and 26.26% elapsed while losing solves.
  Against names it took 0.44% more CPU and
  3.75% more elapsed. The recovered library
  took 1.14% more CPU and 4.10% more elapsed
  than the library from names. Single timing
  comparisons. Keep the latter when available.
* Checked every recovered program against
  the practice trace after freezing. Rebuilt
  the price models and libraries, verified
  the shared example order and hidden names,
  reproduced the controls and regraded
  all answers. Registration `6f5a4a21`.
  See `d28im-bills.json`, `d28im-results.json`,
  `launch/d28imgrid.py`, `launch/d28imteach.py`,
  `launch/d28imlearn.py` and `launch/d28imscore.py`.
  2026-12-29 Pacific.

## Before using more examples only where choices remain

The cheap learner used 2.01% of its total
matching allowance. It also dropped entire
programs because of one unresolved operation.
Can it use the remaining allowance to
recover the missing decisions?

* Reuse exactly the same earlier practice,
  IDs, prices, features, and seeded order of
  external examples. The teacher now records
  the order of all shown examples. Process
  the first observation of every question
  as before. Repeat in the same question
  order with the next external example
  **only for still incomplete programs**.
  Apply the new constraint independently
  and revisit earlier callers. Each program
  has 1k total applications across all
  observations, including failed attempts.
  A used-up budget gives no more evidence.
  Unresolved calls can still be settled
  by another program.
* Compare the first observation alone with
  the additional observations. Fit primitive
  prices and a library using the same
  complete-reconstruction rule. Also fit
  primitive prices counting all identifiable
  sites after the first pass, even inside
  partial programs. Keep unresolved sites
  out of the labels. Charge the cost of
  carrying the full order, inference, fitting
  and deployment, plus original practice.
* Use excluded training sources and perform
  fresh 100k deployments. Reproduce the
  earlier one-example and named control
  submissions, verify each observed and
  reconstructed choice, and independently
  check grading. Report the fraction of
  possible observations taken as an
  inference measure. The full visible
  question is available for price features.
  No savings in acquiring example labels
  are implied.
* Seek 95% retention of the named solve
  gain over fixed, at under 5% extra CPU
  and elapsed versus names, and improved
  recovery of the library gain. Seek at
  least half a point over using partial
  counts. Allow single timings for screening.
  A fixed-compute claim would need repeats
  and longer searches as controls. Prefix
  `d28in`, seed 894191. No dev or test.
  2026-12-29 Pacific.

## More examples help recovery more than synthesis

![Use of additional evidence and solver transfer](../reports/learning-value-20261221/selective-extra-examples.png)

**Keep names when available.** Looking at
more examples only when a choice remained
open raised whole-program reconstruction
from 91.59% to 94.03%. It recovered 97.31%
of all operation sites. The solver using
that library improved by 0.39 percentage
points [−0.05, 0.86], still 1.56 points
[0.82, 2.34] below the original library.

| Evidence | Solved 100k | 4+ | Wrong |
|---|---:|---:|---:|
| One example | 72.77% | 55.76% | 19.53% |
| One, including partial counts | 72.38% | 55.34% | 19.87% |
| Selective additional examples | 72.87% | 55.90% | 19.48% |
| Names | 74.18% | 58.57% | 18.85% |
| One, with library | 73.79% | 58.71% | 18.56% |
| Selective, with library | 74.18% | 59.27% | 18.22% |
| Names, with library | 75.74% | 61.52% | 17.29% |

* The selective method gained 0.49 points
  [0.10, 0.91] over keeping partial counts,
  narrowly missing the target. It retained
  70.00% of the gain from known names with
  primitive prices and 73.77% of the gain
  with a library. Retention of the additional
  library gain improved from 65.63% to 84.38%.
* Matching used 22.06% of the examples and
  2.15% of the total application allowance,
  versus 16.67% and 2.01% with one observation.
  All visible examples entered price features.
  Relative to using names, selective inference
  cost an additional 1.64% CPU and 5.06% elapsed
  for the full job with primitive prices,
  1.27% and 4.79% with a library. Single
  timings. No fixed-compute advantage.
* Rebuilt inference and the fitted models
  after freezing. Checked the choices against
  the hidden key, per-program allowances,
  teaching order, controls and all grades.
  Registration `a464209c`. See `d28in-bills.json`,
  `d28in-results.json`, `launch/d28ingrid.py`,
  `launch/d28inteach.py`, `launch/d28inlearn.py`
  and `launch/d28inscore.py`. 2026-12-29 Pacific.
