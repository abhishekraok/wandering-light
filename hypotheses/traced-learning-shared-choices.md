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
