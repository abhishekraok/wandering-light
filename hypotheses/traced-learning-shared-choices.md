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
