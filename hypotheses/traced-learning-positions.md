# Can one question teach every output position at once?

## Before tracing values by changing groups of inputs

An old solution can act as a black box. Can a
learner replace it with a table of which item
to read and what to do to that item? Think
copying one column twice, dropping a prefix,
or swapping the ends and converting to upper
case. The position need not stay near its
source. This is a question about the cost
of executing programs found by search. It
is separate from solving the original tasks.

Hold input length fixed for now. Suppose each
position of the result depends on at most one
input position. Ask the teacher about constant
inputs. These give the complete unary response
at every output. A pair of symbols with different
responses at one output can identify its source.
Write one of those symbols in all input positions
with the low bit set, the other in the remaining
positions. The observed response tells us the
low bit of the index. Repeat for each bit.
Every other output that distinguishes this
pair answers at the same time. The single
variable test follows the group testing idea
in [Bshouty and Haddad-Zaknoon, Lemma 12](https://proceedings.mlr.press/v98/bshouty19a/bshouty19a.pdf).
The assumption need not hold. An adjacent
difference could look constant on all uniform
inputs. Check proposals on mixed inputs.

* Use the [same sequence teachers](traced-learning-local-changes.md#most-stack-list-answers-that-could-be-updated-needed-only-singletons)
  on stack, Python numbers and text. Retain
  partial procedures and nested output items.
  No body, path, source or original grade may
  choose the model. Cover lengths 1 through
  32. On the small alphabet reject changing
  lengths of the answer, inconsistent codes,
  missing answers and mismatches on fresh
  mixed inputs. Greedily choose symbol pairs
  separating the most still-unidentified
  output columns. Compare to changing one
  position at a time with the same pairs.
  Also test copy or constant outputs alone.
* Transfer a response to an unfamiliar symbol
  by querying the shortest input where it
  appeared, filled with that symbol. Use the
  new answer at the corresponding output.
  Share among unary tables indistinguishable
  on the small alphabet, keeping constant
  outputs fixed. As a control, extend at every
  length. Measure the questions for identification
  and for extension separately, counting distinct
  teacher inputs within each procedure.
* Freeze before scoring. Replay the same
  [order learner](traced-learning-orders.md#pairwise-order-recovers-more-programs-on-both-machines)
  and its original tests, then require every
  prefix of additional mixed streams up to
  length 32 on the wider alphabet. Verify
  each proposal against the teacher. Hold
  out new combinations, including variable
  repetitions. Constant inputs can overlap
  with extension. Report this and the result
  on fresh mixed inputs separately. Prefer
  an existing proposal first, using the new
  one only if the earlier method made none
  during learning.
* Expect at least five points of additional
  recovery on stack or a Python group. Require
  95% agreement among new proposals on teachers
  returning all answers and at least 50%
  fewer position queries than one-at-a-time
  testing. Measure transfer and incorrect
  proposals before any cost claim. If promising
  ask if **new lengths** can be handled without
  teacher queries and time learning and use
  against ordinary execution. No dev, no test.
  Prefix `d28fs` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Position tests recover more sequence programs

![Attribution of new sequence recoveries](../reports/learning-value-20261221/learning-input-positions.png)

**Keep testing without length lookup.** Changing
several input positions together identified the
same successful replacements as testing each
separately. All additions exactly matched their
teachers on the checked inputs. Reusing responses
across lengths made no difference to that agreement.
All lengths through 32 had been probed during
learning. These rates concern reproducing a
teacher on every checked prefix. Whether it
solves the original synthesis task is separate.

| Sequence output | Earlier method | Add positions | Positions alone | Added by length alone | Also copying | Also transforming |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 50.00% | 57.69% | 35.26% | 2.56% | 4.49% | 0.64% |
| Python numbers | 20.00% | 60.00% | 48.57% | 38.57% | 0.00% | 1.43% |
| Python text | 51.77% | 68.09% | 51.06% | 9.22% | 2.13% | 4.96% |

The last columns partition the additional
recoveries by the simplest description of
the learned layout. Copying moves or repeats
unmodified symbols, possibly with constants.
Transforming uses a unary response that
changed the input on the small alphabet.
Length alone explains almost all of the gain
on numbers. On stack and text, value-dependent
positions add 5.13 and 7.09 points.

| Grouped vs separate queries | Fewer for location | Fewer for all small-alphabet training | Fewer to add symbols by reusing responses |
|---|---:|---:|---:|
| Stack | 75.09% | 24.80% | 97.22% |
| Python numbers | 75.24% | 7.75% | 96.51% |
| Python text | 75.50% | 23.47% | 97.18% |

* Training includes the mixed checks and
  rejected procedures. Among proposals
  passing both routing tests the location
  savings were 75.52%, 75.52% and 75.53%.
  The last column compares asking once per
  distinct response at its shortest observed
  length to extending at all lengths.
  A constant response needs no new query.
  Query savings may differ from elapsed savings.
* Reproduced the earlier choices and recovery
  on the earlier panel. New random and
  repeated runs brought the stack control
  from 50.64% to 50.00% because a teacher
  failed to answer. The Python controls held.
  On added proposals, 14.32%, 17.63% and
  8.21% of constant test prefixes also occurred
  in the grouped learner's questions. The
  figures for new random streams were 1.48%,
  0.37% and 0.89%. Every new proposal matched
  on the entirely fresh mixed inputs too.
* Synthetic reversal, transformation,
  duplication, constant placement and rejection
  checks passed. Models were frozen before
  scoring and reconstructed for replay.
  Registration `67c77d4d`. See `d28fs-frozen.json`,
  `d28fs-results.json`, `launch/d28fsposition.py`,
  `launch/d28fslearn.py` and `launch/d28fscheck.py`.
  2026-12-29 Pacific.

## Before extrapolating the locations

A table at every length can hide the absence
of an algorithm. Test if one small loop fits
the tables and **predicts the next layouts**.
For instance, a reversal that emits each value
twice starts at the last input and moves back
one place every other output. Read the same
unary response at each step.

* Fit again from scratch with lengths 1 to
  8 only. Keep the small alphabet, pooled
  questions and shortest representative for
  unseen symbols. No queries at longer lengths.
  On a suffix of at least four consecutive
  training lengths require an affine number
  of emissions in the input length. Try
  walking forward or backward from a fixed
  offset relative to either end, wrapping
  around and holding each position for a
  fixed number of outputs. Allow staying at a
  position. Use one unary table for the loop.
  Also allow a fixed output or repetitions of
  the same constant. Prefer the earliest fit,
  then a shorter hold, then forward. Check
  the model against every small table. Retain
  the observed layout on the shorter exceptions.
* Compare a loop with no shift, repetition or
  wrap, and a fixed response ignoring content.
  Try all procedures and report only the extra
  successes when the existing local and order
  methods did not propose. Keep the first
  comparison through 32 including the previous
  mixed checks. The earlier study inspected
  some of those layouts, so test new random,
  repeated and patterned streams out to 64
  too, frozen before any new evaluation.
  Separate missing teacher answers, conflicting
  answers and inability to infer a loop.
* Expect at least three points extra through
  32 on stack and on a Python group. Require
  95% agreement among the additions on
  complete teachers to pursue use at that
  horizon. Look at failures on longer streams
  even if the short screen passes. No speed
  claim until a measured comparison including
  learning, a length-only control and the
  original execution engine. No dev or
  locked test. Prefix `d28ft`. 2026-12-29 Pacific.

## Short examples can teach longer layouts

![Recovery through lengths 32 and 64 after learning on lengths through 8](../reports/learning-value-20261221/predicting-layouts.png)

**Time the learned loops on stack and text.**
Learning on lengths up to 8 added 4.49 points
of sequence recovery on stack and 4.26 points
on text. The improvement held on new checks to
length 64. Every added proposal matched every
checked answer. On Python numbers, a constant
output after a short initial exception explained
the entire improvement.

| Sequence output | Prior through 32 | With fixed output | With simple loop | With full loop | Prior through 64 | With full loop through 64 |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 50.00% | 50.00% | 52.56% | 54.49% | 46.79% | 51.28% |
| Python numbers | 20.00% | 22.86% | 22.86% | 22.86% | 20.00% | 22.86% |
| Python text | 51.77% | 51.77% | 53.19% | 56.03% | 51.77% | 56.03% |

* One fitted loop takes the final five items
  in their original order. Another starts at
  the last input and wraps around to make a
  rotation. The simple loop can only start at
  one end and read directly towards the other.
  A short initial table can handle exceptions
  in either case. Once the model applies it
  must match all remaining training layouts.
* Alone the full model covered 28.21% of stack
  programs and 26.24% of text through 32.
  Through 64 these became 26.28% and 26.24%.
  Missing teacher answers account for the drop
  in stack recovery, including the drop in
  the previous learner. On Python numbers
  the full loop alone stayed at 11.43%.
  As before, the earlier local or order learner
  had priority in the combined test.
* The training wrapper checked the length of
  every query. The primary check replicated
  every earlier control score. Fresh sequences,
  variable repetitions and periodic inputs now
  exercise every prefix through 64. This is
  evidence of generalization to lengths within
  the same alphabet. A finite test does not
  guarantee equivalence.
* Registration `92c72d23`. See `d28ft-frozen.json`,
  `d28ft-results.json`, `launch/d28ftloop.py`,
  `launch/d28ftfit.py` and `launch/d28ftscore.py`.
  2026-12-29 Pacific.

## Before paying for the loops

* Offer the short learner to **all** sequence
  teachers on stack and text, independently
  of any earlier success label. Keep the
  original on rejection. Compare the full
  loop, the simple loop and the fixed output
  after short exceptions to executing the
  originals. Learn from scratch on every
  rotation, with identical choice of programs
  to the short learner. No earlier order or
  local edit fit is needed for this test.
* Direct execution shares the input across
  all stack teachers in the [batched native
  interpreter](traced-testing-replacements.md#shared-inputs-narrow-the-gain).
  Keep the same bank for every fallback.
  Use the typed Python executor on batches
  and materialize ordinary output types.
  Charge query execution, layout detection,
  lookup construction and dispatch. Check
  **every** materialized response including
  refusals, preserving types. A mismatching
  proposal invalidates that timing claim.
  Time from in-memory programs to in-memory
  answers. Exclude common imports, compilation,
  generating the workload and the external
  comparison. Use a separate process per cell.
* Use fresh wide-alphabet sequences of length
  16 in the [previous workload](traced-testing-replacements.md#the-saving-transfers-when-every-prefix-matters)
  with answers after each symbol. Report
  the first batch and the full run with eight
  batches, plus a separate request for just
  the final answer. Rotate all methods across
  four seeds. Give CPU and elapsed medians
  with discovery, and separate the cost of use.
* Predict at least 5% savings on both clocks
  in repeated stack use, and no reliable
  saving for final answers. Require the
  savings on each clock over the original
  and over fixed output, complete agreement
  and lower times in every rotation before
  proposing a speedup. Prefer the simpler
  loop if it passes and the full loop fails
  to save another 2% on both clocks.
  No traced dev or test. Prefix `d28fu`.
  2026-12-29 Pacific.

## Learning the loop pays on repeated stack prefixes

![Discovery and execution costs by workload](../reports/learning-value-20261221/paying-for-loops.png)

**The full loop saved 21.67% CPU and 21.82%
elapsed time for the repeated stack workload.**
Every answer and refusal matched direct execution.
The first batch alone cost 4.02% more CPU. Both
final-only workloads and repeated text prefixes
were cheaper to execute directly.

| Every stack prefix | First batch CPU s | First elapsed s | Discovery CPU s | Use CPU s | Full CPU s | Full elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Original bank | 1.663 | 1.750 | 0.001 | 13.565 | 13.565 | 14.217 |
| Fixed output rules | 1.986 | 2.080 | 0.416 | 13.149 | 13.556 | 14.191 |
| Simple loop | 1.766 | 1.851 | 0.471 | 10.377 | 10.849 | 11.367 |
| Full loop | 1.730 | 1.811 | 0.463 | 10.161 | 10.625 | 11.115 |

* On the full stack prefix job the savings
  exceeded 20% on each clock in each rotation
  against the original and fixed alternatives.
  The full loop saved 2.07% CPU and 2.21%
  elapsed over the simple loop by medians,
  clearing the extra margin narrowly. It led
  every time, by as little as 0.34% CPU and
  0.32% elapsed. Three quarters of its stack
  replacements read the entire sequence in
  one direction with one response per input.
  Compare to learning from singletons next.
* The fixed arm allows constant items repeated
  according to an affine length rule, as well
  as fixed outputs and short exceptions. The
  `direct` field in the evidence is the simple
  loop. All programs eligible for replacement
  had the same choices as in the short probe
  experiment. No previous decision was available
  to a timed child process.

| Workload with full loop | CPU change for use only | CPU change with learning | Elapsed change with learning |
|---|---:|---:|---:|
| Stack prefixes | −25.09% | −21.67% | −21.82% |
| Stack final | −22.53% | +11.42% | +11.52% |
| Text prefixes | −3.36% | +23.36% | +23.38% |
| Text final | −16.82% | +260.17% | +260.32% |

* Each entry compares medians against the
  corresponding interpreter on the same programs.
  Component medians need not add. Short timings
  for text are noisy. Even the fixed arm, which
  installed no text shortcuts, had lower use
  cost for final answers. No text speed claim.
* The native bank shared each batch of stacks.
  Python used batched typed execution and
  ordinary string, byte and list results.
  Compared per-program digests of representations
  after each batch. A failed teacher invocation
  stayed a refusal. The terminal disconnected
  while the isolated job continued to a successful
  exit and wrote the complete comparison.
  The intervening registration and alignment
  result changed only documentation and a figure.
* Registration `3ca81219`. See `d28fu-results.json`,
  `d28fu.log`, `d28fu.time`, `launch/d28fucell.py`
  and `launch/d28fugrid.py`. 2026-12-29 Pacific.

## Before comparing the loops with singleton demonstrations

A program that turns each symbol into a
sequence and concatenates the results can be
learned by querying singletons. Even recovering
a more general layout may add little. Use
the [contrast and repeat learner](traced-testing-replacements.md#shared-inputs-narrow-the-gain)
as the cheaper alternative. It also considers
the two ends and simple order statistics.

* Repeat on the original stack sequence
  programs and the [different programs](traced-testing-replacements.md#new-programs-allow-fewer-replacements)
  from later searches. Use all sequence outputs
  in each inventory with no preselection.
  Run ordinary shared execution, the existing
  singleton learner, the full loop and the two
  in sequence with the loop attempted only on
  singleton rejection. Use the previous separate
  probe implementation of the singleton learner
  with its original broad validation questions.
  Only the loop learner is restricted to lengths
  through 8 at training time.
* Pay for training on each rotation, then
  evaluate mixed streams through length 16 as
  above on fresh seeds. Repeat the dispatch
  test after each symbol for the same workload.
  Rotate all methods. Require matching outputs
  and refusals for every replacement. Refit the
  rules outside timing and also check on fresh
  random, periodic, constant and run inputs
  through length 32. Distinguish disagreement
  from a missing teacher answer. No discovery
  may use the checks.
* Predict at least 5% savings over original
  execution on each clock in the new inventory.
  Credit layout learning beyond the singleton
  rule only for at least 3% additional savings
  on both clocks, positive in each rotation
  on both collections with full agreement.
  Report coverage beyond the singleton method.
  No dev or test access. Prefix `d28fw`.
  2026-12-29 Pacific.

## Before separating running out of work from getting a wrong answer

The ongoing comparison with singleton
demonstrations found a discrepancy in the later
inventory. The short loop gave an answer on
lengths 15 and 16 where the native teacher
declined. Spot checks with the ordinary
[stack interpreter](../wandering_light/stack_pbe.py)
agreed with the learner, charging over the
[short interpreter](../experiments/learned_words/vm.hpp)
limit. A similar issue arose [on a longer
input](traced-testing-replacements.md#new-programs-allow-fewer-replacements).
The mismatch still counts against substitution.
Ask what the learner actually computed.

* Reconstruct the full learner on each stack
  sequence collection using only original queries
  up to length 8. Freeze each layout and tested
  response before comparison. Repeat every timed
  query where an installed loop differed and
  the independent length 32 checks. Use the
  standard interpreter to check every missing
  native answer on those loops. On a fresh
  panel also check all the prefixes to 64 on
  which the fast interpreter declines. Include
  random inputs, constant inputs, alternating
  pairs and longer runs of a symbol. Keep a
  separate check for changed answers where the
  native interpreter did respond.
* Report the share of proposed programs affected
  as well as the conditional agreement on refused
  queries. Separate missing responses due to the
  fast fuel allowance from missing outputs on
  the ordinary interpreter. Describe the recovered
  functions. Predict that more than 95% of these
  refused invocations have a matching full answer
  on each inventory. Stop any claim of extrapolation
  on a rule with an actual disagreement or
  unresolved replay. No change to grading.
* As a separate operational question, allow a
  final validation query at the maximum intended
  length before installing a learned loop. Use
  an alternating sequence of the extremes of
  the small alphabet. If that fails, use the
  original for the entire workload. Compare
  with no such check on the same proposals for
  each horizon. Report lost usable rules and
  whether **all** decisions match. Only time it
  if there are no differences on the original
  job and the timing comparison with singleton
  learning could still change a decision.
  Prefix `d28fx`. No dev or test. 2026-12-29 Pacific.

## Singletons preserve the behavior on both collections

![Cost and the difference between matching a refusal and computing an answer](../reports/learning-value-20261221/loops-and-singletons.png)

**Keep the singleton learner for repeated stack
prefixes.** It matched every response, saving
29.86% CPU and 29.85% elapsed on earlier programs
and 11.85% and 11.88% on later ones. Both clocks
fell in every rotation. Singletons teach a response
to each symbol. The learner tests composition by
concatenation in either order, taking an end or
selecting by simple order statistics. It also
checks contrasts, repetitions and mixed inputs
through length 32. This result applies to
sequence outputs.

| Collection and method | First batch CPU s | Discovery CPU s | Full CPU s | Full elapsed s | All responses agree | Exact replacements through 32 |
|---|---:|---:|---:|---:|---|---:|
| Earlier, original | 1.678 | 0.001 | 13.938 | 14.592 | Reference | — |
| Singletons | 1.717 | 0.558 | 9.776 | 10.236 | Yes | 44.23% |
| Loop | 1.743 | 0.463 | 10.589 | 11.098 | Yes | 28.21% |
| Both | 1.847 | 0.749 | 9.541 | 9.988 | Yes | 50.00% |
| Later, original | 0.654 | <0.001 | 5.224 | 5.468 | Reference | — |
| Singletons | 0.694 | 0.155 | 4.605 | 4.818 | Yes | 19.30% |
| Loop | 0.664 | 0.149 | 4.286 | 4.495 | No | 21.05% |
| Both | 0.762 | 0.256 | 4.207 | 4.411 | No | 29.82% |

* A loop after singleton rejection added 5.77
  points of exact coverage on the earlier
  programs and 10.53 on the later ones.
  On the earlier job its additional savings
  were only 2.40% CPU and 2.42% elapsed. It
  lost to singletons alone in one rotation.
  A replay diagnostic ran on other physical
  cores during some rotations. Small timing
  differences deserve caution.
* On later programs both loop methods replaced
  a refusal by an answer on 1.75% of programs.
  This invalidates both timings as speedups.
  There were no disagreements on defined
  responses through 32. The first disagreement
  in the timed runs occurred at length 15.
  Spot checks motivated the separate replay
  registered above.
* Registration `a939ec25`. See `d28fw-timed.json`,
  `d28fw-results.json`, `d28fw-later-checks.json`,
  `d28fw-first-checks.json`,
  `d28fw-later-diagnosis.json`,
  `launch/d28fwcell.py`, `launch/d28fwgrid.py`,
  `launch/d28fwdiagnose.py` and
  `launch/d28fwverify.py`. 2026-12-29 Pacific.

## The short learner can outlast its teacher

**Every refused prediction agreed with the
standard interpreter.** Every such replay
needed more than the 2,048 fuel allowed by
the fast teacher. Among native answers that
were available, agreement was also 100%.
The model had learned a behavior that took
more work to compute by the original method.

| Maximum length | Earlier loops with refusals | Later loops with refusals | Earlier missed by the length check | Later missed by the length check |
|---|---:|---:|---:|---:|
| 16 | 0.00% | 7.69% | 0.00% | 0.00% |
| 32 | 0.00% | 7.69% | 0.00% | 0.00% |
| 64 | 6.82% | 30.77% | 4.55% | 0.00% |

* Percentages here are **among proposed loops**,
  separately by collection. The short learner
  always trained through length 8. The table
  uses the timed, independent and fresh panels
  respectively. Checking an alternating input
  at the maximum length would have rejected no
  usable loops on these panels. It missed some
  failures at 64. There is no timing claim for
  the check. Even on earlier programs through
  16, where it would change no decisions, the
  unguarded combination missed the margin
  against singleton learning.
* One loop reads the first three symbols
  backwards for lengths of at least three.
  Its teacher used between 2,101 and 6,525
  fuel on the refused inputs in the longest
  panel. Another reads the last symbol followed
  by the first. The affected earlier loops
  transform each item in original order. These
  are finite checks with a fixed alphabet.
  Whether the learner can produce **executable
  programs** outside this alphabet is open.
* Verified the reconstructions against the
  recorded digests of every timed batch in
  every rotation and the independent checks.
  The first discrepancy was known before this
  diagnostic. Registration `2156985b`.
  See `d28fx-frozen.json`, `d28fx-later.json`,
  `d28fx-first.json`, `d28fx-results.json`,
  `d28fx-checked.json`, `launch/d28fxgrid.py`
  and `launch/d28fxcheck.py`. 2026-12-29 Pacific.

## Before compiling an algorithm from the short probes

Can the learner discover a cheaper way to
compute the answer **in the original language**?
This would remove the lookup table's restriction
to familiar symbols. Separate finding where to
read from deciding what to do with the result.
For example, given a transformation of the
last few items, solve for the operation on a
single item and also synthesize a program that
takes those items without transforming them.
Join the programs by a map.

* Start from every stack sequence teacher in
  both collections. Learn only from inputs
  of lengths 1 to 8 with symbols −6 through 6.
  Require the short probes to find one
  consistent unary response across all read
  positions with no constant insertions. Keep
  the same test for a loop. Report eligibility
  and losses outside that class. The solver
  cannot inspect previous predictions or the
  teacher body.
* Give direct search two mixed pairs per
  length, and verify candidates on all of the
  short probes. For the factored method use
  those inputs paired with the actual symbols
  read according to the inferred layout. Solve
  the unary problem first and transfer the
  unused budget to solving for the layout.
  Allow an identity on either side. Compile
  an ordinary stack program. Use the same
  lifted vocabulary and fixed prices, lazy
  search, caching and 10% joins. Compare 25k
  and 100k attempts per program. Also measure
  taking the direct result first, using just
  a scalar map with optional reversal and
  where both parts require computation.
* Freeze before testing fresh integer sequences.
  Include small values, a disjoint alphabet
  above and below the training range extending
  past 50, constants, mixed signs and repeats
  with lengths through 64. Replay with the
  ordinary interpreter. Count a replacement
  only if the original gives every answer and
  the candidate matches them all. Separate
  disagreements from execution failures.
  Record instruction length and interpreter
  fuel, including how often an answer can be
  recovered below the short interpreter's
  allowance. Report potential over **all**
  teachers and the comparable subset. This
  stage tests representation and equal search
  caps. A timing claim requires paying for
  queries, solving, checks and code generation.
* Predict at least five points more exact
  recovery within the eligible programs in
  either collection, no net loss in the other,
  and lower fuel on the recovered functions.
  Require some gain outside simple maps or
  copies to investigate a new decomposition.
  No task grades, dev or test. Prefix `d28fy`.
  2026-12-29 Pacific.

## Separating movement and computation recovers more code

![Recovery and cost of new programs on unfamiliar inputs](../reports/learning-value-20261221/distilling-position-rules.png)

**The decomposition helps search. The emitted
programs can take much more work to run.** At
100k attempts on eligible later programs, exact
recovery rose from 50.00% to 83.33%. The recovered
code was 10.02% shorter than what it replaced
and used **300.55% more** interpreter fuel.
These are new implementations of programs
discovered by search. No original synthesis
grades entered the experiment.

| Collection | Eligible | Search limit | Direct | Map or reverse map | Factored | Factored over all teachers | Fuel change on exact replacements |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier | 26.92% | 25k | 83.33% | 73.81% | 97.62% | 26.28% | +239.95% |
| Earlier | 26.92% | 100k | 90.48% | 73.81% | 97.62% | 26.28% | +377.51% |
| Later | 21.05% | 25k | 16.67% | 25.00% | 41.67% | 8.77% | −11.70% |
| Later | 21.05% | 100k | 50.00% | 33.33% | 83.33% | 17.54% | +300.55% |

* Require a valid loop with one unary function
  and no inserted constants. The direct, map
  and factored columns use this eligible set.
  Among all teachers the direct 100k yields
  were 24.36% and 10.53%. The biggest exclusion
  was a response length that changed on equal
  length probes, 33.33% in each collection.
  The map control uses just scalar search and
  either direction. Direct first, then the
  factored route with a fresh allowance,
  matched the factored recovery in every cell.
* The factored route can learn to drop the first
  item, then subtract each remaining item from
  an indicator of whether it is even. Direct
  search never found this within either limit.
  This accounts for 8.33 points of recovery
  on the small eligible later set. Taking the
  first five items and incrementing them also
  needed both parts at 25k on the earlier set.
  At 100k all gains on that set were available
  by learning a scalar operation alone.
* All originals returned every checked answer.
  On familiar integers both short and long
  checks matched for 100% of the earlier
  eligible programs under factored search.
  New integers exposed an ambiguity. Floor
  division by 7 and by 100 agree on integers
  from −6 to 6. The recovered program divided
  by 7. This failure affected 2.38% of the
  eligible earlier programs at both caps,
  for direct search too. There were no other
  mismatches or execution failures among
  proposed replacements.
* At 100k only 17.07% and 30.00% of exact
  factored replacements used less fuel.
  For example, bitwise exclusive or with
  one replaced a few parity operations.
  Expanding that single call into the target
  language cost over thirty times as much on
  the earlier program. Of cases where the
  fast interpreter declined and the factored
  replacement passed every full check, it
  could execute the new program on 63.64%
  and 42.86%. Across all eligible refusals
  these become 63.64% and 33.33%.
* Held out lengths through 64 and new integers
  extending to ±100. Checked synthetic reversal,
  transformation, truncation and rejection.
  The calls share a search limit. Discovery and
  checks are extra, so these results establish
  no end-to-end speedup. Registration
  `87f217c2`. See `d28fy-frozen.json`,
  `d28fy-results.json`, `launch/d28fyfit.py`
  and `launch/d28fyscore.py`. 2026-12-29 Pacific.

## Before charging alternatives for actual execution

A teaching program is available. It can answer
extra questions and show how much computation
the current implementation needs. Compare
replacing a program on the basis of measured
cost with searching for less expensive programs
in the first place. The [earlier speed
prior](traced-regularizing-by-computation.md)
tried to choose between ambiguous solutions
without being able to check extra answers.

* Use the same factored method and eligible
  teachers. Reproduce the 25k and 100k
  choices. Compare original search prices with
  prices proportional to the log of expanded
  instruction length and the log of measured
  interpreter work on a shared set of short
  inputs, using the same transform for both.
  Measure entire operations, including expanded
  quotations. Use no code from an original
  teacher in the search prices.
* After each search consider the factored
  candidate alone. Try a new check against
  the teacher on mixed inputs with values to
  ±23 and lengths through 12, together with
  the original checks. Retain the teacher on
  a failure. Compare always using the candidate
  after agreement, requiring at least 10% less
  code and requiring at least 10% less fuel on
  these new checks. Keep a control with the
  same fuel test on short inputs only.
* Freeze before testing the same functions on
  fresh sequences with new symbols extending
  beyond ±100, including negatives, and lengths
  through 64. Measure all replaced programs and
  overall cost across **all eligible** programs
  including unchanged ones. First require exact
  agreement everywhere. Expect checking fuel
  to avoid the regressions and save at least
  10% on both collections. Credit changing
  search prices only for at least three more
  points of fuel saved on one with no loss
  beyond a point on the other. Measure code
  length, fallback and fast refusals separately.
  Any savings concern execution after teaching.
  Require a separate paid test before a timing
  claim. Prefix `d28fz`. No dev or test.
  2026-12-29 Pacific.

## A cost check removes the expensive replacements

![Interpreter work saved by pricing the search or checking a proposed replacement](../reports/learning-value-20261221/measuring-replacements.png)

**Measure the proposed program before using
it.** At 25k attempts with ordinary prices on
the earlier collection, agreement alone raised
interpreter work by 240.89%. Requiring shorter
code saved 1.76%. Requiring lower fuel on the
validation examples saved 9.33%. Every accepted
replacement matched the standard interpreter
on fresh inputs under every rule, including the
control which stayed on short training inputs.

| Search prices, followed by the fuel check | Earlier 25k | Earlier 100k | Later 25k | Later 100k |
|---|---:|---:|---:|---:|
| Ordinary | 9.33% | 9.10% | 4.60% | 18.74% |
| Expanded length | 11.05% | 11.25% | 12.96% | 12.96% |
| Measured fuel | 11.27% | 12.43% | 12.96% | 12.96% |

* Entries are fuel savings across **all eligible
  programs** from the previous study. Keep
  original code on rejection or a search miss.
  Require 10% less work on new inputs of lengths
  through 12 with values extending to ±23.
  The fresh panel covers new integers up to
  ±128 and lengths to 64. The check also
  rejected the wrong divisor. Testing fuel
  only on the earlier inputs had already
  rejected it.
* At 25k, pricing by measured work beat ordinary
  prices by 1.94 and 8.36 points, clearing the
  target. Pricing by length almost matched it.
  The learner replaced 11.90% and 25.00% of
  eligible programs. All changed programs got
  cheaper. Expanded length fell 11.46% and
  11.02%. On cases where native execution
  refused a full answer, new code recovered
  100.00% and 22.22% respectively. No new
  refusals. At 100k the order of the methods
  changed and neither new search price cleared
  the target against ordinary prices.
* Calibration takes twice the base two
  logarithm of one plus the mean fuel of valid
  runs of each operation, rounds and adds three.
  Length uses the same transform on instruction
  count. On 10.78% of actions no calibration
  input worked and length filled in. No
  deployment or discovery time is in this table.
* All ordinary 25k and 100k training results
  were reproduced, including code and queries.
  Registration `1557df88`. See `d28fz-frozen.json`,
  `d28fz-results.json`, `launch/d28fzfit.py`
  and `launch/d28fzscore.py`. 2026-12-29 Pacific.

## Before paying for executable replacements

Measure whether cheaper emitted programs
pay for the search that found them. Run the
25k factored learner again. Calibrate by
length or by fuel, and keep a change only
when validation reaches 10% fuel savings.
Compare both with keeping every original.
Charge every attempt to learn including
failures. No state from earlier fits can be
used to decide whether to replace a program.

* Use both collections of stack sequence
  teachers in full. Start from in-memory
  programs. Include calibration, initial
  screening, inference, solving, validation,
  choosing the implementation and preparing
  the execution bank. Share the native bank
  implementation across methods. Raise its
  fuel allowance to 32,768 for both sides to
  cover the observed disagreements with
  the standard interpreter. Leave every
  training query and the grader unchanged.
  Check all chosen programs against the
  frozen length and fuel decisions after
  timing, and check output and refusal
  digests against the control for every task.
* Use a batch of fresh mixed requests with
  lengths 16, 32, 64 and values extending to
  ±128. Return just the final result. Repeat
  for eight batches. Contrast executing **all**
  programs with a separate measurement of
  executing just the ones eligible for this
  study. The latter also pays for discovering
  eligibility among all programs, but all
  sides know which programs were requested.
  No earlier timing may influence the workload.
  Record all costs in fresh processes and
  rotate methods over three seeds. Exclude
  compilation, imports, generating requests
  and comparing outputs.
* Expect the job over all programs to be too
  short. Advance if at least one method saves
  5% CPU and elapsed with complete agreement
  on both collections and lower total costs
  on both clocks in each rotation on a workload.
  Otherwise report the separate cost of use
  and the implied time needed to break even
  where steady savings are positive. Treat the
  latter only as a projection. No dev or test.
  Prefix `d28ga`. 2026-12-29 Pacific.

## Faster emitted programs do not pay for discovery

![Time to learn and use executable replacements](../reports/learning-value-20261221/cost-of-recompiling.png)

**Keep the originals for the measured workloads.**
All learned decisions reproduced, and every answer
and refusal agreed. Every paid variant cost more
than using the original programs in all rotations.
The earlier fuel savings applied to eligible
programs after discovery. Over entire collections,
even the savings on execution alone were small
and changed sign across rotations.

| Collection and calls | Original CPU / elapsed s | By length CPU / elapsed s | By fuel CPU / elapsed s |
|---|---:|---:|---:|
| Earlier, all | 19.054 / 19.980 | 22.689 / 23.779 | 22.389 / 23.463 |
| Later, all | 8.233 / 8.629 | 8.615 / 9.024 | 10.840 / 11.357 |
| Earlier, eligible | 2.808 / 2.940 | 6.445 / 6.792 | 6.102 / 6.371 |
| Later, eligible | 0.948 / 0.993 | 1.253 / 1.312 | 3.701 / 3.877 |

* Each cell includes its own preparation
  and every attempt at learning, with the
  registered exception for shared imports,
  compilation and evaluation of the comparison.
  Looking just at the first batch, fuel pricing
  also took longer. On all earlier programs
  the change was 2.529 to 6.126 elapsed seconds,
  on all later ones 1.098 to 3.890.
* Among eligible routines alone, fuel pricing
  saved 6.85% CPU and 6.69% elapsed in use on
  earlier programs, 10.61% and 10.55% later.
  Holding throughput constant, recovering
  the cost of learning would need 50.9 CPU
  and 54.4 elapsed seconds of original work
  on earlier programs, 27.0 and 28.5 on later
  programs. For length pricing those projections
  were 88.7 and 98.9 earlier, 3.2 and 3.3 later.
  The full collections gave unstable estimates
  of 87 to 493 seconds across clocks and methods.
  No projected crossing was measured.
* The local bank in `launch/d28gasrc.cpp` raised
  only the execution allowance to 32,768. All
  methods used it. Discovery still used ordinary
  probes. Input generation, checks of output
  digests and comparison against archived
  decisions were outside the clocks. A separate
  mapping study ran on other physical cores
  during part of the job. No shared interpreter
  or grader changed.
* Registration `3387418b`. See `d28ga-results.json`,
  `d28ga.log`, `launch/d28gagrid.py`,
  `launch/d28gacell.py`, `launch/d28gabank.py`.
  2026-12-29 Pacific.
