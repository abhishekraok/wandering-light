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
