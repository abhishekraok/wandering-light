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
