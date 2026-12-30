# Can a learner discover the contents of an unknown function?

[Recognizing anonymous calls](traced-learning-from-call-counts.md)
assumed that each mystery function was
already in the candidate set. Now give the
instructor functions it invented through
search. Their implementations are missing
from the student's language. Can a learner
discover how to implement them from the
ordinary work they do for other programs?

## Before counting work at two levels

Consider a profiler that can count both
library calls and the operations they
invoke. The lower counter gives **totals**
over a batch. It cannot say which program,
let alone which function, used an operation.
Each call to a given function does a fixed
amount of each kind of work. That assumption
is plausible for a straight-line expression
at the level of primitive calls. It need not
hold for instruction counts inside a loop.

For example, one batch reports two calls
to A and one to B. Another reports one to
A and two to B. Each batch counts three
additions, and only the second counts two
reversals where the first counted one.
These totals require A to add once and B
to add and reverse once each. They leave
open which order B used and what it read.

* Use the [verified practice and learned
  libraries](traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation)
  separately outside each training source
  fold. Reproduce the instructor, compress
  the paths and count the calls. Omit input
  copies. Inside an invention count its
  primitive operations, with a reused
  argument computed by the caller only
  once. At the upper level give every name
  a stable opaque ID. At the lower level
  identify primitive names. Neither channel
  gives values, order, wiring, signatures,
  definitions or an indication of which
  names are inventions.
* Remove all programs with just one call
  after compression. Aggregate both sets of
  counters over batches of eight programs.
  Keep the last partial batch. Compare
  individual programs, batches of 32 and
  one grand total. Also test keeping simple
  programs. Shuffle with 894205, 894206 and
  894207. Measure the effect of observing
  just one kind of work by counting all
  primitive calls together.
* Infer the nonnegative integer count for
  each operation and function. Compare
  direct division where a batch isolates a
  function, repeated subtraction when a
  function becomes known, and propagating
  lower and upper bounds in every sum.
  A single function can be settled even
  when the rest remain unknown. Check
  against enumeration on small systems.
  Verify after freezing that every bound
  contains the true count. Count names
  absent from the data as unresolved.
* Seek exact contents for 75% of the
  inventions, covering 85% of the calls to
  inventions in the instructor's correct
  100k solutions on excluded sources.
  Seek ten points over repeated subtraction
  in this last measure. If coverage holds,
  test constructing executable functions
  using only the possible ingredients, call
  interfaces and the visible answers to
  whole programs. The instructor gets
  charged for finding its own solutions.
  This stage measures identifiability alone.
  No dev or locked test.

Evidence under `checkpoints/learning-value-20261221/`
in the main checkout, prefix `d28kg`.
2026-12-29 Pacific.

## Totals can identify the ingredients of an invention

![Learning from batched counters](../reports/learning-value-20261221/learning-ingredients-from-totals.png)

**Bounds alone identified 49.07% of the
inventions, covering 63.69% of their later
calls.** This missed both coverage targets
with the counters batched in eights. Direct
division and repeated subtraction both gave
0.00% on these calls. Counting each program
separately raised coverage to 85.86%, every
later call to an invention that had appeared
in these lessons. The learner read no
examples or solutions.

* Each batch gives an upper bound on how
  often each named primitive occurs in a
  function. In particular, an absent primitive
  cannot occur at all. If the total exceeds
  what all the other functions could use,
  the difference raises a lower bound. Repeat
  until nothing changes.
* Removing programs that made a single
  library call left only 78.47% of inventions
  represented. With those programs included,
  the batched comparison reached 92.48% of
  all inventions and **99.58% of later calls**
  against 99.75% from individual programs.
  This condition also supplies more batches.
  With larger groups of 32 both comparisons
  fell to 0.00% on these calls.
* Keeping only the sum across primitive
  kinds identified even the **size** of an
  invention for 0.00% of later calls in
  batches of eight. The separate counters
  carry useful information beyond cost.
  Across shuffles without simple programs,
  coverage varied from 59.49% to 65.86%.
* Later calls are from correct solutions
  by the original instructor on excluded
  training sources. These are ingredient
  counts, with order and argument use still
  unknown. Rebuilt instructor fits, checked
  bounds by small exhaustive tests and
  verified every true count after freezing.
  Registration `ebaa6c60`. See
  `d28kg-results.json`, `launch/d28kgteach.py`,
  `launch/d28kgfit.py`, `launch/d28kglearn.py`,
  `launch/d28kgscore.py`, `d28kg.log`,
  `d28kglearn.log` and `d28kgscore.log` in
  the same directory. 2026-12-29 Pacific.

## Before reasoning about several counters together

The simple bounds treated every primitive
independently. But a call must do something.
Every function in this experiment contains
at least one operation. This links the
counters for different primitives. Also, an
equality hidden across batches could settle
a count that no single batch can settle.

* Use the same counters and shuffles. Focus
  on the groups of eight with no single-call
  lessons. Repeat for groups of 32, and with
  simple programs included. Verify all counts
  and check against exhaustive toy problems.
  As before count missing functions against
  coverage. No additional observations.
* Add just the condition that each function
  uses at least one operation. Then explicitly
  track how many extra calls each function
  makes beyond the first. The excess work
  per batch is known by subtraction. Impose
  both the batch equations and the sum of
  each function's ingredient counts.
* Separately use exact linear elimination
  on the unknown entries of each primitive
  after the earlier bounds. Fix the variables
  independent of any free variables. Try
  elimination with the excess constraints as
  well. Compare CPU including all deductions.
  This identifies only forced values. It may
  miss deductions combining several kinds of
  evidence.
* Seek 80% coverage of later calls with
  groups of eight, or at least half the
  calls with 32, before trying more changes
  to this solver. Prefer the least expensive
  variant within a point of the best on
  the primary comparison. Use the individual
  and all-program conditions to study code
  recovery even if the harder cases remain
  unresolved. Training only. Prefix `d28kh`.
  2026-12-29 Pacific.
